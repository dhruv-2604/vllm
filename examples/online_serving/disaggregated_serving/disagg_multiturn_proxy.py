# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Multi-turn disaggregated serving proxy with bidirectional KV transfer.

Extends the standard P/D proxy to track decode-side KV block metadata
across conversation turns, enabling the prefill node to pull prior
response KV from the decode node instead of recomputing it.

Requires PR #32553 (bidirectional KV transfer support in NixlConnector)
and both P and D instances launched with kv_role="kv_both".

Usage:
  python disagg_multiturn_proxy.py \
      --model meta-llama/Meta-Llama-3-8B-Instruct \
      --prefill localhost:8100 \
      --decode  localhost:8200 \
      --port 8000

The proxy is stateful: it tracks D's kv_transfer_params per conversation
so that subsequent turns can provide remote_block_ids to the P instance.

Conversation identity is derived from a hash of the first user message in
the chat history. Conversations are evicted after --conversation-ttl
seconds of inactivity (default 300).
"""

import argparse
import hashlib
import itertools
import json
import logging
import os
import time
from dataclasses import dataclass, field

import aiohttp
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)
logger = logging.getLogger("disagg_multiturn_proxy")
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Conversation state
# ---------------------------------------------------------------------------

@dataclass
class TurnState:
    """Metadata returned by D at end of a turn, used for next-turn P request."""
    kv_transfer_params: dict
    num_prompt_tokens: int
    num_response_tokens: int
    timestamp: float = field(default_factory=time.time)


class ConversationStateManager:
    """Tracks per-conversation KV block state across turns.

    Conversations are keyed by a hash of the first user message in the
    chat history.  An LRU-style TTL evicts stale entries.
    """

    def __init__(self, ttl_seconds: float = 300.0):
        self._state: dict[str, TurnState] = {}
        self._ttl = ttl_seconds

    @staticmethod
    def conversation_id(messages: list[dict]) -> str | None:
        """Derive a conversation ID from the first user message."""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    # Handle content arrays (e.g. multimodal)
                    content = str(content)
                return hashlib.sha256(content.encode()).hexdigest()[:16]
        return None

    def get(self, conv_id: str) -> TurnState | None:
        state = self._state.get(conv_id)
        if state is None:
            return None
        if time.time() - state.timestamp > self._ttl:
            del self._state[conv_id]
            return None
        return state

    def put(self, conv_id: str, state: TurnState):
        self._state[conv_id] = state
        self._evict_stale()

    def _evict_stale(self):
        now = time.time()
        stale = [k for k, v in self._state.items()
                 if now - v.timestamp > self._ttl]
        for k in stale:
            del self._state[k]

    @property
    def size(self) -> int:
        return len(self._state)


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

async def collect_sse_response(
    session: aiohttp.ClientSession,
    url: str,
    data: dict,
) -> tuple[str, dict | None]:
    """Send a request and consume the full SSE stream.

    Returns:
        (full_response_text, kv_transfer_params or None)

    The kv_transfer_params appear in the final SSE chunk when the
    finish_reason is set (added by PR #32553).
    """
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
    kv_params = None
    accumulated = []

    async with session.post(url=url, json=data, headers=headers) as resp:
        if resp.status < 200 or resp.status >= 300:
            error = await resp.text()
            raise HTTPException(status_code=resp.status,
                                detail=f"Upstream error: {error}")

        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue

            accumulated.append(payload)

            # Extract kv_transfer_params from the final chunk
            if chunk.get("kv_transfer_params"):
                kv_params = chunk["kv_transfer_params"]

    return "\n".join(accumulated), kv_params


async def forward_sse_and_capture(
    session: aiohttp.ClientSession,
    url: str,
    data: dict,
):
    """Forward an SSE stream to the client while capturing kv_transfer_params.

    Yields (chunk_bytes, None) for intermediate chunks and
    (chunk_bytes, kv_transfer_params) for the final chunk.
    """
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
    kv_params = None

    async with session.post(url=url, json=data, headers=headers) as resp:
        if resp.status < 200 or resp.status >= 300:
            error = await resp.text()
            raise HTTPException(status_code=resp.status,
                                detail=f"Upstream error: {error}")

        buffer = b""
        async for raw_chunk in resp.content.iter_any():
            buffer += raw_chunk
            # Try to extract kv_transfer_params from complete lines
            while b"\n" in buffer:
                line_bytes, buffer = buffer.split(b"\n", 1)
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        chunk = json.loads(line[6:])
                        if chunk.get("kv_transfer_params"):
                            kv_params = chunk["kv_transfer_params"]
                    except json.JSONDecodeError:
                        pass
            yield raw_chunk

    # Store the captured params where the caller can find them
    yield kv_params


# ---------------------------------------------------------------------------
# Proxy
# ---------------------------------------------------------------------------

class MultiturnProxy:
    def __init__(
        self,
        prefill_instances: list[str],
        decode_instances: list[str],
        model: str,
        conversation_ttl: float = 300.0,
    ):
        self.prefill_instances = prefill_instances
        self.decode_instances = decode_instances
        self.prefill_cycler = itertools.cycle(prefill_instances)
        self.decode_cycler = itertools.cycle(decode_instances)
        self.model = model
        self.state_mgr = ConversationStateManager(ttl_seconds=conversation_ttl)

    async def create_chat_completion(self, raw_request: Request):
        request_data = await raw_request.json()
        messages = request_data.get("messages", [])
        stream = request_data.get("stream", False)

        conv_id = ConversationStateManager.conversation_id(messages)
        prior_state = self.state_mgr.get(conv_id) if conv_id else None

        # ----- Prefill stage -----
        prefill_data = request_data.copy()
        prefill_data["max_tokens"] = 1
        if "max_completion_tokens" in prefill_data:
            prefill_data["max_completion_tokens"] = 1

        # Always tell P it's the prefiller (produce blocks for D)
        p_kv_params: dict = {"do_remote_decode": True}

        # Multi-turn: if we have D's block info from the previous turn,
        # include it so P can pull response KV from D instead of recomputing.
        if prior_state is not None:
            d_params = prior_state.kv_transfer_params
            p_kv_params.update({
                "remote_block_ids": d_params.get("remote_block_ids"),
                "remote_num_tokens": d_params.get("remote_num_tokens"),
                "remote_engine_id": d_params.get("remote_engine_id"),
                "remote_request_id": d_params.get("remote_request_id"),
                "remote_host": d_params.get("remote_host"),
                "remote_port": d_params.get("remote_port"),
                "tp_size": d_params.get("tp_size"),
            })
            logger.info(
                "Turn 2+ for conv %s: providing %d remote tokens from D",
                conv_id,
                d_params.get("remote_num_tokens", 0),
            )
        else:
            logger.info("Turn 1 for conv %s: standard P->D flow", conv_id)

        prefill_data["kv_transfer_params"] = p_kv_params
        # Force streaming so we can capture kv_transfer_params from P
        prefill_data["stream"] = True

        prefill_instance = next(self.prefill_cycler)
        prefill_url = f"http://{prefill_instance}/v1/chat/completions"

        async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
            # Consume P's full response (we only need kv_transfer_params)
            _, p_kv_out = await collect_sse_response(
                session, prefill_url, prefill_data
            )

        if p_kv_out is None:
            logger.warning(
                "P did not return kv_transfer_params for conv %s", conv_id
            )

        # ----- Decode stage -----
        decode_data = request_data.copy()

        # Pass P's kv_transfer_params to D so it can pull KV from P
        if p_kv_out is not None:
            decode_data["kv_transfer_params"] = p_kv_out
        else:
            # Fallback: no KV transfer, D will recompute
            decode_data["kv_transfer_params"] = {"do_remote_prefill": True}

        decode_instance = next(self.decode_cycler)
        decode_url = f"http://{decode_instance}/v1/chat/completions"

        if stream:
            return await self._stream_decode_response(
                decode_url, decode_data, conv_id, messages, request_data
            )
        else:
            return await self._non_stream_decode_response(
                decode_url, decode_data, conv_id, messages, request_data
            )

    async def _non_stream_decode_response(
        self, url, data, conv_id, messages, original_request
    ):
        """Non-streaming: collect full response, store state, return."""
        data["stream"] = True  # Always stream internally to capture params
        async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
            full_response, d_kv_out = await collect_sse_response(
                session, url, data
            )

        self._store_decode_state(conv_id, d_kv_out, messages, original_request)

        # Re-request non-streaming for the actual client response.
        # (Alternatively, reconstruct from collected chunks — but this is
        # simpler and the overhead is negligible for benchmarking.)
        data["stream"] = False
        async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
            headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
            async with session.post(url=url, json=data, headers=headers) as resp:
                body = await resp.json()
                # Inject kv_transfer_params into the response for the client
                if d_kv_out:
                    body["kv_transfer_params"] = d_kv_out
                return JSONResponse(content=body, status_code=resp.status)

    async def _stream_decode_response(
        self, url, data, conv_id, messages, original_request
    ):
        """Streaming: forward D's SSE stream to client, capture params."""
        captured_kv_params = {}

        async def stream_generator():
            async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
                headers = {
                    "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"
                }
                async with session.post(
                    url=url, json=data, headers=headers
                ) as resp:
                    if resp.status < 200 or resp.status >= 300:
                        error = await resp.text()
                        logger.error("Decode error: %s", error)
                        yield f"data: {json.dumps({'error': error})}\n\n".encode()
                        return

                    async for raw_chunk in resp.content.iter_any():
                        # Scan for kv_transfer_params in SSE lines
                        try:
                            text = raw_chunk.decode("utf-8", errors="replace")
                            for line in text.split("\n"):
                                line = line.strip()
                                if line.startswith("data: ") and line != "data: [DONE]":
                                    try:
                                        chunk = json.loads(line[6:])
                                        if chunk.get("kv_transfer_params"):
                                            captured_kv_params["value"] = (
                                                chunk["kv_transfer_params"]
                                            )
                                    except json.JSONDecodeError:
                                        pass
                        except Exception:
                            pass
                        yield raw_chunk

            # After stream ends, store conversation state
            d_kv_out = captured_kv_params.get("value")
            self._store_decode_state(
                conv_id, d_kv_out, messages, original_request
            )

        return StreamingResponse(
            stream_generator(), media_type="text/event-stream"
        )

    def _store_decode_state(self, conv_id, d_kv_out, messages, request_data):
        """Store D's kv_transfer_params for the next turn."""
        if conv_id is None:
            return

        if d_kv_out is None:
            logger.debug("D did not return kv_transfer_params for conv %s", conv_id)
            return

        # Estimate token counts for logging (rough — actual counts come
        # from the model's tokenizer, but this is good enough for the proxy)
        num_messages = len(messages)
        num_response_tokens = d_kv_out.get("remote_num_tokens", 0)

        self.state_mgr.put(conv_id, TurnState(
            kv_transfer_params=d_kv_out,
            num_prompt_tokens=0,  # Not critical for proxy logic
            num_response_tokens=num_response_tokens,
        ))
        logger.info(
            "Stored D state for conv %s: %d remote_num_tokens, "
            "%d active conversations",
            conv_id,
            num_response_tokens,
            self.state_mgr.size,
        )

    async def get_status(self):
        return {
            "prefill_nodes": self.prefill_instances,
            "decode_nodes": self.decode_instances,
            "active_conversations": self.state_mgr.size,
        }


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def create_app(args: argparse.Namespace) -> FastAPI:
    app = FastAPI(title="vLLM Multi-Turn Disaggregated Proxy")

    proxy = MultiturnProxy(
        prefill_instances=args.prefill,
        decode_instances=args.decode,
        model=args.model,
        conversation_ttl=args.conversation_ttl,
    )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await proxy.create_chat_completion(request)

    @app.get("/status")
    async def status():
        return await proxy.get_status()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-turn P/D disaggregated proxy with bidirectional "
                    "KV transfer (requires PR #32553)"
    )
    parser.add_argument(
        "--model", "-m", type=str, required=True, help="Model name"
    )
    parser.add_argument(
        "--prefill", "-p", type=str, nargs="+", required=True,
        help="Prefill instance URLs (host:port)",
    )
    parser.add_argument(
        "--decode", "-d", type=str, nargs="+", required=True,
        help="Decode instance URLs (host:port)",
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Proxy server port"
    )
    parser.add_argument(
        "--conversation-ttl", type=float, default=300.0,
        help="Seconds before a conversation's cached state expires "
             "(default: 300)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = create_app(args)
    uvicorn.run(app, host="0.0.0.0", port=args.port)
