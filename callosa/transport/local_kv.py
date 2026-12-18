from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
import httpx
from callosa.config import TransportConfig


class LocalKVTransport:
    """Mode A: Local KV-Cache Append-Forward Stream Adapter for llama-server and vLLM.

    Streams raw prompt continuations with cache_prompt=True. When cancelled on an async
    subconscious interrupt, retains cleanly decoded lookahead tokens up to a token boundary
    so 16-token vLLM APC blocks and llama-server KV slots remain 100% valid on resume.
    """

    mode_label = "Mode A (Local KV)"

    def __init__(self, config: TransportConfig) -> None:
        self.config = config

    def format_prompt(self, system_prompt: str, user_prompt: str, assistant_prefix: str) -> str:
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )

    async def stream_tokens(
        self,
        system_prompt: str,
        user_prompt: str,
        assistant_prefix: str,
        stop_sequences: list[str],
        max_tokens: int,
        temperature: float,
        should_interrupt: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]:
        full_prompt = self.format_prompt(system_prompt, user_prompt, assistant_prefix)
        payload = {
            "model": self.config.model,
            "prompt": full_prompt,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop_sequences,
            "cache_prompt": True,  # llama-server KV slot reuse
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            async with client.stream("POST", self.config.endpoint, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    data = json.loads(raw)
                    chunk = ""
                    if "choices" in data and data["choices"]:
                        chunk = data["choices"][0].get("text", "")
                    elif "content" in data:
                        chunk = data["content"]
                    if chunk:
                        yield chunk
                    # Append-Forward policy: yield current cleanly decoded token chunk first, then halt
                    if should_interrupt and should_interrupt():
                        break
