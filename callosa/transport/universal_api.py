from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Callable
import httpx
from callosa.config import TransportConfig


class UniversalAPITransport:
    """Mode B Universal API Adapter supporting:
    - Mode B1: Visible reasoning streams (reasoning_content / plaintext <think>) with assistant-prefix continuation.
    - Mode B2: Opaque or cryptographically signed CoT APIs (never mutates signed thinking payloads;
      delivers <intuition>/<mem> via bounded continuation turns).
    """

    def __init__(self, config: TransportConfig, api_key: str | None = None) -> None:
        self.config = config
        self.submode = config.submode.lower()
        self.mode_label = f"Mode {self.submode.upper()} (Universal API)"
        self.api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
            or ""
        )

    def build_messages(self, system_prompt: str, user_prompt: str, assistant_prefix: str) -> list[dict]:
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if assistant_prefix:
            if self.submode == "b1" and getattr(self.config, "supports_prefix", False):
                messages.append({"role": "assistant", "content": assistant_prefix, "prefix": True})
            else:
                # Bounded continuation turn without relying on non-standard assistant prefix support
                messages.append({"role": "assistant", "content": assistant_prefix})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Continue reasoning from the injected Callosa memory block above "
                            "and provide your revised solution."
                        ),
                    }
                )
        return messages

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
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict = {
            "model": self.config.model,
            "messages": self.build_messages(system_prompt, user_prompt, assistant_prefix),
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop_sequences and self.submode == "b1":
            payload["stop"] = stop_sequences

        in_reasoning = False
        async with httpx.AsyncClient(timeout=90.0) as client:
            async with client.stream("POST", self.config.endpoint, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    data = json.loads(raw)
                    choices = data.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    reasoning_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    content_tok = delta.get("content") or ""

                    if reasoning_tok:
                        if not in_reasoning and "<think>" not in assistant_prefix:
                            in_reasoning = True
                            yield "<think>\n"
                        yield reasoning_tok
                    if content_tok:
                        if in_reasoning:
                            in_reasoning = False
                            yield "\n</think>\n"
                        yield content_tok

                    if should_interrupt and should_interrupt():
                        break
