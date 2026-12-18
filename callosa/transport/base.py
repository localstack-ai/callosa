from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass
class StreamSegmentResult:
    emitted_text: str
    stop_reason: LiteralStopReason
    prefill_tokens: int
    completion_tokens: int


LiteralStopReason = str  # "verb_stop" | "interrupt" | "think_end" | "eos"


class TransportAdapter(Protocol):
    """Uniform model-agnostic streaming interface across Mode A and Mode B1/B2."""

    mode_label: str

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
        ...
