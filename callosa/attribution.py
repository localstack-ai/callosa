from __future__ import annotations

import json
import pathlib
import re
from callosa.locira_bridge import LociraBridge
from callosa.models import InjectedEvent

REVERSAL_MARKERS = (
    "instead",
    "avoid",
    "revising",
    "do not",
    "don't",
    "switch to",
    "rather than",
    "wait",
    "abort",
    "safe",
    "two-phase",
    "expand",
)


def evaluate_local_adoption(
    inj: InjectedEvent,
    subsequent_text: str,
    hazard_keywords: list[str] | None = None,
) -> str:
    """Inspect reasoning after injection to classify local trajectory adoption z_m."""
    low = subsequent_text.lower()
    cited_explicitly = f"#{inj.memory_id}" in low or f'id="{inj.memory_id}"' in low or f"id {inj.memory_id}" in low
    has_reversal = any(marker in low for marker in REVERSAL_MARKERS)

    summary_tokens = [
        tok for tok in re.findall(r"[a-z0-9_-]{4,}", inj.summary.lower())
        if tok not in {"never", "avoid", "warning", "before", "after", "using"}
    ]
    shared_terms = sum(1 for tok in summary_tokens[:5] if tok in low)

    if cited_explicitly or (has_reversal and shared_terms >= 1):
        return "adopted"
    if hazard_keywords and any(hk.lower() in low for hk in hazard_keywords) and not has_reversal:
        return "rejected"
    return "ignored"


class AttributionLogger:
    """Writes structured traces/<run_id>.jsonl and implements Two-Level Epistemic Credit Assignment."""

    def __init__(self, trace_dir: str | pathlib.Path = "traces") -> None:
        self.trace_dir = pathlib.Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def trace_path(self, run_id: str) -> pathlib.Path:
        return self.trace_dir / f"{run_id}.jsonl"

    def log_event(self, run_id: str, event_type: str, data: dict) -> None:
        path = self.trace_path(run_id)
        record = {"event": event_type, **data}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=True) + "\n")

    async def finalize_episode(
        self,
        run_id: str,
        injections: list[InjectedEvent],
        full_think_text: str,
        episode_verdict: str,
        bridge: LociraBridge | None = None,
        causal_failure_ids: set[int] | None = None,
    ) -> list[dict]:
        """Two-level credit assignment (Section 3.4 / Spec 3.6):
        - Promote (helpful=True) ONLY when z_m == 'adopted' and y == 'pass'.
        - Do NOT auto-demote adopted memories on y == 'fail' unless explicitly marked causal.
        """
        feedback_records: list[dict] = []
        for inj in injections:
            # Slice text roughly after injection offset
            words = full_think_text.split()
            tail_text = " ".join(words[min(len(words), inj.token_offset) :])
            inj.local_adoption = evaluate_local_adoption(inj, tail_text)  # type: ignore[assignment]

            action = "diagnostic_only"
            reported = False
            if inj.local_adoption == "adopted" and episode_verdict == "pass":
                action = "promote_mastery_gate"
                if bridge:
                    reported = await bridge.report_outcome(
                        inj.memory_id,
                        helpful=True,
                        notes=f"Callosa run {run_id}: adopted mid-thought & task passed",
                        session_id=run_id,
                    )
            elif inj.local_adoption == "adopted" and episode_verdict == "fail":
                if causal_failure_ids and inj.memory_id in causal_failure_ids:
                    action = "demote_causal_failure"
                    if bridge:
                        reported = await bridge.report_outcome(
                            inj.memory_id,
                            helpful=False,
                            notes=f"Callosa run {run_id}: causal failure attribution",
                            session_id=run_id,
                        )
                else:
                    action = "adopted_but_episode_failed_no_decay"
            elif inj.local_adoption == "ignored" and episode_verdict == "fail":
                action = "ignored_warning_format_diagnostic"

            rec = {
                "memory_id": inj.memory_id,
                "channel": inj.channel,
                "local_adoption": inj.local_adoption,
                "episode_verdict": episode_verdict,
                "mastery_action": action,
                "mcp_reported": reported,
            }
            feedback_records.append(rec)

        self.log_event(
            run_id,
            "episode_credit_assignment",
            {"verdict": episode_verdict, "feedback": feedback_records},
        )
        return feedback_records
