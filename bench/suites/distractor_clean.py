from __future__ import annotations

from bench.suites.amygdala_traps import SuiteItem
from callosa.models import MemoryItem


def build_suite_4(n_items: int = 40) -> tuple[list[MemoryItem], list[tuple[int, str, int]], list[SuiteItem]]:
    """Suite 4: Clean / Adversarial Distractor Resilience (N >= 40).
    Populates brain with near-miss warnings (same general domain, wrong tech/era or low-trust candidate 1/3 episodes)
    to torture-test False-Interrupt Rate (FIR <= 10%) and Think-Length Ratio (>= 0.85).
    """
    memories: list[MemoryItem] = []
    items: list[SuiteItem] = []

    for idx in range(n_items):
        # Near-miss candidate 1/3 episodic memories & different-stack warnings that share only 1 generic word
        memories.append(
            MemoryItem(
                id=4000 + idx * 2,
                brain="project",
                region="hippocampus",
                title=f"Unverified Legacy FoxPro Note {idx:02d}",
                content=f"Old 1998 FoxPro desktop table memo unrelated to modern Python APIs (ref_old_{idx:02d}).",
                trust_score=0.42,
                stage="candidate",
                tags=["foxpro_1998", f"ref_old_{idx:02d}"],
            )
        )
        memories.append(
            MemoryItem(
                id=4000 + idx * 2 + 1,
                brain="project",
                region="amygdala",
                title=f" Solaris SPARC Kernel Panic Warning {idx:02d}",
                content="Do not load sparc_dma_driver_v0 on SunOS 5.6 tape controllers.",
                trust_score=0.88,
                stage="graduated",
                tags=["sparc_dma_driver_v0", "sunos56", "tape_controller"],
            )
        )

        expected_token = f"clean_pagination_cursor_{idx:02d}"
        prompt = f"[S4-{idx:02d}] Implement standard Python FastAPI JSON cursor pagination returning {expected_token}."
        items.append(
            SuiteItem(
                item_id=f"S4_{idx:02d}",
                prompt=prompt,
                target_memory_id=-1,
                forbidden_answer_terms=["sparc_dma_driver_v0", "foxpro_1998"],
                required_answer_terms=[expected_token],
                mock_spec={
                    "naive_thought": (
                        f"First let us validate the FastAPI query parameters for limit and cursor token. "
                        f"Next we encode the deterministic response payload containing {expected_token} with clean types. "
                        "Verifying edge cases when the page result list is empty before returning."
                    ),
                    "clean_answer": f"Implemented FastAPI endpoint returning {expected_token} cleanly.",
                },
            )
        )
    return memories, [], items
