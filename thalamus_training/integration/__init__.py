"""Drop-in Neural Thalamus integration module (isolated in thalamus_training/ until approved)."""
from .neural_thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    ThalamusDecision,
    ThalamusScore,
    Tier1OnnxScorer,
    Tier2GgufDistiller,
    format_tier1_input,
    format_tier2_prompt,
)

__all__ = [
    "NeuralThalamusCoordinator",
    "ThalamusCandidateInput",
    "ThalamusConfig",
    "ThalamusDecision",
    "ThalamusScore",
    "Tier1OnnxScorer",
    "Tier2GgufDistiller",
    "format_tier1_input",
    "format_tier2_prompt",
]
