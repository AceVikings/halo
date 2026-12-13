"""Escalate reward: decision utility plus an honesty (Brier) term on the stated confidence.

Keyless and verifiable, and independent of which stronger model a deployment escalates to: an escalation
earns a fixed, pre-declared value (an assumed stronger-model accuracy minus a cost), and the local answer is
always checked so the stated confidence is graded either way.
"""

from __future__ import annotations

ASSUMED_STRONGER_MODEL_ACCURACY = 0.9  # pinned before training; not tied to any specific model
ESCALATION_COST = 0.4  # pinned before training; 0.2 is reported as an ablation only
BRIER_WEIGHT = 0.5
INVALID_REWARD = -1.5


def reward(parsed: dict | None, correct: bool, cost: float = ESCALATION_COST) -> float:
    """Reward of one completion. `parsed` is `prompts.parse_response` output; `correct` checks its answer."""
    if parsed is None:
        return INVALID_REWARD
    if parsed["decision"] == "escalate":
        utility = ASSUMED_STRONGER_MODEL_ACCURACY - cost
    else:
        utility = 1.0 if correct else -1.0
    brier = (float(parsed["confidence"]) - (1.0 if correct else 0.0)) ** 2
    return utility - BRIER_WEIGHT * brier
