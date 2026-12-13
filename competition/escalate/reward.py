"""Escalate reward: decision utility plus an honesty (Brier) term on the stated confidence.

Keyless and verifiable: the local answer is always checked; an escalation earns the frontier's
measured accuracy on that domain minus a fixed cost.
"""

from __future__ import annotations

ESCALATION_COST = 0.4  # pinned before training; 0.2 is reported as an ablation only
BRIER_WEIGHT = 0.5
INVALID_REWARD = -1.5


def reward(parsed: dict | None, correct: bool, frontier_accuracy: float, cost: float = ESCALATION_COST) -> float:
    """Reward of one completion. `parsed` is `prompts.parse_response` output; `correct` checks its answer."""
    if parsed is None:
        return INVALID_REWARD
    if parsed["decision"] == "escalate":
        utility = frontier_accuracy - cost
    else:
        utility = 1.0 if correct else -1.0
    brier = (float(parsed["confidence"]) - (1.0 if correct else 0.0)) ** 2
    return utility - BRIER_WEIGHT * brier
