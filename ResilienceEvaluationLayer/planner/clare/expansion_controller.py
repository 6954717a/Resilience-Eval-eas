"""Batch expansion decisions following CLARE's discriminator-to-adapter links."""
from __future__ import annotations

from dataclasses import dataclass

from .router import TaskRouter


@dataclass(frozen=True)
class ExpansionDecision:
    expand: bool
    adapter_id: str | None
    scores: dict[str, tuple[float, float]]


class ExpansionController:
    """Expand when every trained discriminator marks the new feature batch novel."""
    def decide(self, router: TaskRouter, features) -> ExpansionDecision:
        scores = router.score(features)
        expand = all(score[1] > router.expansion_threshold for score in scores.values())
        if expand:
            return ExpansionDecision(True, None, scores)
        selected = min(scores, key=lambda key: (scores[key][0], key))
        return ExpansionDecision(
            False, router.adapter_manager.discriminators[selected].adapter_id, scores
        )
