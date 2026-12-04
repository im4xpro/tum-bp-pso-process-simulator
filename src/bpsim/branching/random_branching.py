from __future__ import annotations

import numpy as np

from ..case import Case
from ..process_model import Decision, Option
from .base import BranchingModel


class RandomBranching(BranchingModel):
    """Stub: every option is equally likely."""

    def choose(self, case: Case, decision: Decision, rng: np.random.Generator) -> Option:
        return decision.options[rng.integers(len(decision.options))]
