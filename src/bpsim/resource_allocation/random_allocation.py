from __future__ import annotations

import numpy as np

from ..case import Case
from .base import ResourceAllocation


class RandomAllocation(ResourceAllocation):

    def choose(self, activity: str, case: Case, candidates: list[str],
               rng: np.random.Generator) -> str:
        return candidates[rng.integers(len(candidates))]
