from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..case import Case


class ResourceAllocation(ABC):

    @abstractmethod
    def choose(self, activity: str, case: Case, candidates: list[str],
               rng: np.random.Generator) -> str:
        """Pick one of the (non-empty) ``candidates``."""
