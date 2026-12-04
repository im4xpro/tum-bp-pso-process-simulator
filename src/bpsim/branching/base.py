from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..case import Case
from ..process_model import Decision, Option

# Abstract Base Class
class BranchingModel(ABC):

    @abstractmethod
    def choose(self, case: Case, decision: Decision, rng: np.random.Generator) -> Option:
        """Return one of ``decision.options``."""
