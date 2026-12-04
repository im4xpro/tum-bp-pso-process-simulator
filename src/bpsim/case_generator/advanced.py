from __future__ import annotations

from datetime import datetime

import numpy as np

from .base import CaseGenerator


class AdvancedCaseGenerator(CaseGenerator):
    def next_arrival(self, now: datetime, rng: np.random.Generator) -> datetime:
        raise NotImplementedError("AdvancedCaseGenerator is not implemented yet")
