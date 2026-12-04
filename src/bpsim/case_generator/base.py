from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np


class CaseGenerator(ABC):

    @abstractmethod
    def next_arrival(self, now: datetime, rng: np.random.Generator) -> datetime:
        """Arrival time of the next case, strictly after ``now``."""
