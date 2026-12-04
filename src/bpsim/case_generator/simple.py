from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from .base import CaseGenerator

# Basic case generation with static parametric distribution
class SimpleCaseGenerator(CaseGenerator):
    def __init__(self, mean_interarrival: timedelta):
        if mean_interarrival <= timedelta(0):
            raise ValueError("mean_interarrival must be positive")
        self.mean_interarrival = mean_interarrival

    def next_arrival(self, now: datetime, rng: np.random.Generator) -> datetime:
        gap = timedelta(seconds=rng.exponential(self.mean_interarrival.total_seconds()))
        return now + max(gap, timedelta(microseconds=1))
