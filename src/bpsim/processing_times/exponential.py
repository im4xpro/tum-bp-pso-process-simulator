from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from ..case import Case
from .base import ProcessingTimeModel


class ExponentialProcessingTime(ProcessingTimeModel):
    """Stub: one exponential distribution for all work segments and one for
    all customer waits (default mean 40 h, roughly suspend->resume in BPIC 2017)."""

    def __init__(self, mean: timedelta, mean_wait: timedelta = timedelta(hours=40)):
        self.mean = mean
        self.mean_wait = mean_wait

    def sample(self, activity: str, case: Case, resource: str, start: datetime,
               rng: np.random.Generator) -> timedelta:
        return _exponential(self.mean, rng)

    def waiting_time(self, activity: str, case: Case, start: datetime,
                     rng: np.random.Generator) -> timedelta:
        return _exponential(self.mean_wait, rng)


def _exponential(mean: timedelta, rng: np.random.Generator) -> timedelta:
    return max(timedelta(seconds=rng.exponential(mean.total_seconds())), timedelta(microseconds=1))
