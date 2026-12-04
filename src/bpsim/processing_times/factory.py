from __future__ import annotations

from datetime import timedelta

from .exponential import ExponentialProcessingTime

from ..inputs import Inputs
from .base import ProcessingTimeModel


def build(inputs: Inputs) -> ProcessingTimeModel:
    return ExponentialProcessingTime(mean=timedelta(minutes=10), mean_wait=timedelta(hours=40))
