from __future__ import annotations

from datetime import timedelta

from .simple import SimpleCaseGenerator

from ..inputs import Inputs
from .base import CaseGenerator


def build(inputs: Inputs) -> CaseGenerator:
    return SimpleCaseGenerator(mean_interarrival=timedelta(minutes=30))
