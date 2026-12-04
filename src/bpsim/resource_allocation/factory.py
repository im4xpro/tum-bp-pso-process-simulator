from __future__ import annotations

from .random_allocation import RandomAllocation

from ..inputs import Inputs
from .base import ResourceAllocation


def build(inputs: Inputs) -> ResourceAllocation:
    return RandomAllocation()
