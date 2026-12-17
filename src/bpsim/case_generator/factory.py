from __future__ import annotations

from ..inputs import Inputs
from .advanced import AdvancedCaseGenerator
from .base import CaseGenerator
from .log_arrivals import load_arrivals


def build(inputs: Inputs) -> CaseGenerator:
    # return SimpleCaseGenerator.fit(load_arrivals(inputs.event_log_path))
    return AdvancedCaseGenerator.fit(load_arrivals(inputs.event_log_path))
