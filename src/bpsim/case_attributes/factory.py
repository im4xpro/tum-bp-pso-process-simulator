from __future__ import annotations

from ..inputs import Inputs
from .base import CaseAttributeModel
from .random_values import RandomCaseAttributes


def build(inputs: Inputs) -> CaseAttributeModel:
    return RandomCaseAttributes.from_event_log(inputs.event_log_path)
