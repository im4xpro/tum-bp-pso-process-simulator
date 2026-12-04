from __future__ import annotations

from .none import NoEventAttributes

from ..inputs import Inputs
from .base import EventAttributeModel


def build(inputs: Inputs) -> EventAttributeModel:
    return NoEventAttributes()
