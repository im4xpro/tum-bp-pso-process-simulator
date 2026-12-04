from __future__ import annotations

from .always_available import AlwaysAvailable

from ..inputs import Inputs
from .base import ResourceAvailability


def build(inputs: Inputs) -> ResourceAvailability:
    return AlwaysAvailable()
