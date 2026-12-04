"""Which ResourceAvailability the simulator uses. OWNED BY THIS FOLDER'S OWNER.

To plug in your real component, change build() to construct (and fit) it
from the inputs. The core calls build() and never needs to change.
tests/resource_availability/test_resource_availability_contract.py checks whatever build() returns.
"""
from __future__ import annotations

from .always_available import AlwaysAvailable

from ..inputs import Inputs
from .base import ResourceAvailability


def build(inputs: Inputs) -> ResourceAvailability:
    return AlwaysAvailable()
