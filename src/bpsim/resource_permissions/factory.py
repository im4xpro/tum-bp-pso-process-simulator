from __future__ import annotations

from .all_permitted import AllPermitted

from ..inputs import Inputs
from .base import ResourcePermissions


def build(inputs: Inputs) -> ResourcePermissions:
    return AllPermitted([f"User_{i}" for i in range(1, 11)])
