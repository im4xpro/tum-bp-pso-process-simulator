from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from ..case import Case
from .base import EventAttributeModel


class NoEventAttributes(EventAttributeModel):
    """Stub: no extra event attributes, no changes to the case."""

    def sample(self, activity: str, case: Case, lifecycle: str, now: datetime,
               rng: np.random.Generator) -> dict[str, Any]:
        return {}
