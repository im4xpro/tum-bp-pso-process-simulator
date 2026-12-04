from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import numpy as np

from ..case import Case


class EventAttributeModel(ABC):
    attribute_names: tuple[str, ...] = ()

    @abstractmethod
    def sample(self, activity: str, case: Case, lifecycle: str, now: datetime,
               rng: np.random.Generator) -> dict[str, Any]:
        """Attributes of the event that ends ``activity`` (lifecycle
        ``complete``, ``ate_abort`` or ``withdraw``); keys from ``attribute_names``."""
