from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import numpy as np


class CaseAttributeModel(ABC):

    @abstractmethod
    def sample(self, arrival_time: datetime, rng: np.random.Generator) -> dict[str, Any]:
        """Attributes of a case arriving at ``arrival_time``."""
