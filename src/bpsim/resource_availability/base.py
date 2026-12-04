from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime


class ResourceAvailability(ABC):

    @abstractmethod
    def is_available(self, resource: str, at: datetime) -> bool:
        """Whether ``resource`` is working at ``at``."""

    @abstractmethod
    def next_change(self, after: datetime) -> datetime | None:
        """Next time strictly after ``after`` at which any resource's
        availability changes, or None if it never changes."""
