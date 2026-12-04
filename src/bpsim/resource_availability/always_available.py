from __future__ import annotations

from datetime import datetime

from .base import ResourceAvailability


class AlwaysAvailable(ResourceAvailability):
    """Stub: every resource works around the clock."""

    def is_available(self, resource: str, at: datetime) -> bool:
        return True

    def next_change(self, after: datetime) -> datetime | None:
        return None
