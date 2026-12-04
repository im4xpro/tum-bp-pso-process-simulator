from __future__ import annotations

from .base import ResourcePermissions


class AllPermitted(ResourcePermissions):
    """Stub: every resource may do every activity."""

    def __init__(self, resources: list[str]):
        self.resources = list(resources)

    def resources_for(self, activity: str) -> list[str]:
        return self.resources
