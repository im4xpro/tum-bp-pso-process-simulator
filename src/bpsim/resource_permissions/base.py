from __future__ import annotations

from abc import ABC, abstractmethod


class ResourcePermissions(ABC):

    @abstractmethod
    def resources_for(self, activity: str) -> list[str]:
        """Resources allowed to perform ``activity``, in a fixed order."""
