from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..case import Case

# Activity abstract base class
class Activity(ABC):
    def __init__(self, name: str, case: Case, transition: Any = None, origin: str | None = None):
        self.name = name
        self.case = case
        self.transition = transition  # handed back to the process model on finish
        self.origin = origin          # EventOrigin column: Application / Offer / Workflow

    @abstractmethod
    def on_enabled(self, sim) -> None:
        """Called once when the process model enables the activity."""

    def on_resource(self, sim, resource: str) -> None:
        raise RuntimeError(f"{self.name} did not ask for a resource")

    def on_timer(self, sim, tag: str) -> None:
        raise RuntimeError(f"{self.name} did not schedule a timer")

    def _record(self, sim, lifecycle: str, resource: str | None, action: str,
                id_prefix: str, **attributes: Any) -> str:
        """Write one log row with the standard event attributes; returns its EventID."""
        event_id = sim.new_id(id_prefix)
        sim.record(self, lifecycle, resource,
                   {"Action": action, "EventOrigin": self.origin, "EventID": event_id, **attributes})
        return event_id

    def _record_end(self, sim, lifecycle: str, resource: str | None, action: str,
                    id_prefix: str, **attributes: Any) -> str:
        """Record the event that ends this activity, with the attributes of
        the EventAttributeModel (which may also update the case)."""
        extra = sim.event_attributes.sample(self.name, self.case, lifecycle, sim.now,
                                            sim.rng["event_attributes"])
        return self._record(sim, lifecycle, resource, action, id_prefix, **extra, **attributes)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, case={self.case.case_id})"
