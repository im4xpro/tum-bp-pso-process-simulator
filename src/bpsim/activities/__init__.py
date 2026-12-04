"""Activity handlers: what happens between "the process model enabled an
activity" and "the activity is finished" (lifecycle, timing, event attributes)."""
from __future__ import annotations

from typing import Any

from ..case import Case
from .base import Activity
from .instant import InstantActivity
from .lifecycle import FixedLifecycle, LifecycleModel
from .work_item import WorkItem

__all__ = ["Activity", "FixedLifecycle", "InstantActivity", "LifecycleModel", "WorkItem",
           "activity_for"]


def activity_for(name: str, case: Case, transition: Any = None) -> Activity:
    """Pick the handler from the BPIC 2017 naming convention:
    A_ = application state change, O_ = offer state change (both instant),
    W_ = workflow work item. Anything else is treated as a work item."""
    if name.startswith("A_"):
        return InstantActivity(name, case, transition, origin="Application")
    if name.startswith("O_"):
        return InstantActivity(name, case, transition, origin="Offer")
    return WorkItem(name, case, transition, origin="Workflow" if name.startswith("W_") else None)
