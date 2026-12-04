"""The process instance passed between the engine and all components."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Case:
    case_id: str # unique identifier of the case
    arrival_time: datetime # arrival time of the case
    attributes: dict[str, Any] = field(default_factory=dict) # case attributes
    history: list[str] = field(default_factory=list) # activity names of completed events
    runtime: dict[str, Any] = field(default_factory=dict) # runtime state
