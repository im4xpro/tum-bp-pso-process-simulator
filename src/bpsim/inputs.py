from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Inputs:
    bpmn_path: Path       # the process model (.bpmn)
    event_log_path: Path  # the historical event log (BPIC 2017 .csv)
