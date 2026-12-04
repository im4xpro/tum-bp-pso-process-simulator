from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pm4py

from ..case import Case

# Lifecycle states from the event log
LIFECYCLES = ("schedule", "start", "suspend", "resume", "complete", "ate_abort", "withdraw")

# Basic event attributes
STANDARD_COLUMNS = ["case:concept:name", "concept:name", "org:resource",
                    "lifecycle:transition", "time:timestamp"]
CORE_EVENT_ATTRIBUTES = ["Action", "EventOrigin", "EventID", "OfferID"]


class EventLog:
    def __init__(self, csv_path: str | Path | None = None):
        self.csv_path = Path(csv_path) if csv_path else None
        self.event_attributes = list(CORE_EVENT_ATTRIBUTES)
        self._rows: list[dict[str, Any]] = []
        self._file = None
        self._writer: csv.DictWriter | None = None
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.csv_path, "w", newline="", encoding="utf-8")

    def declare_attributes(self, names) -> None:
        if self._rows or self._writer is not None:
            raise RuntimeError("event attributes must be declared before the first event")
        clash = set(names) & set(CORE_EVENT_ATTRIBUTES)
        if clash:
            raise ValueError(f"{sorted(clash)} are core attributes and cannot be redeclared")
        self.event_attributes += [n for n in names if n not in self.event_attributes]

    def record(self, case: Case, activity: str, resource: str | None, lifecycle: str,
               time: datetime, attributes: dict[str, Any] | None = None) -> None:
        """ Main logging function: Record an event in the log"""
        
        if lifecycle not in LIFECYCLES:
            raise ValueError(f"unknown lifecycle {lifecycle!r}, expected one of {LIFECYCLES}")
        attributes = attributes or {}
        unknown = set(attributes) - set(self.event_attributes)
        if unknown:
            raise ValueError(f"unknown event attributes {sorted(unknown)}; "
                             f"known: {self.event_attributes}")
        
        # Create row for event log
        row: dict[str, Any] = {
            "case:concept:name": case.case_id,
            "concept:name": activity,
            "org:resource": resource,
            "lifecycle:transition": lifecycle,
            "time:timestamp": time,
            **{name: attributes.get(name) for name in self.event_attributes}, # additional event attributes
            **{f"case:{k}": v for k, v in case.attributes.items()}, # additional case attributes
        }
        
        if self._file is None:
            self._rows.append(row)
            return
        if self._writer is None:  # case attribute columns from the first case
            self._writer = csv.DictWriter(self._file, fieldnames=list(row))
            self._writer.writeheader()
            
        # Write row to CSV file
        row["time:timestamp"] = time.isoformat()
        self._writer.writerow(row)

    def flush(self) -> None:
        if self._file and not self._file.closed:
            self._file.flush()

    def close(self) -> None:
        if self._file and not self._file.closed:
            self._file.close()

    def to_dataframe(self) -> pd.DataFrame:
        if self.csv_path is None:
            return pd.DataFrame(self._rows)
        
        self.flush()
        
        df = pd.read_csv(self.csv_path, dtype={"case:concept:name": str})
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], format="ISO8601")
        
        return df

    def write_xes(self, path: str | Path) -> None:
        df = self.to_dataframe().dropna(axis="columns", how="all")  # XES: omit empty attributes
        pm4py.write_xes(df, str(path))
