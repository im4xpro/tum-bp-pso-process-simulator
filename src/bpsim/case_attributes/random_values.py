from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import CaseAttributeModel

# Each attribute is drawn uniformly from the values observed in the event log
class RandomCaseAttributes(CaseAttributeModel):
    def __init__(self, values: dict[str, list[Any]]):
        self.values = values  # attribute name -> observed values (sorted)

    @classmethod
    def from_event_log(cls, path: str | Path) -> RandomCaseAttributes:
        """Observed values of every ``case:`` column except the case id."""
        
        columns = [c for c in pd.read_csv(path, nrows=0).columns
                   if c.startswith("case:") and c != "case:concept:name"]
        
        df = pd.read_csv(path, usecols=["case:concept:name", *columns], dtype=str)
        df = df[df["case:concept:name"] != "case:concept:name"]  # repeated header rows
        
        per_case = df.groupby("case:concept:name", sort=False)[columns].first()
        values = {}
        
        for column in columns:
            observed = per_case[column].dropna()
            numbers = pd.to_numeric(observed, errors="coerce")
            observed = numbers if numbers.notna().all() else observed
            values[column.removeprefix("case:")] = sorted(set(observed.tolist()))
        return cls(values)

    def sample(self, arrival_time: datetime, rng: np.random.Generator) -> dict[str, Any]:
        return {name: observed[int(rng.integers(len(observed)))]
                for name, observed in self.values.items()}
