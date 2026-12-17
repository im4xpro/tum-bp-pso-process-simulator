from __future__ import annotations

from pathlib import Path

import pandas as pd

TIMEZONE = "Europe/Amsterdam"

# Helper function to load the first arrival times of each case from a log file.

def load_arrivals(path: str | Path) -> pd.Series:
    
    log = pd.read_csv(path, usecols=["case:concept:name", "time:timestamp"])
    times = pd.to_datetime(log["time:timestamp"], format="ISO8601", utc=True)
    first = times.groupby(log["case:concept:name"]).min()
    
    return first.dt.tz_convert(TIMEZONE).dt.tz_localize(None).sort_values().reset_index(drop=True)
