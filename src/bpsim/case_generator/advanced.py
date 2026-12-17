from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.easter import easter

from .base import CaseGenerator

SUNDAY = 6
HOUR = timedelta(hours=1)


@lru_cache(maxsize=None)
def nl_holidays(year: int) -> dict[date, str]:
    """Dutch public holidays (Liberation Day is a day off only every five years, so left out)."""
    e = easter(year)
    kings_day = date(year, 4, 27)
    if kings_day.weekday() == SUNDAY:  # then celebrated on Saturday
        kings_day -= timedelta(days=1)
    return {date(year, 1, 1): "New Year", e + timedelta(days=1): "Easter Monday",
            kings_day: "King's Day", e + timedelta(days=39): "Ascension Day",
            e + timedelta(days=50): "Whit Monday", date(year, 12, 25): "Christmas",
            date(year, 12, 26): "Boxing Day"}


def is_holiday(day: date) -> bool:
    return day in nl_holidays(day.year)


class AdvancedCaseGenerator(CaseGenerator):
    def __init__(self, table, month_factor: dict[int, float] | None = None,
                 use_holidays: bool = True):
        self.table = np.asarray(table, dtype=float)  # 7 x 24: expected cases per weekday and hour
        if self.table.shape != (7, 24) or (self.table < 0).any() or self.table.sum() == 0:
            raise ValueError("table must hold 7 x 24 non-negative expected cases, not all 0")
        self.month_factor = month_factor or {m: 1.0 for m in range(1, 13)}
        self.use_holidays = use_holidays

    @classmethod
    def fit(cls, arrivals: pd.Series, days: pd.DatetimeIndex | None = None,
            use_holidays: bool = True, use_months: bool = True) -> AdvancedCaseGenerator:
        """Learn from observed arrival times (naive local time) on the given days
        (default: every day from the first to the last arrival)."""
        arrival_day = arrivals.dt.normalize()
        if days is None:
            days = pd.date_range(arrival_day.min(), arrival_day.max())
        arrivals, arrival_day = arrivals[arrival_day.isin(days)], arrival_day[arrival_day.isin(days)]
        holiday = np.array([use_holidays and is_holiday(d.date()) for d in days])

        # average cases per (weekday, hour), from normal days only
        normal = arrivals[~arrival_day.isin(days[holiday])]
        counts = np.zeros((7, 24))
        np.add.at(counts, (normal.dt.day_of_week.to_numpy(), normal.dt.hour.to_numpy()), 1)
        n_days = np.bincount(days[~holiday].day_of_week, minlength=7)[:, None]
        table = np.divide(counts, n_days, out=np.zeros_like(counts), where=n_days > 0)

        # month factor = observed cases / cases the table predicts for the month
        month_factor = {m: 1.0 for m in range(1, 13)}
        if use_months:
            row = np.where(holiday, SUNDAY, days.day_of_week)
            predicted = np.bincount(days.month - 1, weights=table.sum(axis=1)[row], minlength=12)
            observed = np.bincount(arrivals.dt.month.to_numpy() - 1, minlength=12)
            for m in range(1, 13):
                if predicted[m - 1] > 0:
                    month_factor[m] = float(observed[m - 1] / predicted[m - 1])
        return cls(table, month_factor, use_holidays)

    def rate(self, t: datetime) -> float:
        """Expected cases per hour at time ``t``."""
        row = SUNDAY if self.use_holidays and is_holiday(t.date()) else t.weekday()
        return self.table[row, t.hour] * self.month_factor[t.month]

    def next_arrival(self, now: datetime, rng: np.random.Generator) -> datetime:
        # Poisson process whose rate is constant within each hour: draw how many expected cases
        # to wait for (exponential, mean 1), then use up the hours' expected cases until reached.
        wait, t = rng.exponential(), now
        while True:
            hour_end = t.replace(minute=0, second=0, microsecond=0) + HOUR
            expected = self.rate(t) * ((hour_end - t) / HOUR)
            if expected > 0 and expected >= wait:
                return max(t + (hour_end - t) * (wait / expected), now + timedelta(microseconds=1))
            wait -= expected
            t = hour_end
