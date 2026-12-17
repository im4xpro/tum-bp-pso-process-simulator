from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from bpsim.case_generator import (AdvancedCaseGenerator, CaseGenerator, SimpleCaseGenerator,
                                  build, is_holiday, load_arrivals, nl_holidays)

T0 = datetime(2026, 1, 1, 8, 0)
MONDAY = datetime(2026, 1, 5)
MON, FRI, SUN = 0, 4, 6


def times(*values: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values)))


def arrivals_between(gen: CaseGenerator, start: datetime, end: datetime, seed: int = 0) -> list:
    rng, out, t = np.random.default_rng(seed), [], start
    while (t := gen.next_arrival(t, rng)) < end:
        out.append(t)
    return out


# -- basic -----------------------------------------------------------------------------------

def test_case_generator_is_abstract():
    with pytest.raises(TypeError):
        CaseGenerator()  # type: ignore[abstract]


def test_simple_generator_arrivals_are_strictly_after_now():
    gen = SimpleCaseGenerator(mean_interarrival=timedelta(minutes=10))
    rng = np.random.default_rng(0)
    assert all(gen.next_arrival(T0, rng) > T0 for _ in range(1000))


def test_simple_generator_mean_interarrival_matches_parameter():
    gen = SimpleCaseGenerator(mean_interarrival=timedelta(minutes=10))
    rng = np.random.default_rng(0)
    gaps = [(gen.next_arrival(T0, rng) - T0).total_seconds() for _ in range(5000)]
    assert 570 < np.mean(gaps) < 630


def test_simple_generator_fit_uses_the_mean_gap_of_the_log():
    gen = SimpleCaseGenerator.fit(times("2016-01-04 10:00", "2016-01-04 10:10", "2016-01-04 10:30"))
    assert gen.mean_interarrival == timedelta(minutes=15)


# -- data --------------------------------------------------------------------------------------

def test_load_arrivals_gives_the_first_event_of_each_case_in_dutch_time(inputs):
    arrivals = load_arrivals(inputs.event_log_path)
    assert len(arrivals) == 100  # cases in the sample
    assert arrivals.is_monotonic_increasing
    assert arrivals.dt.tz is None
    assert arrivals.iloc[0] == pd.Timestamp("2016-01-07 10:15:20.747")  # 09:15 UTC


def test_dutch_public_holidays_2016():
    assert set(nl_holidays(2016)) == {date(2016, 1, 1), date(2016, 3, 28), date(2016, 4, 27),
                                      date(2016, 5, 5), date(2016, 5, 16), date(2016, 12, 25),
                                      date(2016, 12, 26)}


def test_kings_day_on_a_sunday_moves_to_saturday():
    assert is_holiday(date(2025, 4, 26)) and not is_holiday(date(2025, 4, 27))


# -- advanced: fit -----------------------------------------------------------------------------

def test_fit_averages_the_cases_per_weekday_and_hour():
    # two Mondays observed, 3 cases at 10h -> 1.5 expected cases on Mondays 10-11h
    arrivals = times("2026-01-05 10:05", "2026-01-05 10:40", "2026-01-12 10:20")
    gen = AdvancedCaseGenerator.fit(arrivals, pd.date_range("2026-01-05", "2026-01-18"),
                                    use_months=False)
    assert gen.table[MON, 10] == 1.5
    assert gen.table.sum() == 1.5


def test_fit_leaves_holidays_out_of_the_weekday_rows():
    # Christmas 2026 is a Friday: its cases must not count for normal Fridays
    arrivals = times(*["2026-12-25 10:00"] * 5, "2026-12-18 10:00")
    gen = AdvancedCaseGenerator.fit(arrivals, pd.date_range("2026-12-14", "2026-12-27"),
                                    use_months=False)
    assert gen.table[FRI, 10] == 1.0


def test_fit_month_factor_says_how_much_busier_a_month_is_than_the_table():
    # one case every Monday in January, two in February: February twice as busy
    jan = [f"2026-01-{d:02d} 10:00" for d in (5, 12, 19, 26)]
    feb = [f"2026-02-{d:02d} 10:{m:02d}" for d in (2, 9, 16, 23) for m in (0, 30)]
    gen = AdvancedCaseGenerator.fit(times(*jan, *feb), pd.date_range("2026-01-05", "2026-02-28"))
    assert gen.month_factor[2] / gen.month_factor[1] == pytest.approx(2)
    assert gen.month_factor[3] == 1.0  # not observed


def test_fit_ignores_arrivals_outside_the_given_days():
    arrivals = times("2026-01-05 10:00", "2026-01-12 10:00")
    gen = AdvancedCaseGenerator.fit(arrivals, pd.date_range("2026-01-05", "2026-01-11"),
                                    use_months=False)
    assert gen.table[MON, 10] == 1.0


# -- advanced: rate and arrivals -----------------------------------------------------------

def test_rate_is_table_times_month_factor_and_holidays_use_the_sunday_row():
    table = np.ones((7, 24))
    table[SUN] = 0.5
    gen = AdvancedCaseGenerator(table, {m: 2.0 if m == 1 else 1.0 for m in range(1, 13)})
    assert gen.rate(datetime(2026, 1, 5, 10)) == 2.0    # Monday in January
    assert gen.rate(datetime(2026, 2, 2, 10)) == 1.0    # Monday in February
    assert gen.rate(datetime(2026, 12, 25, 10)) == 0.5  # Christmas, a Friday


def test_arrivals_happen_only_where_cases_are_expected_and_as_often():
    table = np.zeros((7, 24))
    table[MON, 10] = 6.0
    weeks = 200
    out = arrivals_between(AdvancedCaseGenerator(table, use_holidays=False),
                           MONDAY, MONDAY + timedelta(weeks=weeks))
    assert all(t.weekday() == MON and t.hour == 10 for t in out)
    assert len(out) / weeks == pytest.approx(6.0, abs=0.5)


def test_on_a_holiday_arrivals_follow_the_sunday_row():
    table = np.full((7, 24), 10.0)
    table[SUN] = 0
    table[SUN, 12] = 5.0
    christmas = datetime(2026, 12, 25)  # a Friday
    out = arrivals_between(AdvancedCaseGenerator(table), christmas, christmas + timedelta(days=1))
    assert out and all(t.hour == 12 for t in out)
    out = arrivals_between(AdvancedCaseGenerator(table, use_holidays=False), christmas,
                           christmas + timedelta(days=1))
    assert len({t.hour for t in out}) == 24


def test_next_arrival_is_strictly_after_now_and_reproducible():
    gen = AdvancedCaseGenerator(np.ones((7, 24)))
    now = MONDAY + timedelta(hours=10, minutes=17)
    first = gen.next_arrival(now, np.random.default_rng(1))
    assert first > now
    assert gen.next_arrival(now, np.random.default_rng(1)) == first


@pytest.mark.parametrize("table", [np.zeros((7, 24)), np.ones((7, 23)), -np.ones((7, 24))])
def test_advanced_generator_rejects_a_table_without_cases(table):
    with pytest.raises(ValueError):
        AdvancedCaseGenerator(table)


def test_build_learns_the_advanced_generator_from_the_log(inputs):
    gen = build(inputs)
    assert isinstance(gen, AdvancedCaseGenerator)
    assert gen.table.sum() > 0
