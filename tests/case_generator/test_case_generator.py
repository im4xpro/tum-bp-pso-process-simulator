from datetime import datetime, timedelta

import numpy as np
import pytest

from bpsim.case_generator import AdvancedCaseGenerator, CaseGenerator, SimpleCaseGenerator

T0 = datetime(2026, 1, 1, 8, 0)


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


def test_advanced_generator_is_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        AdvancedCaseGenerator().next_arrival(T0, np.random.default_rng(0))
