from datetime import datetime, timedelta

import numpy as np
import pytest

from bpsim.case import Case
from bpsim.processing_times import ExponentialProcessingTime, ProcessingTimeModel

T0 = datetime(2026, 1, 1, 8, 0)


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        ProcessingTimeModel()  # type: ignore[abstract]


def test_an_implementation_must_provide_the_waiting_time_too():
    class OnlyWork(ProcessingTimeModel):
        def sample(self, activity, case, resource, start, rng):
            return timedelta(minutes=1)

    with pytest.raises(TypeError):
        OnlyWork()  # type: ignore[abstract]


def test_exponential_work_segment_is_positive():
    model = ExponentialProcessingTime(mean=timedelta(minutes=30))
    assert model.sample("A", Case("1", T0), "R1", T0, np.random.default_rng(0)) > timedelta(0)


def test_exponential_waiting_time_has_the_given_mean():
    model = ExponentialProcessingTime(mean=timedelta(minutes=30), mean_wait=timedelta(hours=40))
    rng = np.random.default_rng(0)
    waits = [model.waiting_time("A", Case("1", T0), T0, rng).total_seconds() / 3600
             for _ in range(5000)]
    assert np.mean(waits) == pytest.approx(40, rel=0.05)
