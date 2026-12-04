from datetime import datetime

import numpy as np
import pytest

from bpsim.case_attributes import CaseAttributeModel, RandomCaseAttributes

T0 = datetime(2026, 1, 5, 8, 0)

CSV = """Action,concept:name,case:concept:name,case:LoanGoal,case:RequestedAmount,time:timestamp
Created,A_Create Application,Application_1,Car,5000.0,2016-01-01 09:00:00+00:00
statechange,A_Submitted,Application_1,Car,5000.0,2016-01-01 09:01:00+00:00
Action,concept:name,case:concept:name,case:LoanGoal,case:RequestedAmount,time:timestamp
Created,A_Create Application,Application_2,Home improvement,20000.0,2016-01-02 09:00:00+00:00
Created,A_Create Application,Application_3,Car,0.0,2016-01-03 09:00:00+00:00
"""


@pytest.fixture
def log_file(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(CSV)
    return path


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        CaseAttributeModel()  # type: ignore[abstract]


def test_observed_values_are_read_per_case_attribute_from_the_log(log_file):
    model = RandomCaseAttributes.from_event_log(log_file)
    assert model.values == {"LoanGoal": ["Car", "Home improvement"],
                            "RequestedAmount": [0.0, 5000.0, 20000.0]}


def test_every_observed_value_is_equally_likely(log_file):
    model = RandomCaseAttributes.from_event_log(log_file)
    rng = np.random.default_rng(0)
    goals = [model.sample(T0, rng)["LoanGoal"] for _ in range(4000)]
    assert goals.count("Car") / len(goals) == pytest.approx(0.5, abs=0.03)


def test_samples_are_plain_python_values(log_file):
    attrs = RandomCaseAttributes.from_event_log(log_file).sample(T0, np.random.default_rng(0))
    assert type(attrs["RequestedAmount"]) is float and type(attrs["LoanGoal"]) is str


def test_without_values_no_attributes():
    assert RandomCaseAttributes({}).sample(T0, np.random.default_rng(0)) == {}
