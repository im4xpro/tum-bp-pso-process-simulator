import csv
from datetime import datetime

import pm4py
import pytest

from bpsim.case import Case
from bpsim.core import EventLog

T0 = datetime(2026, 1, 1, 8, 0)


def test_records_xes_columns_event_attributes_and_case_attributes():
    log = EventLog()
    log.record(Case("7", T0, {"LoanGoal": "Car"}), "W_Validate application", "User_3", "start", T0,
               {"Action": "Obtained", "EventOrigin": "Workflow", "EventID": "Workitem_1"})
    [row] = log.to_dataframe().to_dict("records")
    assert row["case:concept:name"] == "7"
    assert row["concept:name"] == "W_Validate application"
    assert row["org:resource"] == "User_3"
    assert row["lifecycle:transition"] == "start"
    assert row["time:timestamp"] == T0
    assert row["Action"] == "Obtained" and row["EventID"] == "Workitem_1"
    assert row["case:LoanGoal"] == "Car"


@pytest.mark.parametrize("lifecycle", ["schedule", "start", "suspend", "resume", "complete",
                                       "ate_abort", "withdraw"])
def test_all_bpic2017_lifecycle_transitions_are_accepted(lifecycle):
    EventLog().record(Case("1", T0), "W_X", None, lifecycle, T0)


def test_unknown_lifecycle_is_rejected():
    with pytest.raises(ValueError):
        EventLog().record(Case("1", T0), "Check", None, "finished", T0)


def test_unknown_event_attribute_is_rejected():
    with pytest.raises(ValueError, match="Colour"):
        EventLog().record(Case("1", T0), "Check", None, "complete", T0, {"Colour": "red"})


def test_csv_has_every_event_attribute_column_even_if_the_first_event_has_none(tmp_path):
    log = EventLog(tmp_path / "log.csv")
    log.record(Case("1", T0), "A_Submitted", None, "complete", T0)
    log.record(Case("1", T0), "O_Created", None, "complete", T0, {"OfferID": "Offer_1"})
    log.close()
    with open(tmp_path / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["OfferID"] == "" and rows[1]["OfferID"] == "Offer_1"
    assert rows[0]["time:timestamp"] == "2026-01-01T08:00:00"


def test_csv_rows_are_on_disk_while_the_simulation_runs(tmp_path):
    log = EventLog(tmp_path / "log.csv")
    log.record(Case("1", T0), "Check", "R1", "start", T0)
    log.flush()
    assert (tmp_path / "log.csv").read_text().count("\n") == 2
    log.close()


def test_xes_export_is_readable_by_pm4py(tmp_path):
    log = EventLog(tmp_path / "log.csv")
    log.record(Case("1", T0), "Check", "R1", "start", T0, {"EventID": "Workitem_1"})
    log.record(Case("1", T0), "Check", "R1", "complete", T0, {"EventID": "Workitem_2"})
    log.close()
    log.write_xes(tmp_path / "log.xes")
    df = pm4py.read_xes(str(tmp_path / "log.xes"))
    assert list(df["EventID"]) == ["Workitem_1", "Workitem_2"]


def test_component_attributes_can_be_declared_before_the_first_event(tmp_path):
    log = EventLog(tmp_path / "log.csv")
    log.declare_attributes(["OfferedAmount"])
    log.record(Case("1", T0), "O_Create Offer", None, "complete", T0, {"OfferedAmount": 5000})
    log.close()
    assert "OfferedAmount" in (tmp_path / "log.csv").read_text().splitlines()[0]


def test_declaring_after_the_first_event_is_an_error():
    log = EventLog()
    log.record(Case("1", T0), "A_Submitted", None, "complete", T0)
    with pytest.raises(RuntimeError):
        log.declare_attributes(["OfferedAmount"])


def test_a_component_cannot_redeclare_a_core_attribute():
    with pytest.raises(ValueError):
        EventLog().declare_attributes(["EventID"])
