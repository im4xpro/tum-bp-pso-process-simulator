"""Activity handlers, tested against a fake engine that records every call."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from bpsim.activities import (FixedLifecycle, InstantActivity, LifecycleModel, WorkItem,
                              activity_for)
from bpsim.case import Case
from bpsim.event_attributes import EventAttributeModel, NoEventAttributes
from bpsim.processing_times import ExponentialProcessingTime

T0 = datetime(2026, 1, 5, 8, 0)
WORK = timedelta(minutes=10)


class ScriptedLifecycle(LifecycleModel):
    """Plays back fixed decisions so each lifecycle path can be tested."""

    def __init__(self, withdraw=None, suspends=(), resumes=()):
        self._withdraw, self._suspends, self._resumes = withdraw, list(suspends), list(resumes)

    def withdraw(self, activity, case, rng):
        return self._withdraw

    def suspend(self, activity, case, rng):
        return self._suspends.pop(0) if self._suspends else False

    def resume(self, activity, case, rng):
        return self._resumes.pop(0)


WAIT = timedelta(hours=5)


class FixedTime(ExponentialProcessingTime):
    def sample(self, activity, case, resource, start, rng):
        return WORK

    def waiting_time(self, activity, case, start, rng):
        return WAIT


class OfferValues(EventAttributeModel):
    attribute_names = ("OfferedAmount",)

    def sample(self, activity, case, lifecycle, now, rng):
        self.calls.append((activity, lifecycle))
        return {"OfferedAmount": 5000} if activity == "O_Create Offer" else {}

    def __init__(self):
        self.calls = []


class FakeSim:
    def __init__(self, lifecycle=None, event_attributes=None):
        self.now = T0
        self.rng = {name: np.random.default_rng(i) for i, name in
                    enumerate(["lifecycle", "processing_times", "event_attributes"])}
        self.lifecycle = lifecycle or ScriptedLifecycle()
        self.processing_times = FixedTime(WORK)
        self.event_attributes = event_attributes or NoEventAttributes()
        self.rows, self.requests, self.released, self.timers, self.finished = [], [], [], [], []
        self._ids = 0

    def record(self, activity, lifecycle, resource, attributes):
        self.rows.append({"activity": activity.name, "lifecycle": lifecycle, "resource": resource,
                          "time": self.now, **attributes})

    def new_id(self, prefix):
        self._ids += 1
        return f"{prefix}_{self._ids}"

    def request_resource(self, activity):
        self.requests.append(activity)

    def release(self, resource):
        self.released.append(resource)

    def schedule(self, activity, delay, tag):
        self.timers.append((self.now + delay, tag))

    def finish(self, activity):
        self.finished.append(activity)

    def fire_timer(self, activity):
        """Advance the clock to the oldest timer and deliver it."""
        at, tag = self.timers.pop(0)
        self.now = at
        activity.on_timer(self, tag)


def lifecycles(sim):
    return [(r["lifecycle"], r["Action"], r["resource"]) for r in sim.rows]


# -- instant events (A_, O_) ------------------------------------------------------

def test_application_state_change_is_one_complete_event_that_finishes_at_once():
    sim, case = FakeSim(), Case("1", T0)
    act = activity_for("A_Submitted", case)
    act.on_enabled(sim)
    assert lifecycles(sim) == [("complete", "statechange", None)]
    assert sim.rows[0]["EventOrigin"] == "Application"
    assert sim.rows[0]["EventID"].startswith("ApplState_")
    assert sim.finished == [act] and sim.requests == []


def test_create_application_is_logged_as_created():
    sim = FakeSim()
    activity_for("A_Create Application", Case("1", T0)).on_enabled(sim)
    assert sim.rows[0]["Action"] == "Created"
    assert sim.rows[0]["EventID"].startswith("Application_")


def test_offer_events_reference_the_offer_created_by_create_offer():
    sim, case = FakeSim(), Case("1", T0)
    activity_for("O_Create Offer", case).on_enabled(sim)
    activity_for("O_Created", case).on_enabled(sim)
    create, created = sim.rows
    assert create["Action"] == "Created" and create["EventID"].startswith("Offer_")
    assert created["Action"] == "statechange" and created["EventID"].startswith("OfferState_")
    assert created["OfferID"] == create["EventID"]


def test_instant_event_carries_the_last_resource_that_worked_on_the_case():
    sim, case = FakeSim(), Case("1", T0)
    item = activity_for("W_Complete application", case)
    item.on_enabled(sim)
    item.on_resource(sim, "User_7")
    activity_for("A_Concept", case).on_enabled(sim)
    assert sim.rows[-1]["resource"] == "User_7"


# -- work items (W_) --------------------------------------------------------------

def test_work_item_without_suspension():
    sim, case = FakeSim(), Case("1", T0)
    item = activity_for("W_Validate application", case)
    item.on_enabled(sim)
    assert lifecycles(sim) == [("schedule", "Created", None)] and sim.requests == [item]
    item.on_resource(sim, "R1")
    sim.fire_timer(item)
    assert lifecycles(sim) == [("schedule", "Created", None), ("start", "Obtained", "R1"),
                               ("complete", "Deleted", "R1")]
    assert sim.rows[-1]["time"] == T0 + WORK
    assert sim.released == ["R1"] and sim.finished == [item]
    assert all(r["EventOrigin"] == "Workflow" and r["EventID"].startswith("Workitem_")
               for r in sim.rows)


def test_withdrawn_work_item_never_needs_a_resource():
    sim = FakeSim(ScriptedLifecycle(withdraw=timedelta(hours=1)))
    item = activity_for("W_Handle leads", Case("1", T0))
    item.on_enabled(sim)
    sim.fire_timer(item)
    assert lifecycles(sim) == [("schedule", "Created", None), ("withdraw", "Deleted", None)]
    assert sim.rows[-1]["time"] == T0 + timedelta(hours=1)
    assert sim.requests == [] and sim.finished == [item]


def test_suspension_frees_the_resource_and_resume_needs_one_again():
    wait = WAIT  # from the ProcessingTimeModel (1.3 Advanced II)
    sim = FakeSim(ScriptedLifecycle(suspends=[True], resumes=[True]))
    item = activity_for("W_Call incomplete files", Case("1", T0))
    item.on_enabled(sim)
    item.on_resource(sim, "R1")
    sim.fire_timer(item)                      # work done -> suspend, customer has to reply
    assert lifecycles(sim)[-1] == ("suspend", "Released", "R1")
    assert sim.released == ["R1"]
    sim.fire_timer(item)                      # customer replied -> wants a resource again
    assert sim.requests == [item, item]
    assert sim.now == T0 + WORK + wait
    item.on_resource(sim, "R2")
    sim.fire_timer(item)
    assert lifecycles(sim)[-2:] == [("resume", "Obtained", "R2"), ("complete", "Deleted", "R2")]
    assert sim.released == ["R1", "R2"] and sim.finished == [item]


def test_work_item_aborted_while_suspended_finishes_without_a_resource():
    sim = FakeSim(ScriptedLifecycle(suspends=[True], resumes=[False]))
    item = activity_for("W_Call after offers", Case("1", T0))
    item.on_enabled(sim)
    item.on_resource(sim, "R1")
    sim.fire_timer(item)
    sim.fire_timer(item)
    assert lifecycles(sim)[-1] == ("ate_abort", "Deleted", None)
    assert sim.requests == [item] and sim.finished == [item]


# -- factory and lifecycle stub ------------------------------------------------------

@pytest.mark.parametrize("name, cls, origin", [
    ("A_Concept", InstantActivity, "Application"),
    ("O_Sent (mail and online)", InstantActivity, "Offer"),
    ("W_Handle leads", WorkItem, "Workflow"),
    ("Anything else", WorkItem, None),
])
def test_activity_kind_follows_the_name_prefix(name, cls, origin):
    act = activity_for(name, Case("1", T0))
    assert isinstance(act, cls) and act.origin == origin


def test_lifecycle_model_is_abstract():
    with pytest.raises(TypeError):
        LifecycleModel()  # type: ignore[abstract]


def test_fixed_lifecycle_defaults_match_bpic2017_shares():
    model, rng, case = FixedLifecycle(), np.random.default_rng(0), Case("1", T0)
    item = activity_for("W_Handle leads", case)
    n = 20_000
    withdrawn = sum(model.withdraw(item, case, rng) is not None for _ in range(n)) / n
    suspended = sum(model.suspend(item, case, rng) for _ in range(n)) / n
    resumed = sum(model.resume(item, case, rng) for _ in range(n)) / n
    assert withdrawn == pytest.approx(0.15, abs=0.01)
    assert suspended == pytest.approx(0.84, abs=0.01)
    assert resumed == pytest.approx(0.60, abs=0.01)


# -- event attributes (EventAttributeModel, 1.5 Advanced I) ----------------------------

def test_event_attributes_are_added_to_the_event_that_ends_an_instant_activity():
    model = OfferValues()
    sim = FakeSim(event_attributes=model)
    activity_for("O_Create Offer", Case("1", T0)).on_enabled(sim)
    assert sim.rows[0]["OfferedAmount"] == 5000
    assert model.calls == [("O_Create Offer", "complete")]


@pytest.mark.parametrize("lifecycle, script", [
    ("complete", ScriptedLifecycle()),
    ("ate_abort", ScriptedLifecycle(suspends=[True], resumes=[False])),
    ("withdraw", ScriptedLifecycle(withdraw=timedelta(hours=1))),
])
def test_event_attributes_are_asked_only_for_the_event_that_ends_a_work_item(lifecycle, script):
    model = OfferValues()
    sim = FakeSim(script, event_attributes=model)
    item = activity_for("W_Call after offers", Case("1", T0))
    item.on_enabled(sim)
    if sim.requests:
        item.on_resource(sim, "R1")
    while sim.timers:
        sim.fire_timer(item)
    assert model.calls == [("W_Call after offers", lifecycle)]
