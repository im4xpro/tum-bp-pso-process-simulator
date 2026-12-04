from datetime import datetime, timedelta

import re

import pm4py
import pytest

from bpsim.activities import FixedLifecycle
from bpsim.branching import RandomBranching
from bpsim.case_attributes import RandomCaseAttributes
from bpsim.case_generator import CaseGenerator, SimpleCaseGenerator
from bpsim.core import SimulationConfig, Simulator
from bpsim.event_attributes import EventAttributeModel, NoEventAttributes
from bpsim.process_model import ProcessModel
from bpsim.processing_times import ExponentialProcessingTime
from bpsim.resource_allocation import RandomAllocation
from bpsim.resource_availability import AlwaysAvailable, ResourceAvailability
from bpsim.resource_permissions import AllPermitted, ResourcePermissions

T0 = datetime(2026, 1, 5, 8, 0)  # a Monday
RESOURCES = ["R1", "R2", "R3", "R4", "R5"]


@pytest.fixture(scope="module")
def model(bpmn_path):
    return ProcessModel.from_bpmn(bpmn_path)


def make_sim(model, *, seed=1, max_cases: int | None = 50, end_time=None, speed=None,
             generator=None, permissions=None, availability=None, branching=None,
             lifecycle=None, event_attributes=None, case_attributes=None, **kw):
    return Simulator(
        config=SimulationConfig(start_time=T0, seed=seed, speed=speed,
                                max_cases=max_cases, end_time=end_time),
        process_model=model,
        case_generator=generator or SimpleCaseGenerator(timedelta(minutes=10)),
        case_attributes=case_attributes or RandomCaseAttributes({}),
        processing_times=ExponentialProcessingTime(timedelta(minutes=20)),
        branching=branching or RandomBranching(),
        availability=availability or AlwaysAvailable(),
        permissions=permissions or AllPermitted(RESOURCES),
        allocation=RandomAllocation(),
        lifecycle=lifecycle or FixedLifecycle(),
        event_attributes=event_attributes or NoEventAttributes(),
        **kw,
    )


def run(sim):
    sim.run()
    return sim.log.to_dataframe()


@pytest.fixture(scope="module")
def log(model):
    return run(make_sim(model))


def starts(log):
    """Rows where a resource takes up work."""
    return log[log["lifecycle:transition"].isin(["start", "resume"])]


# One row per activity instance that ends it (what the process model sees).
ENDS = ["complete", "ate_abort", "withdraw"]


# -- control flow (1.4) ------------------------------------------------------

def test_every_case_arrives_and_finishes(model):
    sim = make_sim(model)
    sim.run()
    assert sim.n_arrived == sim.n_finished == 50


def test_simulated_cases_fit_the_model_perfectly(model, log):
    # Fails if control flow is violated, e.g. an AND-join fires too early
    # or a case stops before the end event.
    ends = log[log["lifecycle:transition"].isin(ENDS)]
    fitness = pm4py.fitness_token_based_replay(ends, model.net, model.im, model.fm)
    assert fitness["perc_fit_traces"] == 100.0


def test_every_choice_goes_through_the_branching_model(model):
    seen = []

    class Recording(RandomBranching):
        def choose(self, case, decision, rng):
            seen.append(decision.gateway)
            return super().choose(case, decision, rng)

    run(make_sim(model, branching=Recording()))
    assert seen and all(g.startswith("D") for g in seen)


# -- log (1.1) ----------------------------------------------------------------

def test_timestamps_are_sorted(log):
    assert log["time:timestamp"].is_monotonic_increasing


WORK_ITEM = re.compile(r"(S (W|st( su r)*( su A| C)) ?)+")
ABBR = {"schedule": "S", "start": "st", "suspend": "su", "resume": "r", "complete": "C",
        "ate_abort": "A", "withdraw": "W"}


def test_work_items_follow_the_bpic2017_lifecycle(log):
    w = log[log["EventOrigin"] == "Workflow"]
    seqs = w.groupby(["case:concept:name", "concept:name"])["lifecycle:transition"].apply(
        lambda s: " ".join(ABBR[x] for x in s))
    bad = seqs[~seqs.map(lambda q: bool(WORK_ITEM.fullmatch(q)))]
    assert bad.empty, bad.head()
    assert {"su", "r", "A", "W"} <= set(" ".join(seqs).split())  # all paths occur


def test_application_and_offer_events_are_single_complete_events(log):
    instant = log[log["EventOrigin"].isin(["Application", "Offer"])]
    assert set(instant["lifecycle:transition"]) == {"complete"}
    assert set(instant["Action"]) == {"Created", "statechange"}


def test_event_ids_are_unique(log):
    assert log["EventID"].is_unique


def test_offer_events_refer_to_an_offer_created_earlier_in_the_case(log):
    offers = log[log["EventOrigin"] == "Offer"]
    for _, case in offers.groupby("case:concept:name"):
        created = set()
        for activity, event_id, offer_id in zip(case["concept:name"], case["EventID"],
                                                case["OfferID"]):
            if activity == "O_Create Offer":
                created.add(event_id)
            else:
                assert offer_id in created


def test_case_attributes_end_up_in_the_log(model):
    log = run(make_sim(model, max_cases=3,
                       case_attributes=RandomCaseAttributes({"LoanGoal": ["Car"]})))
    assert set(log["case:LoanGoal"]) == {"Car"}


# -- resources (1.6-1.8) ------------------------------------------------------

def test_no_resource_works_on_two_things_at_once(log):
    busy = set()
    for resource, lifecycle in zip(log["org:resource"], log["lifecycle:transition"]):
        if lifecycle in ("start", "resume"):
            assert resource not in busy
            busy.add(resource)
        elif lifecycle in ("suspend", "complete") and resource in busy:
            busy.remove(resource)
    assert not busy


def test_only_permitted_resources_do_an_activity(model):
    class CallersCall(ResourcePermissions):
        def resources_for(self, activity):
            return ["Caller"] if activity.startswith("W_Call") else ["Clerk1", "Clerk2"]

    s = starts(run(make_sim(model, permissions=CallersCall())))
    is_call = s["concept:name"].str.startswith("W_Call")
    assert set(s[is_call]["org:resource"]) == {"Caller"}
    assert set(s[~is_call]["org:resource"]) == {"Clerk1", "Clerk2"}


class OfficeHours(ResourceAvailability):
    """Everyone works 08:00-16:00, every day."""

    def is_available(self, resource, at):
        return 8 <= at.hour < 16

    def next_change(self, after):
        day = after.replace(hour=0, minute=0, second=0, microsecond=0)
        for t in (day + timedelta(hours=8), day + timedelta(hours=16), day + timedelta(days=1, hours=8)):
            if t > after:
                return t


def test_work_only_starts_when_the_resource_is_available(model):
    sim = make_sim(model, availability=OfficeHours())
    s = starts(run(sim))
    assert s["time:timestamp"].dt.hour.between(8, 15).all()
    assert sim.n_finished == sim.n_arrived  # wakeups bring waiting work back


def test_work_no_resource_may_do_is_an_error(model):
    class Nobody(ResourcePermissions):
        def resources_for(self, activity):
            return []

    with pytest.raises(RuntimeError, match="no resource"):
        make_sim(model, permissions=Nobody()).run()


# -- run control: start time, seed, stop rules ------------------------------

def test_simulation_starts_at_the_configured_start_time(log):
    assert log["time:timestamp"].min() >= T0


def test_same_seed_reproduces_the_log(model, log):
    assert run(make_sim(model)).equals(log)


def test_different_seed_gives_a_different_log(model, log):
    assert not run(make_sim(model, seed=2)).equals(log)


def test_no_arrivals_after_end_time_but_open_cases_finish(model):
    end = T0 + timedelta(hours=3)
    sim = make_sim(model, max_cases=None, end_time=end)
    log = run(sim)
    first_rows = log.groupby("case:concept:name")["time:timestamp"].min()
    assert (first_rows <= end).all()
    assert sim.n_finished == sim.n_arrived > 0


class StopAfter(CaseGenerator):
    """Calls sim.stop() when asked for the n-th arrival (stands in for Ctrl-C)."""

    def __init__(self, n):
        self.n = n
        self.sim: Simulator | None = None
        self.inner = SimpleCaseGenerator(timedelta(minutes=10))

    def next_arrival(self, now, rng):
        self.n -= 1
        if self.n == 0:
            assert self.sim is not None
            self.sim.stop()
        return self.inner.next_arrival(now, rng)


def test_stop_ends_arrivals_and_finishes_open_cases(model):
    gen = StopAfter(5)
    sim = make_sim(model, max_cases=None, generator=gen)
    gen.sim = sim
    sim.run()
    assert sim.n_arrived == 4
    assert sim.n_finished == 4


# -- clock speed ----------------------------------------------------------------

class FakeWallClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


# Pacing tests use work items without customer waits: the fake wall clock
# sleeps in 1 s chunks, and weeks of simulated time at speed 1 would take
# millions of fake sleeps.
NO_WAITS = FixedLifecycle(p_withdraw=0, p_suspend=0)


def paced(model, speed, **kw):
    wall = FakeWallClock()
    sim = make_sim(model, max_cases=5, speed=speed, lifecycle=NO_WAITS,
                   wall_clock=wall.now, sleep=wall.sleep, **kw)
    log = run(sim)
    span = (log["time:timestamp"].max() - T0).total_seconds()
    return log, wall, span


def test_without_speed_the_simulation_never_waits(model):
    _, wall, _ = paced(model, None)
    assert wall.sleeps == []


def test_speed_one_is_real_time(model):
    _, wall, span = paced(model, 1.0)
    assert wall.t - 1000.0 == pytest.approx(span)


def test_speed_two_is_twice_as_fast(model):
    _, wall, span = paced(model, 2.0)
    assert wall.t - 1000.0 == pytest.approx(span / 2)


def test_waits_are_short_chunks_so_stop_is_noticed_quickly(model):
    _, wall, _ = paced(model, 1.0)
    assert max(wall.sleeps) <= 1.0


def test_speed_does_not_change_the_log(model):
    assert paced(model, 60.0)[0].equals(run(make_sim(model, max_cases=5, lifecycle=NO_WAITS)))


def test_after_stop_open_cases_finish_without_waiting(model):
    gen = StopAfter(3)
    wall = FakeWallClock()
    sim = make_sim(model, max_cases=None, generator=gen, speed=1.0,
                   wall_clock=wall.now, sleep=wall.sleep)
    gen.sim = sim
    log = run(sim)
    last_arrival = log.groupby("case:concept:name")["time:timestamp"].min().max()
    assert wall.t - 1000.0 <= (last_arrival - T0).total_seconds()


@pytest.mark.parametrize("speed", [0, -1])
def test_speed_must_be_positive(speed):
    with pytest.raises(ValueError):
        SimulationConfig(start_time=T0, speed=speed)


def test_endless_loop_of_instant_activities_is_an_error():
    from pm4py.objects.petri_net.obj import Marking, PetriNet
    from pm4py.objects.petri_net.utils import petri_utils

    net = PetriNet("instant loop")
    i, o = PetriNet.Place("i"), PetriNet.Place("o")
    a, leave = PetriNet.Transition("a", "A_Loop"), PetriNet.Transition("leave", None)
    net.places.update({i, o})
    net.transitions.update({a, leave})
    for src, dst in [(i, a), (a, i), (i, leave), (leave, o)]:
        petri_utils.add_arc_from_to(src, dst, net)
    model = ProcessModel(net, Marking({i: 1}), Marking({o: 1}))

    class AlwaysLoop(RandomBranching):
        def choose(self, case, decision, rng):
            return next(opt for opt in decision.options if opt.activity == "A_Loop")

    with pytest.raises(RuntimeError, match="without time passing"):
        make_sim(model, max_cases=1, branching=AlwaysLoop()).run()


def test_event_attribute_model_columns_and_case_updates_reach_the_log(model):
    class Offers(EventAttributeModel):
        attribute_names = ("OfferedAmount",)

        def sample(self, activity, case, lifecycle, now, rng):
            if activity == "O_Create Offer":
                case.attributes["Offers"] += 1          # runtime attribute
                return {"OfferedAmount": 1000 * case.attributes["Offers"]}
            return {}

    log = run(make_sim(model, max_cases=20, event_attributes=Offers(),
                       case_attributes=RandomCaseAttributes({"Offers": [0]})))
    created = log[log["concept:name"] == "O_Create Offer"]
    assert len(created) > 0
    assert (created["OfferedAmount"] == 1000 * created["case:Offers"]).all()
    assert log.loc[log["concept:name"] != "O_Create Offer", "OfferedAmount"].isna().all()
