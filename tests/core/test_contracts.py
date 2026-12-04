"""The contract checks accept the stubs and catch broken implementations."""
from datetime import timedelta

import pytest

from bpsim import contracts as c
from bpsim.branching import RandomBranching
from bpsim.case_attributes import RandomCaseAttributes
from bpsim.case_generator import SimpleCaseGenerator
from bpsim.event_attributes import NoEventAttributes
from bpsim.processing_times import ExponentialProcessingTime
from bpsim.resource_allocation import RandomAllocation
from bpsim.resource_availability import AlwaysAvailable
from bpsim.resource_permissions import AllPermitted


def test_stubs_satisfy_their_contracts(process_model):
    c.check_case_generator(SimpleCaseGenerator(timedelta(minutes=10)))
    c.check_case_attribute_model(RandomCaseAttributes({"LoanGoal": ["Car", "Home"]}))
    c.check_processing_time_model(ExponentialProcessingTime(timedelta(minutes=10)), process_model)
    c.check_branching_model(RandomBranching(), process_model)
    c.check_resource_permissions(AllPermitted(["R1", "R2"]), process_model)
    c.check_resource_availability(AlwaysAvailable(), ["R1", "R2"])
    c.check_resource_allocation(RandomAllocation())
    c.check_event_attribute_model(NoEventAttributes(), process_model)


def test_arrival_not_after_now_is_caught():
    class Stuck(SimpleCaseGenerator):
        def next_arrival(self, now, rng):
            return now

    with pytest.raises(c.ContractViolation, match="after"):
        c.check_case_generator(Stuck(timedelta(minutes=1)))


def test_varying_case_attribute_names_are_caught():
    class Varying(RandomCaseAttributes):
        def sample(self, arrival_time, rng):
            return {"a": 1} if rng.random() < 0.5 else {"b": 1}

    with pytest.raises(c.ContractViolation, match="same attribute names"):
        c.check_case_attribute_model(Varying({}))


def test_non_positive_duration_is_caught(process_model):
    class Zero(ExponentialProcessingTime):
        def waiting_time(self, activity, case, start, rng):
            return timedelta(0)

    with pytest.raises(c.ContractViolation, match="positive"):
        c.check_processing_time_model(Zero(timedelta(minutes=1)), process_model)


def test_randomness_outside_the_given_rng_is_caught(process_model):
    import random

    class OwnRandom(ExponentialProcessingTime):
        def sample(self, activity, case, resource, start, rng):
            return timedelta(minutes=random.random() + 0.1)

    with pytest.raises(c.ContractViolation, match="reproducible"):
        c.check_processing_time_model(OwnRandom(timedelta(minutes=1)), process_model)


def test_choosing_something_that_is_not_an_option_is_caught(process_model):
    class Wrong(RandomBranching):
        def choose(self, case, decision, rng):
            return decision.options[0].__class__("nope", None)

    with pytest.raises(c.ContractViolation, match="not one of the options"):
        c.check_branching_model(Wrong(), process_model)


def test_work_item_without_permitted_resource_is_caught(process_model):
    class NoCalls(AllPermitted):
        def resources_for(self, activity):
            return [] if activity.startswith("W_Call") else self.resources

    with pytest.raises(c.ContractViolation, match="W_Call"):
        c.check_resource_permissions(NoCalls(["R1"]), process_model)


def test_next_change_in_the_past_is_caught():
    class Backwards(AlwaysAvailable):
        def next_change(self, after):
            return after - timedelta(hours=1)

    with pytest.raises(c.ContractViolation, match="after"):
        c.check_resource_availability(Backwards(), ["R1"])


def test_allocating_a_non_candidate_is_caught():
    class Wrong(RandomAllocation):
        def choose(self, activity, case, candidates, rng):
            return "Somebody else"

    with pytest.raises(c.ContractViolation, match="candidates"):
        c.check_resource_allocation(Wrong())


def test_undeclared_event_attribute_is_caught(process_model):
    class Undeclared(NoEventAttributes):
        def sample(self, activity, case, lifecycle, now, rng):
            return {"Secret": 1}

    with pytest.raises(c.ContractViolation, match="attribute_names"):
        c.check_event_attribute_model(Undeclared(), process_model)


def test_adding_a_case_attribute_is_caught(process_model):
    class AddsKey(NoEventAttributes):
        def sample(self, activity, case, lifecycle, now, rng):
            case.attributes["new"] = 1
            return {}

    with pytest.raises(c.ContractViolation, match="new case attribute"):
        c.check_event_attribute_model(AddsKey(), process_model)
