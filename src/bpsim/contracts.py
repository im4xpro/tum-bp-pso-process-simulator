"""Contract checks for the pluggable components."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Callable

import numpy as np

from .activities import InstantActivity, activity_for
from .case import Case
from .core.event_log import CORE_EVENT_ATTRIBUTES
from .process_model import ProcessModel

T0 = datetime(2016, 1, 4, 9, 0)  # a Monday morning in the period of BPIC 2017
BPIC_USERS = ["User_1", "User_2", "User_3"]
ENDING_LIFECYCLES = {"instant": ["complete"], "work item": ["complete", "ate_abort", "withdraw"]}


class ContractViolation(AssertionError):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractViolation(message)


def _reproducible(call: Callable[[np.random.Generator], Any], what: str) -> Any:
    """Same seed -> same answer, i.e. all randomness comes from ``rng``."""
    first = call(np.random.default_rng(42))
    for _ in range(3):
        _require(call(np.random.default_rng(42)) == first,
                 f"{what} is not reproducible: use only the rng argument for randomness")
    return first


def _case(attributes: dict[str, Any] | None = None) -> Case:
    return Case("1", T0, dict(attributes or {}))


def _work_items(process_model: ProcessModel) -> list[str]:
    return [a for a in process_model.activities
            if not isinstance(activity_for(a, _case()), InstantActivity)]


def check_case_generator(generator, now: datetime = T0, n: int = 50) -> None:
    rng = np.random.default_rng(0)
    for _ in range(n):
        t = generator.next_arrival(now, rng)
        _require(isinstance(t, datetime), f"next_arrival must return a datetime, got {t!r}")
        _require(t > now, f"next_arrival must be strictly after now ({now}), got {t}")
        now = t
    _reproducible(lambda r: generator.next_arrival(T0, r), "next_arrival")


def check_case_attribute_model(model, n: int = 50) -> None:
    rng = np.random.default_rng(0)
    samples = [model.sample(T0 + timedelta(hours=i), rng) for i in range(n)]
    _require(all(isinstance(a, dict) for a in samples), "sample must return a dict")
    names = {frozenset(a) for a in samples}
    _require(len(names) == 1, f"every case must have the same attribute names, got {names}")
    _require(all(isinstance(k, str) for k in samples[0]), "attribute names must be str")
    _reproducible(lambda r: model.sample(T0, r), "sample")


def check_processing_time_model(model, process_model: ProcessModel,
                                case_attributes: dict[str, Any] | None = None,
                                resource: str = "User_2") -> None:
    for activity in _work_items(process_model):
        for method, call in [
            ("sample", lambda r: model.sample(activity, _case(case_attributes), resource, T0, r)),
            ("waiting_time", lambda r: model.waiting_time(activity, _case(case_attributes), T0, r)),
        ]:
            d = _reproducible(call, f"{method}({activity!r})")
            _require(isinstance(d, timedelta),
                     f"{method}({activity!r}) must return a timedelta, got {d!r}")
            _require(d > timedelta(0), f"{method}({activity!r}) must be positive, got {d}")


def check_branching_model(model, process_model: ProcessModel,
                          case_attributes: dict[str, Any] | None = None) -> None:
    for decision in process_model.decisions():
        chosen = _reproducible(lambda r: model.choose(_case(case_attributes), decision, r),
                               f"choose at {decision.gateway}")
        _require(chosen in decision.options,
                 f"choose at {decision.gateway} returned {chosen}, "
                 f"which is not one of the options {decision.options}")


def check_resource_permissions(model, process_model: ProcessModel) -> None:
    for activity in _work_items(process_model):
        resources = model.resources_for(activity)
        _require(isinstance(resources, list) and all(isinstance(r, str) for r in resources),
                 f"resources_for({activity!r}) must return a list of str, got {resources!r}")
        _require(len(resources) > 0, f"no resource may do {activity!r}; the simulation would "
                                     f"wait for it forever")
        _require(model.resources_for(activity) == resources,
                 f"resources_for({activity!r}) must always return the same list in the same order")


def check_resource_availability(model, resources: list[str] = BPIC_USERS,
                                days: int = 14) -> None:
    now, end = T0, T0 + timedelta(days=days)
    while now < end:
        for r in resources:
            ok = model.is_available(r, now)
            _require(isinstance(ok, (bool, np.bool_)),
                     f"is_available({r!r}, {now}) must return a bool, got {ok!r}")
        nxt = model.next_change(now)
        if nxt is None:
            return
        _require(isinstance(nxt, datetime) and nxt > now,
                 f"next_change({now}) must be None or a datetime after it, got {nxt!r}")
        now = nxt
    _require(any(model.is_available(r, t) for r in resources
                 for t in (T0 + timedelta(hours=h) for h in range(24 * days))),
             f"none of {resources} is ever available in {days} days")


def check_resource_allocation(model, candidates: list[str] = BPIC_USERS) -> None:
    for subset in (candidates, candidates[:1]):
        chosen = _reproducible(lambda r: model.choose("W_Validate application", _case(),
                                                      list(subset), r), "choose")
        _require(chosen in subset, f"choose returned {chosen!r}, not one of the candidates {subset}")


def check_event_attribute_model(model, process_model: ProcessModel,
                                case_attributes: dict[str, Any] | None = None) -> None:
    names = tuple(model.attribute_names)
    clash = set(names) & set(CORE_EVENT_ATTRIBUTES)
    _require(not clash, f"attribute_names must not redeclare core attributes {sorted(clash)}")
    for activity in process_model.activities:
        kind = "instant" if isinstance(activity_for(activity, _case()), InstantActivity) \
            else "work item"
        for lifecycle in ENDING_LIFECYCLES[kind]:
            case = _case(case_attributes)
            before = set(case.attributes)
            attrs = _reproducible(lambda r: model.sample(activity, _case(case_attributes),
                                                         lifecycle, T0, r),
                                  f"sample({activity!r}, {lifecycle!r})")
            model.sample(activity, case, lifecycle, T0, np.random.default_rng(0))
            _require(isinstance(attrs, dict), f"sample must return a dict, got {attrs!r}")
            undeclared = set(attrs) - set(names)
            _require(not undeclared, f"sample({activity!r}) returned {sorted(undeclared)}, "
                                     f"which are not in attribute_names {names}")
            added = set(case.attributes) - before
            _require(not added, f"sample({activity!r}) added new case attribute(s) "
                                f"{sorted(added)}; only change existing ones "
                                f"(use case.runtime for runtime-only state)")
