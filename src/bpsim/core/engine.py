from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

import numpy as np

from ..activities import Activity, LifecycleModel, activity_for
from ..branching import BranchingModel
from ..case import Case
from ..case_attributes import CaseAttributeModel
from ..case_generator import CaseGenerator
from ..event_attributes import EventAttributeModel
from ..process_model import ProcessModel
from ..processing_times import ProcessingTimeModel
from ..resource_allocation import ResourceAllocation
from ..resource_availability import ResourceAvailability
from ..resource_permissions import ResourcePermissions
from .event_log import EventLog

ARRIVAL, TIMER, FINISH, WAKEUP = "arrival", "timer", "finish", "wakeup"
MAX_SLEEP = 1.0  # seconds; wait in chunks so stop() is noticed quickly
MAX_INSTANT_STEPS = 10_000  # activities of one case finishing without time passing
RANDOM_STREAMS = ("arrivals", "attributes", "processing_times", "branching", "allocation",
                  "lifecycle", "event_attributes")


@dataclass(frozen=True)
class SimulationConfig:
    start_time: datetime # Simulation start time
    speed: float | None = None # Speed factor: 1.0 = real time, 2.0 = twice as fast, None = as fast as possible
    seed: int = 0 # Random seed for reproducibility
    max_cases: int | None = None # Maximum number of cases to simulate, None = unlimited
    end_time: datetime | None = None # Simulation end time, None = unlimited

    def __post_init__(self) -> None:
        if self.speed is not None and self.speed <= 0:
            raise ValueError("speed must be positive, or None for as fast as possible")


class Simulator:
    def __init__(self, config: SimulationConfig, process_model: ProcessModel,
                 case_generator: CaseGenerator, case_attributes: CaseAttributeModel,
                 processing_times: ProcessingTimeModel,
                 branching: BranchingModel, availability: ResourceAvailability,
                 permissions: ResourcePermissions, allocation: ResourceAllocation,
                 lifecycle: LifecycleModel, event_attributes: EventAttributeModel,
                 log: EventLog | None = None,
                 wall_clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.config = config
        self.process_model = process_model
        self.case_generator = case_generator
        self.case_attributes = case_attributes
        self.processing_times = processing_times
        self.branching = branching
        self.availability = availability
        self.permissions = permissions
        self.allocation = allocation
        self.lifecycle = lifecycle
        self.event_attributes = event_attributes
        self.log = log if log is not None else EventLog()
        self.log.declare_attributes(event_attributes.attribute_names)
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._stopping = False

    def stop(self) -> None:
        # safe stop
        self._stopping = True

    def run(self) -> EventLog:
        cfg = self.config

        # Create independent random streams for each component, so they can be tested in isolation
        streams = np.random.SeedSequence(cfg.seed).spawn(len(RANDOM_STREAMS))
        self.rng = {name: np.random.default_rng(s) for name, s in zip(RANDOM_STREAMS, streams)}
        
        # Set up simulation state
        self.now = cfg.start_time
        self.n_arrived = 0
        self.n_finished = 0
        self._queue: list = []
        self._seq = itertools.count()
        self._ids = itertools.count(1)
        self._markings: dict[str, Any] = {}
        self._open_activities: dict[str, int] = {}
        self._instant_steps: dict[str, tuple[datetime, int]] = {}
        self._waiting: list[Activity] = [] # activities waiting for a resource
        self._busy: set[str] = set()
        self._wakeup_pending = False
        self._wall_start = self._wall_clock()

        # Main simulation loop
        self._schedule_next_arrival()
        while self._queue:
            event_time, _, kind, payload = heapq.heappop(self._queue)
            self.now = event_time
            self._pace()
            if kind == ARRIVAL:
                self._on_arrival()
            elif kind == TIMER:
                activity, tag = payload
                activity.on_timer(self, tag)
            elif kind == FINISH:
                self._on_finish(payload)
            else:
                self._wakeup_pending = False
            self._allocate()

        if self._waiting:
            stuck = sorted({a.name for a in self._waiting})
            raise RuntimeError(f"no resource can ever do {stuck}; check permissions/availability")
        self.log.flush()
        return self.log

    # -- Services for activities ----------------------

    # Record event to log
    def record(self, activity: Activity, lifecycle: str, resource: str | None,
               attributes: dict[str, Any]) -> None:
        self.log.record(activity.case, activity.name, resource, lifecycle, self.now, attributes)

    # Create unique id
    def new_id(self, prefix: str) -> str:
        return f"{prefix}_{next(self._ids)}"

    # Request resource
    def request_resource(self, activity: Activity) -> None:
        self._waiting.append(activity)

    # Release resource
    def release(self, resource: str) -> None:
        self._busy.discard(resource)

    # Schedule timer
    def schedule(self, activity: Activity, delay: timedelta, tag: str) -> None:
        self._push(self.now + delay, TIMER, (activity, tag))

    # Finish activity, trigger process model to advance
    def finish(self, activity: Activity) -> None:
        self._push(self.now, FINISH, activity)

    # -- Event handlers -------------------------------------------------------------

    def _on_arrival(self) -> None:
        # Create a new case and let it move through the process model. Then schedule the next arrival.
        if self._stopping:
            return
        self.n_arrived += 1 # register case arrival
        
        attributes = self.case_attributes.sample(self.now, self.rng["attributes"])
        case = Case(str(self.n_arrived), self.now, attributes) # create new case with attributes
        self._markings[case.case_id] = self.process_model.initial_marking() # register initial marking in petri net
        self._open_activities[case.case_id] = 0
        
        self._advance(case)
        self._schedule_next_arrival()

    def _schedule_next_arrival(self) -> None:
        cfg = self.config
        if cfg.max_cases is not None and self.n_arrived >= cfg.max_cases:
            return
        t = self.case_generator.next_arrival(self.now, self.rng["arrivals"])
        if self._stopping or (cfg.end_time is not None and t > cfg.end_time):
            return
        self._push(t, ARRIVAL, None)

    def _on_finish(self, activity: Activity) -> None:
        # Finish an activity, update marking and move to next petri net transitions
        case = activity.case
        last, steps = self._instant_steps.get(case.case_id, (None, 0))
        steps = steps + 1 if last == self.now else 1
        
        if steps > MAX_INSTANT_STEPS:
            raise RuntimeError(f"case {case.case_id}: {steps} activities finished without time "
                               f"passing (last: {activity.name}); endless loop of instant activities?")
        
        self._instant_steps[case.case_id] = (self.now, steps)
        case.history.append(activity.name)
        self.process_model.complete(self._markings[case.case_id], activity.transition)
        self._open_activities[case.case_id] -= 1
        
        self._advance(case)

    # -- routing --------------------------------------------------------------------

    def _advance(self, case: Case) -> None:
        # Advance the case through the process model, starting all enabled transitions
        cid = case.case_id
        marking = self._markings[cid]
        started = self.process_model.advance(
            marking, lambda decision: self.branching.choose(case, decision, self.rng["branching"]))
        
        for transition in started:
            self._open_activities[cid] += 1
            activity_for(transition.label, case, transition).on_enabled(self) # callback to activity to start it
        
        # Handle completion of the case: if no more open activities, check if marking is final, otherwise deadlock
        if self._open_activities[cid] == 0:
            if not self.process_model.is_final(marking):
                raise RuntimeError(f"case {cid} is stuck (deadlock) in marking {marking}")
            self.n_finished += 1
            del self._markings[cid], self._open_activities[cid]
            self._instant_steps.pop(cid, None)

    def _allocate(self) -> None:
        # Allocate resources to waiting activities
        still_waiting = []
        
        for activity in self._waiting:
            # Find candidates that are allowed and available, and not busy
            candidates = [r for r in self.permissions.resources_for(activity.name)
                          if r not in self._busy and self.availability.is_available(r, self.now)]
            
            # If no candidates, keep waiting
            if not candidates:
                still_waiting.append(activity)
                continue
            
            # Pick random resource from candidates, mark it busy and call activity callback
            resource = self.allocation.choose(activity.name, activity.case, candidates,
                                              self.rng["allocation"])
            self._busy.add(resource)
            activity.on_resource(self, resource)
            
        self._waiting = still_waiting

        # If there are still waiting activities, schedule a wakeup event at the next availability change
        if self._waiting and not self._wakeup_pending:
            t = self.availability.next_change(self.now)
            if t is not None:
                self._push(t, WAKEUP, None)
                self._wakeup_pending = True

    # -- Queue and clock --------------------------------------------------------------

    def _push(self, at: datetime, kind: str, payload: Any) -> None:
        # Push an event into the queue, which is a heap sorted by time
        if at < self.now:
            raise ValueError(f"cannot schedule {kind} at {at}, clock is at {self.now}")
        heapq.heappush(self._queue, (at, next(self._seq), kind, payload))

    def _pace(self) -> None:
        # Sync simulation time with real time if speed is set; otherwise run as fast as possible
        speed = self.config.speed
        if speed is None:
            return
        target = self._wall_start + (self.now - self.config.start_time).total_seconds() / speed
        while not self._stopping:
            remaining = target - self._wall_clock()
            if remaining <= 0:
                return
            self.log.flush()
            self._sleep(min(remaining, MAX_SLEEP))
