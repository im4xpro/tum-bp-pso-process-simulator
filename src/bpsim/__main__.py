"""Command line: ``python -m bpsim --start 2026-01-05T08:00 --speed 60``

The CLI sets run control only (input files, start, speed, seed, stop rules,
output). Which component is used for each part is decided by the ``build``
function in that part's folder (e.g. ``bpsim/branching/factory.py``), so
plugging in a real component never touches this file or the engine.

Ctrl-C (or SIGTERM) stops creating cases and finishes the open ones, then
writes the .xes. A second Ctrl-C aborts immediately.
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from . import (branching, case_attributes, case_generator, event_attributes, processing_times,
               resource_allocation, resource_availability, resource_permissions)
from .activities import FixedLifecycle
from .core import EventLog, SimulationConfig, Simulator
from .inputs import Inputs
from .process_model import ProcessModel


def build_simulator(config: SimulationConfig, inputs: Inputs, log: EventLog) -> Simulator:
    return Simulator(
        config=config,
        process_model=ProcessModel.from_bpmn(inputs.bpmn_path),
        case_generator=case_generator.build(inputs),
        case_attributes=case_attributes.build(inputs),
        processing_times=processing_times.build(inputs),
        branching=branching.build(inputs),
        availability=resource_availability.build(inputs),
        permissions=resource_permissions.build(inputs),
        allocation=resource_allocation.build(inputs),
        lifecycle=FixedLifecycle(),  # core: W_ lifecycle decisions, BPIC 2017 shares
        event_attributes=event_attributes.build(inputs),
        log=log,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="bpsim", description="Simulate cases and write an event log.")
    p.add_argument("--bpmn", default="input/final_model_annotated_manual.bpmn")
    p.add_argument("--log", default="input/bpic2017.csv",
                   help="historical event log, passed to the component factories")
    p.add_argument("--start", type=datetime.fromisoformat, default=None,
                   help="simulated start date/time, ISO format (default: now)")
    p.add_argument("--speed", type=float, default=None,
                   help="simulated seconds per real second: 1 = real time, 2 = twice as fast; "
                        "omit to run as fast as possible")
    p.add_argument("--cases", type=int, default=None, help="stop creating cases after this many")
    p.add_argument("--end", type=datetime.fromisoformat, default=None,
                   help="stop creating cases after this simulated date/time")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="output/log", help="writes <out>.csv (live) and <out>.xes")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = SimulationConfig(start_time=args.start or datetime.now().replace(microsecond=0),
                              speed=args.speed, seed=args.seed,
                              max_cases=args.cases, end_time=args.end)
    out = Path(args.out)
    log = EventLog(out.with_suffix(".csv"))
    sim = build_simulator(config, Inputs(Path(args.bpmn), Path(args.log)), log)

    def request_stop(_signum, _frame):
        print("\nstopping: no new cases, finishing open ones (Ctrl-C again to abort)",
              file=sys.stderr)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        sim.stop()

    old_int = signal.signal(signal.SIGINT, request_stop)
    old_term = signal.signal(signal.SIGTERM, request_stop)
    wall_start = time.monotonic()
    try:
        sim.run()
    finally:
        log.close()
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    log.write_xes(out.with_suffix(".xes"))
    print(f"{sim.n_arrived} cases, simulated {config.start_time} -> {sim.now}, "
          f"wall time {time.monotonic() - wall_start:.1f}s -> {out}.csv, {out}.xes",
          file=sys.stderr)


if __name__ == "__main__":
    main()
