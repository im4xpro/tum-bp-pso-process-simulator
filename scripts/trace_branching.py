"""Watch the branching component inside a real simulation run.

    .venv/Scripts/python.exe scripts/trace_branching.py --log tests/data/bpic2017_sample.csv --case 1

Builds the simulator exactly like the CLI (bpsim.__main__.build_simulator, so
every component comes from its factory, branching included), wraps the
branching model in a tracer and prints, for the chosen case, every decision:
gateway, what the case has done so far (case.history), the probability of each
branch and the branch that was drawn. Nothing in the core is changed.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np

from bpsim.__main__ import build_simulator
from bpsim.branching import BranchingModel
from bpsim.core import EventLog, SimulationConfig
from bpsim.inputs import Inputs
from bpsim.process_model import ProcessModel


def branch_names(process_model: ProcessModel) -> dict[str, str]:
    """Readable name per transition: its label, or for a silent branch the
    first activities reachable through silent transitions ("-> O_Create Offer")."""
    names = {}
    for t in process_model.net.transitions:
        if t.label is not None:
            names[t.name] = t.label
            continue
        seen, found, todo = set(), set(), deque(a.target for a in t.out_arcs)
        while todo:
            place = todo.popleft()
            if place in seen:
                continue
            seen.add(place)
            if place in process_model.fm:
                found.add("Ende")
            for arc in place.out_arcs:
                nxt = arc.target
                if nxt.label is not None:
                    found.add(nxt.label)
                else:
                    todo.extend(a.target for a in nxt.out_arcs)
        names[t.name] = "still -> " + " | ".join(sorted(found)) if found else "still"
    return names


class Tracer(BranchingModel):
    def __init__(self, inner, names, case_id, out):
        self.inner, self.names, self.case_id, self.out = inner, names, case_id, out
        self.n = 0
        self.visits: Counter = Counter()

    def choose(self, case, decision, rng):
        option = self.inner.choose(case, decision, rng)
        if case.case_id == self.case_id:
            self.n += 1
            self.visits[decision.gateway] += 1
            probs = getattr(self.inner, "probabilities", None)
            p = probs(case, decision) if probs else np.full(len(decision.options),
                                                            1 / len(decision.options))
            last = case.history[-3:] if case.history else ["(Start)"]
            w = self.out.write
            w(f"\n#{self.n:<3} {decision.gateway} (Besuch {self.visits[decision.gateway]}) | "
              f"Historie: {len(case.history)} Aktivitäten, zuletzt: {' > '.join(last)}\n")
            for o, pi in zip(decision.options, p):
                mark = ">>" if o == option else "  "
                bar = "#" * int(round(pi * 30))
                w(f"     {mark} {pi:6.1%} {bar:<30} {self.names.get(o.id, o.id)}\n")
        return option


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpmn", default="tests/data/final_model_annotated_manual.bpmn")
    ap.add_argument("--log", default="tests/data/bpic2017_sample.csv")
    ap.add_argument("--case", default="1", help="case id to trace (1 = first case)")
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    inputs = Inputs(Path(args.bpmn), Path(args.log))
    config = SimulationConfig(start_time=datetime(2016, 1, 4, 9), seed=args.seed,
                              max_cases=args.cases)
    sim = build_simulator(config, inputs, EventLog())
    model = sim.branching
    print(f"Branching-Komponente aus der Factory: {type(model).__name__}"
          + (f" (History an: {', '.join(sorted(model.classifiers))})"
             if hasattr(model, "classifiers") else ""))
    sim.branching = Tracer(model, branch_names(sim.process_model), args.case, sys.stdout)
    sim.run()
    df = sim.log.to_dataframe()
    ends = df[(df["case:concept:name"] == args.case)
              & df["lifecycle:transition"].isin(["complete", "ate_abort", "withdraw"])]
    print(f"\nFall {args.case}: {sim.branching.n} Entscheidungen; beendet "
          f"{sim.n_finished}/{sim.n_arrived} Fälle.")
    print("Ablauf (beendete Aktivitäten):", " > ".join(ends["concept:name"]))


if __name__ == "__main__":
    main()
