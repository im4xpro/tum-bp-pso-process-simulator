"""Compare branching models in otherwise identical simulation runs (Marcel, 1.5).

    .venv/Scripts/python.exe scripts/compare_branching.py --cases 1000
    .venv/Scripts/python.exe scripts/compare_branching.py --modes random history frequency --cases 500

Each mode is one simulation run, built exactly like the CLI
(``bpsim.__main__.build_simulator``, every component from its factory). Only the
branching component differs, selected through ``BPSIM_BRANCHING`` like a normal
``python -m bpsim`` run would select it. Seed, start time, number of cases and
all other components stay the same.

Modes: ``random`` (the original stub, every branch equally likely),
``frequency`` (learned branch shares) and ``history`` (learned, depends on the
case so far; the default of ``python -m bpsim``).

Writes ``<out>/<mode>/log.csv`` and ``.xes`` per run, and ``<out>/summary.md``,
``summary.csv``, ``activities.csv`` and ``data.json`` (input of
``scripts/visualize_comparison.py``) comparing the runs with each other and,
unless ``--no-reference``, with the historical log (``--log``). Every branching
decision of a run is recorded (gateway, stable branch key); the historical
branch shares come from the replay cache of ``scripts/evaluate_branching.py``
if it exists. Nothing in the core or the CLI is changed.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from bpsim.__main__ import build_simulator
from bpsim.branching import BranchingModel
from bpsim.branching.identity import BranchIndex, transition_signature
from bpsim.branching.training import sha256
from bpsim.core import EventLog, SimulationConfig
from bpsim.inputs import Inputs

sys.path.insert(0, str(Path(__file__).parent))
from trace_branching import branch_names  # noqa: E402

MODES = ("random", "frequency", "history")
REFERENCE = "BPIC 2017"
OUTCOMES = ("A_Pending", "A_Denied", "A_Cancelled")  # end states of an application
COLUMNS = {"case:concept:name": "case", "concept:name": "activity",
           "lifecycle:transition": "lifecycle", "time:timestamp": "time"}
INT_ROWS = ("cases", "variants")


class Recorder(BranchingModel):
    """Passes every decision to the real model and counts the chosen branch."""

    def __init__(self, inner: BranchingModel, index: BranchIndex):
        self.inner, self.index = inner, index
        self.counts: Counter = Counter()  # (gateway, branch key) -> decisions

    def choose(self, case, decision, rng):
        option = self.inner.choose(case, decision, rng)
        key = self.index.resolve(decision)[decision.options.index(option)]
        self.counts[(decision.gateway, key)] += 1
        return option


def run(mode: str, args: argparse.Namespace) -> tuple[Path, Recorder, object]:
    out = Path(args.out) / mode / "log"
    config = SimulationConfig(start_time=args.start, speed=None, seed=args.seed,
                              max_cases=args.cases, end_time=None)
    old = os.environ.get("BPSIM_BRANCHING")
    os.environ["BPSIM_BRANCHING"] = mode
    log = EventLog(out.with_suffix(".csv"))
    try:
        sim = build_simulator(config, Inputs(Path(args.bpmn), Path(args.log)), log)
        print(f"[{mode}] using {type(sim.branching).__name__}", flush=True)
        rec = Recorder(sim.branching, BranchIndex(sim.process_model))
        sim.branching = rec
        wall = time.monotonic()
        sim.run()
    finally:
        log.close()
        if old is None:
            os.environ.pop("BPSIM_BRANCHING", None)
        else:
            os.environ["BPSIM_BRANCHING"] = old
    log.write_xes(out.with_suffix(".xes"))
    print(f"[{mode}] {sim.n_arrived} cases ({sim.n_finished} finished) in "
          f"{time.monotonic() - wall:.1f}s -> {out}.csv, {out}.xes", flush=True)
    return out.with_suffix(".csv"), rec, sim


def historical_branches(args: argparse.Namespace) -> tuple[Counter, int] | None:
    """Branch counts of the replayed historical log, from the evaluation's cache."""
    path = Path(args.replay_cache) / (f"replay-{sha256(args.bpmn)[:12]}-"
                                      f"{sha256(args.log)[:12]}.pkl")
    if not path.exists():
        print(f"no replay cache {path}: historical branch shares skipped "
              f"(run scripts/evaluate_branching.py once to create it)", flush=True)
        return None
    _traces, replay = pickle.loads(path.read_bytes())
    return Counter((s.gateway, s.branch) for s in replay.samples), len(replay.fitness)


def gateway_table(sim, recorders: dict, cases: dict, hist) -> dict:
    """Per gateway: readable branch names and counts per run (and the log)."""
    pm, names = sim.process_model, branch_names(sim.process_model)
    table = {}
    for place in pm.choice_places:
        gateway = pm.gateway_names.get(place.name, place.name)
        branches = [{"key": transition_signature(a.target), "name": names[a.target.name]}
                    for a in place.out_arcs]
        sources = {m: r.counts for m, r in recorders.items()}
        if hist is not None:
            sources[REFERENCE] = hist[0]
        table[gateway] = {
            "branches": sorted(branches, key=lambda b: b["name"]),
            "counts": {m: {b["key"]: c[(gateway, b["key"])] for b in branches}
                       for m, c in sources.items()},
            "unresolved": {m: c[(gateway, None)] for m, c in sources.items()},
            "cases": cases,
        }
    order = lambda g: int(g[1:]) if g[1:].isdigit() else 99  # noqa: E731
    return dict(sorted(table.items(), key=lambda kv: order(kv[0])))


def read(path: Path, utc: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=list(COLUMNS), dtype=str).rename(columns=COLUMNS)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=utc)
    return df


def profile(df: pd.DataFrame) -> tuple[dict, pd.Series, dict]:
    """Control-flow figures of one log (complete events only, as in BPIC 2017)."""
    done = df[df["lifecycle"] == "complete"]
    per_case = done.groupby("case", sort=False)["activity"]
    cases = per_case.ngroups
    counts = done.groupby(["case", "activity"]).size().unstack(fill_value=0)
    variants = per_case.agg(tuple)
    ends = done[done["activity"].isin(OUTCOMES)].groupby("case")["activity"].last()
    span = df.groupby("case")["time"].agg(["min", "max"])
    days = (span["max"] - span["min"]).dt.total_seconds() / 86400

    def mean(activity: str) -> float:
        return float(counts[activity].sum() / cases) if activity in counts else 0.0

    def share(activity: str) -> float:
        return float((counts[activity] > 0).mean()) if activity in counts else 0.0

    row = {
        "cases": cases,
        "events/case": len(done) / cases,
        "variants": int(variants.nunique()),
        "variants/case": variants.nunique() / cases,
        **{f"ends {a}": float((ends == a).sum() / cases) for a in OUTCOMES},
        "offers/case (O_Create Offer)": mean("O_Create Offer"),
        "cases with >1 offer": float((counts.get("O_Create Offer", 0) > 1).mean()),
        "W_Validate application/case": mean("W_Validate application"),
        "A_Incomplete/case": mean("A_Incomplete"),
        "cases with O_Returned": share("O_Returned"),
        "cases with W_Call incomplete files": share("W_Call incomplete files"),
        "duration median (days)": float(days.median()),
        "duration mean (days)": float(days.mean()),
    }
    per_activity = (done["activity"].value_counts() / cases).rename("per case")
    lengths = per_case.size().value_counts().sort_index()
    detail = {"trace_length": {int(k): int(v) for k, v in lengths.items()},
              "days": [round(float(x), 2) for x in days.quantile([i / 20 for i in range(21)])],
              "top_variants": [{"variant": list(v), "cases": int(n)}
                               for v, n in variants.value_counts().head(10).items()]}
    return row, per_activity, detail


def markdown(df: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    def cell(v) -> str:
        return "" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| | " + " | ".join(map(str, df.columns)) + " |",
             "|---" * (len(df.columns) + 1) + "|"]
    lines += ["| " + " | ".join([str(i), *(cell(int(v)) if i in INT_ROWS and pd.notna(v)
                                           else cell(v) for v in row)]) + " |"
              for i, row in zip(df.index, df.itertuples(index=False))]
    return "\n".join(lines)


def tvd(a: pd.Series, b: pd.Series) -> float:
    a, b = a / a.sum(), b / b.sum()
    return float(a.subtract(b, fill_value=0).abs().sum() / 2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--modes", nargs="+", choices=MODES, default=["random", "history"])
    p.add_argument("--cases", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", type=datetime.fromisoformat,
                   default=datetime(2016, 1, 4, 8, 0),
                   help="simulated start, fixed so that runs are comparable")
    p.add_argument("--bpmn", default="input/final_model_annotated_manual.bpmn")
    p.add_argument("--log", default="input/bpic2017.csv")
    p.add_argument("--out", default="output/compare_branching")
    p.add_argument("--no-reference", action="store_true",
                   help="skip the comparison with the historical log (saves ~20 s)")
    p.add_argument("--replay-cache", default="output/branching_eval",
                   help="folder of the replay cache written by scripts/evaluate_branching.py")
    args = p.parse_args()
    for path in (args.bpmn, args.log):
        if not Path(path).exists():
            sys.exit(f"not found: {Path(path).resolve()}\n"
                     f"run this from the repository folder (05_Group_Repository)")

    logs, recorders, sims = {}, {}, {}
    for mode in args.modes:
        csv_path, recorders[mode], sims[mode] = run(mode, args)
        logs[mode] = read(csv_path)
    hist = None
    if not args.no_reference:
        print("reading historical log for reference ...", flush=True)
        logs[REFERENCE] = read(Path(args.log), utc=True)
        hist = historical_branches(args)

    rows, acts, details = {}, {}, {}
    for name, df in logs.items():
        rows[name], acts[name], details[name] = profile(df)
    activities = pd.DataFrame(acts).fillna(0.0).sort_index()
    if REFERENCE in activities:
        for name in args.modes:
            rows[name]["activity TVD vs BPIC 2017"] = tvd(activities[name],
                                                          activities[REFERENCE])
    summary = pd.DataFrame(rows)
    cases = {m: sims[m].n_arrived for m in args.modes}
    if hist is not None:
        cases[REFERENCE] = hist[1]
    gateways = gateway_table(sims[args.modes[0]], recorders, cases, hist)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv")
    activities.to_csv(out / "activities.csv")
    text = (f"# Branching comparison\n\n{args.cases} cases per run, seed {args.seed}, "
            f"start {args.start.isoformat()}, BPMN {args.bpmn}\n\n"
            "## Summary (complete events, shares are per case)\n\n"
            + markdown(summary.astype(object))
            + "\n\n## Mean occurrences per case and activity\n\n"
            + markdown(activities) + "\n")
    (out / "summary.md").write_text(text, encoding="utf-8")
    data = {"meta": {"cases": args.cases, "seed": args.seed, "start": args.start.isoformat(),
                     "bpmn": args.bpmn, "log": args.log, "modes": args.modes,
                     "reference": REFERENCE if REFERENCE in logs else None,
                     "bpmn_sha256": sha256(args.bpmn), "log_sha256": sha256(args.log),
                     "created": datetime.now().isoformat(timespec="seconds")},
            "summary": {n: {k: (None if pd.isna(v) else v) for k, v in r.items()}
                        for n, r in summary.to_dict().items()},
            "activities": activities.to_dict(),
            "details": details,
            "gateways": gateways}
    (out / "data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print("\n", summary, "\n\n", activities, sep="")
    print(f"\n-> {out / 'summary.md'}, summary.csv, activities.csv, data.json")


if __name__ == "__main__":
    main()
