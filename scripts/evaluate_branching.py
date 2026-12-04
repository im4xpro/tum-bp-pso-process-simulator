"""Evaluate the branching models on the full log (Marcel, assignment 1.5).

    .venv/Scripts/python.exe scripts/evaluate_branching.py \
        --bpmn tests/data/final_model_annotated_manual.bpmn --log input/bpic2017.csv

1. Project the log and replay it on the group BPMN (``bpsim.branching.replay``).
   The replay of one case uses only that case and the fixed model (no fitted
   parameters), so replaying all cases once and splitting the decisions by
   case afterwards is equivalent to splitting first. The replay is cached.
2. Split by complete case: random (seeded) and temporal (by case start),
   70/15/15 train/validation/test. Nothing is fitted on validation/test data;
   the L2 strength is chosen on validation log-loss.
3. Classification metrics per decision point on the test cases.
4. Simulation: the engine with the group's current default components and each
   branching model (fitted on train), several seeds; branch shares and loop
   visits are compared with the replayed test cases.

Outputs go to ``--out`` (default output/branching_eval): results.json, report.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from bpsim import (case_attributes, case_generator, event_attributes, processing_times,
                   resource_allocation, resource_availability, resource_permissions)
from bpsim.activities import FixedLifecycle
from bpsim.branching import BranchingModel, RandomBranching
from bpsim.branching.identity import BranchIndex
from bpsim.branching.models import LearnedBranching
from bpsim.branching.replay import extract_decisions, load_traces
from bpsim.branching.training import TrainingConfig, fit, sha256, versions
from bpsim.case import Case
from bpsim.core import SimulationConfig, Simulator
from bpsim.inputs import Inputs
from bpsim.process_model import ProcessModel

L2_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MAX_DECISIONS_PER_CASE = 500  # runaway-loop guard (argmax can loop forever)
EPS = 1e-12


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bpmn", default="tests/data/final_model_annotated_manual.bpmn")
    p.add_argument("--log", default="input/bpic2017.csv")
    p.add_argument("--out", default="output/branching_eval")
    p.add_argument("--seed", type=int, default=2026, help="seed of the random case split")
    p.add_argument("--sim-cases", type=int, default=1000)
    p.add_argument("--sim-seeds", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    pm = ProcessModel.from_bpmn(args.bpmn)
    index = BranchIndex(pm)
    bpmn_hash, log_hash = sha256(args.bpmn), sha256(args.log)
    cache = out / f"replay-{bpmn_hash[:12]}-{log_hash[:12]}.pkl"
    if cache.exists():
        traces, replay = pickle.loads(cache.read_bytes())
    else:
        traces = load_traces(args.log, pm.activities)
        replay = extract_decisions(pm, traces, index=index)
        cache.write_bytes(pickle.dumps((traces, replay)))
    print("replay", replay.stats, flush=True)

    cases = sorted(replay.fitness)
    starts = {c: min(traces.end_times[c]) for c in cases}
    splits = {"random": _split(list(np.random.default_rng(args.seed).permutation(cases))),
              "temporal": _split(sorted(cases, key=lambda c: (starts[c], c)))}
    decisions = {d.gateway: d for d in pm.decisions()}
    by_case = defaultdict(list)
    for s in replay.samples:
        by_case[s.case_id].append(s)

    results = {"bpmn_sha256": bpmn_hash, "log_sha256": log_hash, "split_seed": args.seed,
               "load_stats": traces.stats, "replay_stats": replay.stats,
               "versions": versions(), "splits": {}}
    for split_name, (train, val, test) in splits.items():
        print(f"== split {split_name}: {len(train)}/{len(val)}/{len(test)} cases", flush=True)
        val_s = [s for c in val for s in by_case[c]]
        test_s = [s for c in test for s in by_case[c]]

        # L2 on validation (history-only)
        val_loss = {}
        for l2 in L2_GRID:
            m = fit(pm, traces, replay, TrainingConfig(kind="history", l2=l2), train, index)
            val_loss[l2] = _metrics(m, val_s, decisions, traces)["pooled"]["log_loss"]
            print(f"   l2={l2:g} val log-loss {val_loss[l2]:.4f}", flush=True)
        best = min(val_loss, key=val_loss.get)
        configs = {
            "uniform": None,
            "frequency": TrainingConfig(kind="frequency"),
            "history": TrainingConfig(kind="history", l2=best),
            "history+case_attributes": TrainingConfig(kind="history", l2=best,
                                                      use_case_attributes=True),
            "frequency(fitness=1)": TrainingConfig(kind="frequency", min_fitness=1.0),
            "history(fitness=1)": TrainingConfig(kind="history", l2=best, min_fitness=1.0),
        }
        models = {name: (UniformModel(index) if cfg is None
                         else fit(pm, traces, replay, cfg, train, index))
                  for name, cfg in configs.items()}
        fitting_test = [s for s in test_s if replay.fitness[s.case_id] >= 1.0]
        res = {"cases": {"train": len(train), "validation": len(val), "test": len(test)},
               "test_decisions": len(test_s), "test_decisions_fitting": len(fitting_test),
               "val_log_loss_by_l2": {str(k): v for k, v in val_loss.items()},
               "chosen_l2": best, "configs": {k: (asdict(v) if v else None)
                                               for k, v in configs.items()},
               "classification": {name: _metrics(m, test_s, decisions, traces)
                                  for name, m in models.items()},
               "classification_fitting_test": {
                   name: _metrics(models[name], fitting_test, decisions, traces)["pooled"]
                   for name in ("frequency", "history")}}
        if split_name == "random":
            freq, hist = models["frequency"], models["history"]
            # Hybrid: history only where it reproduces the *validation* cases'
            # branch shares at least as well as the frequency model in simulation.
            val_sim = _simulate_all({"frequency": freq, "history": hist}, args, index, val,
                                    by_case)
            tvd = {name: {g: float(np.mean([r["branch_share_tvd"][g] for r in runs]))
                          for g in runs[0]["branch_share_tvd"]}
                   for name, runs in val_sim["models"].items()}
            chosen = sorted((g for g in hist.classifiers
                             if tvd["history"][g] <= tvd["frequency"][g]),
                            key=lambda g: int(g[1:]))
            hybrid = copy.copy(hist)
            hybrid.gateways = frozenset(chosen)
            res["hybrid"] = {"selected_on": "validation cases, simulation branch-share TVD",
                             "gateways": chosen, "validation_tvd": tvd}
            res["classification"]["hybrid"] = _metrics(hybrid, test_s, decisions, traces)
            print(f"   hybrid gateways (validation): {chosen}", flush=True)
            sim_models = {"uniform": RandomBranching(), "frequency": freq, "history": hist,
                          "hybrid": hybrid, "frequency-argmax": _argmax(freq),
                          "history-argmax": _argmax(hist)}
            res["simulation"] = _simulate_all(sim_models, args, index, test, by_case)
        results["splits"][split_name] = res

    results["runtime_s"] = round(time.time() - t_start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    (out / "report.md").write_text(_report(results), encoding="utf-8")
    print(f"done in {results['runtime_s']} s -> {out}")


def _argmax(model: LearnedBranching) -> LearnedBranching:
    m = copy.copy(model)
    m.routing = "argmax"
    return m


def _split(ordered: list[str]) -> tuple[list[str], list[str], list[str]]:
    n = len(ordered)
    a, b = int(0.7 * n), int(0.85 * n)
    return ordered[:a], ordered[a:b], ordered[b:]


class UniformModel(LearnedBranching):
    def __init__(self, index):
        self.index = index

    def probabilities(self, case, decision):
        return np.full(len(decision.options), 1.0 / len(decision.options))


# -- classification -------------------------------------------------------------------

def _metrics(model: LearnedBranching, samples, decisions, traces) -> dict:
    per = defaultdict(lambda: {"y": [], "p": []})
    for s in samples:
        d = decisions[s.gateway]
        keys = model.index.resolve(d)
        prob = model.probabilities(Case(s.case_id, datetime(2016, 1, 1), dict(
            traces.attributes.get(s.case_id, {})), list(s.prefix)), d)
        per[s.gateway]["y"].append(keys.index(s.branch))
        per[s.gateway]["p"].append(prob)
    out, total_ll, total_brier, total_acc, n_all = {}, 0.0, 0.0, 0.0, 0
    for g in sorted(per, key=lambda g: int(g[1:]) if g[1:].isdigit() else g):
        y, P = np.array(per[g]["y"]), np.array(per[g]["p"])
        k = P.shape[1]
        pred = P.argmax(axis=1)
        onehot = np.eye(k)[y]
        ll = -np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)).mean()
        brier = ((P - onehot) ** 2).sum(axis=1).mean()
        recalls, f1s = [], []
        for c in range(k):
            tp = int(((pred == c) & (y == c)).sum())
            fn, fp = int(((pred != c) & (y == c)).sum()), int(((pred == c) & (y != c)).sum())
            if tp + fn:
                recalls.append(tp / (tp + fn))
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        present = sorted(set(y.tolist()))
        out[g] = {"n": int(len(y)), "classes_in_test": len(present),
                  "accuracy": float((pred == y).mean()),
                  "balanced_accuracy": float(np.mean(recalls)),
                  "macro_f1": float(np.mean([f1s[c] for c in present])),
                  "log_loss": float(ll), "brier": float(brier),
                  "confusion": [[int(((y == i) & (pred == j)).sum()) for j in range(k)]
                                for i in range(k)]}
        total_ll += ll * len(y); total_brier += brier * len(y)
        total_acc += (pred == y).sum(); n_all += len(y)
    pooled = {"n": n_all, "accuracy": total_acc / max(n_all, 1),
              "log_loss": total_ll / max(n_all, 1), "brier": total_brier / max(n_all, 1)}
    multi = [v for v in out.values() if v["classes_in_test"] > 1]
    pooled["mean_balanced_accuracy_multiclass_gateways"] = (
        float(np.mean([v["balanced_accuracy"] for v in multi])) if multi else None)
    pooled["mean_macro_f1_multiclass_gateways"] = (
        float(np.mean([v["macro_f1"] for v in multi])) if multi else None)
    return {"pooled": pooled, "per_gateway": out}


# -- simulation ---------------------------------------------------------------------

class Recorder(BranchingModel):
    def __init__(self, inner: BranchingModel, index: BranchIndex):
        self.inner, self.index = inner, index
        self.choices: list[tuple[str, str, str | None]] = []  # case, gateway, key
        self.seconds = 0.0
        self.per_case: Counter = Counter()

    def choose(self, case, decision, rng):
        self.per_case[case.case_id] += 1
        if self.per_case[case.case_id] > MAX_DECISIONS_PER_CASE:
            raise RuntimeError(f"case {case.case_id}: more than {MAX_DECISIONS_PER_CASE} "
                               f"decisions (endless loop)")
        t = time.perf_counter()
        option = self.inner.choose(case, decision, rng)
        self.seconds += time.perf_counter() - t
        key = self.index.resolve(decision)[decision.options.index(option)]
        self.choices.append((case.case_id, decision.gateway, key))
        return option


def _visit_profile(rows) -> tuple[dict, dict]:
    """Branch shares per gateway and visit-count histogram (0..4, 5+) per gateway."""
    shares: dict = defaultdict(Counter)
    visits: dict = defaultdict(Counter)
    per_case: dict = defaultdict(Counter)
    cases = set()
    for cid, g, key in rows:
        shares[g][key] += 1
        per_case[cid][g] += 1
        cases.add(cid)
    for cid in cases:
        for g in shares:
            visits[g][min(per_case[cid][g], 5)] += 1
    return shares, visits


def _tvd(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()) or 1, sum(b.values()) or 1
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def _simulate_all(models, args, index, test_cases, by_case) -> dict:
    hist_rows = [(s.case_id, s.gateway, s.branch) for c in test_cases for s in by_case[c]]
    h_shares, h_visits = _visit_profile(hist_rows)
    inputs = Inputs(Path(args.bpmn), Path(args.log))
    other = dict(case_generator=case_generator.build(inputs),
                 case_attributes=case_attributes.build(inputs),
                 processing_times=processing_times.build(inputs),
                 availability=resource_availability.build(inputs),
                 permissions=resource_permissions.build(inputs),
                 allocation=resource_allocation.build(inputs),
                 event_attributes=event_attributes.build(inputs))
    out = {"historical_test_mean_decisions_per_case": len(hist_rows) / len(test_cases),
           "historical_mean_visits": {g: _mean_visits(v) for g, v in h_visits.items()},
           "models": {}}
    for name, model in models.items():
        runs = []
        for seed in args.sim_seeds:
            rec = Recorder(model, index)
            sim = Simulator(config=SimulationConfig(start_time=datetime(2016, 1, 4, 9), seed=seed,
                                                    max_cases=args.sim_cases),
                            process_model=ProcessModel.from_bpmn(args.bpmn), branching=rec,
                            lifecycle=FixedLifecycle(), **other)
            t = time.perf_counter()
            error = None
            try:
                sim.run()
            except RuntimeError as e:  # deadlock / endless loop guard of the engine
                error = str(e)[:200]
            wall = time.perf_counter() - t
            s_shares, s_visits = _visit_profile(rec.choices)
            gws = sorted(h_shares)
            n_dec = {g: sum(h_shares[g].values()) for g in gws}
            weighted = sum(_tvd(s_shares[g], h_shares[g]) * n_dec[g] for g in gws) / sum(n_dec.values())
            runs.append({
                "seed": seed, "error": error, "arrived": sim.n_arrived,
                "finished": sim.n_finished, "wall_s": round(wall, 2),
                "decisions": len(rec.choices),
                "decisions_per_case": len(rec.choices) / max(sim.n_arrived, 1),
                "mean_choose_us": 1e6 * rec.seconds / max(len(rec.choices), 1),
                "branch_share_tvd": {g: _tvd(s_shares[g], h_shares[g]) for g in gws},
                "branch_share_tvd_weighted": weighted,
                "visit_hist_tvd": {g: _tvd(s_visits[g], h_visits[g]) for g in gws},
                "mean_visits": {g: _mean_visits(s_visits[g]) for g in gws},
            })
            print(f"   sim {name} seed {seed}: finished {sim.n_finished}/{sim.n_arrived}, "
                  f"TVD {weighted:.3f}, {wall:.1f}s", flush=True)
        out["models"][name] = runs
    return out


def _mean_visits(hist: Counter) -> float:
    n = sum(hist.values())
    return sum(k * v for k, v in hist.items()) / n if n else 0.0


# -- report -------------------------------------------------------------------------

def _report(r: dict) -> str:
    lines = ["# Branching evaluation", "",
             f"BPMN `{r['bpmn_sha256'][:16]}…`, log `{r['log_sha256'][:16]}…`, "
             f"split seed {r['split_seed']}, runtime {r['runtime_s']} s.", "",
             f"Replay: {json.dumps(r['replay_stats'])}", ""]
    for split, s in r["splits"].items():
        lines += [f"## Split: {split}", "",
                  f"Cases {s['cases']}; test decisions {s['test_decisions']} "
                  f"({s['test_decisions_fitting']} in perfectly fitting cases); "
                  f"L2 chosen on validation: {s['chosen_l2']}", "",
                  "| model | accuracy | log-loss | Brier | mean bal. acc. (multi-class DPs) "
                  "| mean macro-F1 |", "|---|---|---|---|---|---|"]
        for name, m in s["classification"].items():
            p = m["pooled"]
            lines.append(f"| {name} | {p['accuracy']:.4f} | {p['log_loss']:.4f} | "
                         f"{p['brier']:.4f} | {p['mean_balanced_accuracy_multiclass_gateways']:.4f}"
                         f" | {p['mean_macro_f1_multiclass_gateways']:.4f} |")
        lines += ["", "Per decision point (test): log-loss frequency → history; "
                  "balanced accuracy frequency → history", "",
                  "| DP | n | log-loss freq | log-loss hist | bal.acc freq | bal.acc hist |",
                  "|---|---|---|---|---|---|"]
        f, h = s["classification"]["frequency"]["per_gateway"], \
            s["classification"]["history"]["per_gateway"]
        for g in f:
            lines.append(f"| {g} | {f[g]['n']} | {f[g]['log_loss']:.4f} | {h[g]['log_loss']:.4f} "
                         f"| {f[g]['balanced_accuracy']:.4f} | {h[g]['balanced_accuracy']:.4f} |")
        if "hybrid" in s:
            lines += ["", f"Hybrid (history only at {', '.join(s['hybrid']['gateways'])}; "
                          f"selected on {s['hybrid']['selected_on']})"]
        if "simulation" in s:
            sim = s["simulation"]
            lines += ["", "### Simulation (default group components, branching fitted on train; "
                      "error = run aborted)",
                      "", f"Historical test: {sim['historical_test_mean_decisions_per_case']:.2f}"
                      " decisions per case", "",
                      "| model | seed | finished/arrived | decisions/case | weighted branch TVD "
                      "| mean choose µs |", "|---|---|---|---|---|---|"]
            for name, runs in sim["models"].items():
                for run in runs:
                    err = " (error)" if run["error"] else ""
                    lines.append(f"| {name}{err} | {run['seed']} | {run['finished']}/{run['arrived']} "
                                 f"| {run['decisions_per_case']:.2f} | "
                                 f"{run['branch_share_tvd_weighted']:.4f} | "
                                 f"{run['mean_choose_us']:.1f} |")
            lines += ["", "Mean visits per case (historical test vs. simulated, seed mean):", "",
                      "| DP | log | " + " | ".join(sim["models"]) + " |",
                      "|---|---|" + "---|" * len(sim["models"])]
            for g, hv in sorted(sim["historical_mean_visits"].items(),
                                key=lambda kv: int(kv[0][1:])):
                vals = [np.mean([run["mean_visits"][g] for run in runs])
                        for runs in sim["models"].values()]
                lines.append(f"| {g} | {hv:.3f} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
