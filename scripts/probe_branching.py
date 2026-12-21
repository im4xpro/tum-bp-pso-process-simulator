"""Plausibility check of the branching models on concrete case histories (Marcel, 1.5).

    .venv/Scripts/python.exe scripts/probe_branching.py                      # automatic scenarios
    .venv/Scripts/python.exe scripts/probe_branching.py --gateway D10 \
        --history "A_Create Application,A_Submitted,W_Handle leads,..."      # one history of your own

A scenario is a decision point plus the activities a case has finished before it
(``case.history``, exactly what the engine passes to ``choose``). For each scenario
the script shows the branch probabilities of

* history   - the learned model with case history (advanced II),
* frequency - learned branch shares per decision point (basic),
* random    - every branch equally likely (the original stub),

next to what real cases with exactly this history did. The models are fitted on
the training cases of the evaluation split (random, seed 2026, 70/15/15, as in
scripts/evaluate_branching.py); the real cases come from the test cases only, so
the models never saw them. ``--reference all`` compares with all cases instead
(useful for rare histories, but then in-sample).

Automatic scenarios: per decision point with at least two observed branches, the
most frequent test histories plus the one where history and frequency disagree
most (each with at least ``--min-support`` real cases). Besides the scenarios,
the weighted mean distance (TVD) to the real cases over *all* test histories
with enough support is reported, so the result does not rest on picked examples.

Needs the replay cache of scripts/evaluate_branching.py
(output/branching_eval/replay-<bpmn>-<log>.pkl). Writes --out (JSON).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from bpsim.branching.identity import BranchIndex, transition_signature
from bpsim.branching.training import TrainingConfig, fit, sha256
from bpsim.case import Case
from bpsim.process_model import ProcessModel

sys.path.insert(0, str(Path(__file__).parent))
from trace_branching import branch_names  # noqa: E402

MODELS = ("history", "frequency", "random")
SPLIT_SEED = 2026  # same split as scripts/evaluate_branching.py


def split(cases: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    ordered = list(np.random.default_rng(seed).permutation(sorted(cases)))
    a, b = int(0.7 * len(ordered)), int(0.85 * len(ordered))
    return ordered[:a], ordered[a:b], ordered[b:]


def tvd(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def short(prefix: tuple[str, ...]) -> str:
    """History as text, repeated neighbours folded (``W_Call incomplete files x2``)."""
    parts: list[list] = []
    for a in prefix:
        if parts and parts[-1][0] == a:
            parts[-1][1] += 1
        else:
            parts.append([a, 1])
    return " > ".join(a if n == 1 else f"{a} x{n}" for a, n in parts) or "(Start)"


class Probe:
    def __init__(self, args: argparse.Namespace):
        self.pm = ProcessModel.from_bpmn(args.bpmn)
        self.index = BranchIndex(self.pm)
        cache = Path(args.replay_cache) / (f"replay-{sha256(args.bpmn)[:12]}-"
                                           f"{sha256(args.log)[:12]}.pkl")
        if not cache.exists():
            sys.exit(f"replay cache {cache} missing: run scripts/evaluate_branching.py once")
        traces, replay = pickle.loads(cache.read_bytes())
        train, _val, test = split(list(replay.fitness), args.split_seed)
        ref_cases = set(test) if args.reference == "test" else set(replay.fitness)
        t = time.perf_counter()
        self.models = {
            "history": fit(self.pm, traces, replay, TrainingConfig(kind="history"), train,
                           self.index),
            "frequency": fit(self.pm, traces, replay, TrainingConfig(kind="frequency"), train,
                             self.index),
        }
        print(f"models fitted on {len(train)} training cases in {time.perf_counter() - t:.1f}s; "
              f"reference: {args.reference} ({len(ref_cases)} cases)", file=sys.stderr)
        self.decisions = {d.gateway: d for d in self.pm.decisions()}
        names = branch_names(self.pm)
        self.name = {}
        for place in self.pm.choice_places:
            for arc in place.out_arcs:
                self.name[transition_signature(arc.target)] = names[arc.target.name]
        self.real: dict[tuple, Counter] = defaultdict(Counter)  # (gateway, prefix) -> branches
        for s in replay.samples:
            if s.case_id in ref_cases and s.branch is not None:
                self.real[(s.gateway, s.prefix)][s.branch] += 1
        self.meta = {"split_seed": args.split_seed, "train_cases": len(train),
                     "reference": args.reference, "reference_cases": len(ref_cases),
                     "bpmn": args.bpmn, "log": args.log, "bpmn_sha256": sha256(args.bpmn),
                     "log_sha256": sha256(args.log), "min_support": args.min_support,
                     "config": "TrainingConfig() defaults (l2=1e-4, floor=0.01, alpha=1, "
                               "history only)"}

    def probabilities(self, gateway: str, prefix: tuple[str, ...]) -> dict[str, dict]:
        decision = self.decisions[gateway]
        keys = self.index.resolve(decision)
        case = Case(case_id="probe", arrival_time=datetime(2016, 1, 1), history=list(prefix))
        out = {m: dict(zip(keys, self.models[m].probabilities(case, decision)))
               for m in ("history", "frequency")}
        out["random"] = {k: 1 / len(keys) for k in keys}
        return out

    def scenario(self, gateway: str, prefix: tuple[str, ...]) -> dict:
        probs = self.probabilities(gateway, prefix)
        real = self.real.get((gateway, prefix), Counter())
        n = sum(real.values())
        shares = {k: v / n for k, v in real.items()} if n else {}
        keys = list(self.index.keys[gateway])
        return {
            "gateway": gateway, "history": list(prefix), "history_text": short(prefix),
            "history_length": len(prefix), "real_cases": n,
            "branches": [{"key": k, "name": self.name.get(k, k), "real": shares.get(k, 0.0) if n else None,
                          "real_n": real.get(k, 0), **{m: float(probs[m].get(k, 0.0)) for m in MODELS}}
                         for k in keys],
            "tvd": {m: tvd(probs[m], shares) for m in MODELS} if n else None,
        }

    def candidates(self, gateway: str, min_support: int) -> list[tuple[tuple, int]]:
        return sorted(((p, sum(c.values())) for (g, p), c in self.real.items()
                       if g == gateway and sum(c.values()) >= min_support),
                      key=lambda x: (-x[1], x[0]))

    def automatic(self, per_gateway: int, min_support: int) -> list[dict]:
        chosen = []
        for gateway in sorted(self.decisions, key=lambda g: int(g[1:])):
            observed = {k for (g, _), c in self.real.items() if g == gateway for k in c}
            if len(observed) < 2:
                continue
            cands = self.candidates(gateway, min_support)
            if not cands:
                continue
            picked = [p for p, _ in cands[:per_gateway]]
            rest = [p for p, _ in cands[per_gateway:]]
            if rest:  # where the history model departs most from the frequency model
                gap = lambda p: tvd(*(self.probabilities(gateway, p)[m]  # noqa: E731
                                      for m in ("history", "frequency")))
                picked.append(max(rest, key=gap))
            chosen += [dict(self.scenario(gateway, p), pick=("frequent" if i < per_gateway
                                                             else "largest disagreement"))
                       for i, p in enumerate(picked)]
        return chosen

    def overall(self, min_support: int) -> dict:
        """Weighted mean TVD to the real cases over all histories with enough support."""
        rows = defaultdict(lambda: {"groups": 0, "cases": 0, **{m: 0.0 for m in MODELS}})
        for (g, prefix), c in self.real.items():
            n = sum(c.values())
            if n < min_support:
                continue
            probs = self.probabilities(g, prefix)
            shares = {k: v / n for k, v in c.items()}
            for key in (g, "all"):
                r = rows[key]
                r["groups"] += 1
                r["cases"] += n
                for m in MODELS:
                    r[m] += n * tvd(probs[m], shares)
        out = {}
        for key, r in rows.items():
            out[key] = {"groups": r["groups"], "decisions": r["cases"],
                        **{m: r[m] / r["cases"] for m in MODELS}}
        return dict(sorted(out.items(), key=lambda kv: (kv[0] == "all",
                                                        int(kv[0][1:]) if kv[0][1:].isdigit() else 0)))


def show(s: dict) -> None:
    print(f"\n== {s['gateway']} | {s['history_length']} Aktivitäten bisher | "
          f"{s['real_cases']} echte Fälle mit genau diesem Verlauf"
          + (f" | Auswahl: {s['pick']}" if "pick" in s else ""))
    print(f"   Verlauf: {s['history_text']}")
    print(f"   {'Zweig':58s} {'echt':>7s} {'history':>8s} {'frequency':>10s} {'random':>7s}")
    for b in s["branches"]:
        real = f"{b['real']:.1%}" if b["real"] is not None else "-"
        print(f"   {b['name'][:58]:58s} {real:>7s} {b['history']:>8.1%} {b['frequency']:>10.1%} "
              f"{b['random']:>7.1%}")
    if s["tvd"]:
        best = min(MODELS, key=s["tvd"].get)
        print("   Abstand zu den echten Fällen (TVD): "
              + ", ".join(f"{m} {s['tvd'][m]:.3f}" for m in MODELS) + f"  -> am nächsten: {best}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bpmn", default="input/final_model_annotated_manual.bpmn")
    p.add_argument("--log", default="input/bpic2017.csv")
    p.add_argument("--replay-cache", default="output/branching_eval")
    p.add_argument("--gateway", help="decision point of your own scenario, e.g. D10")
    p.add_argument("--history", help="comma-separated finished activities before the decision")
    p.add_argument("--reference", choices=("test", "all"), default="test")
    p.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    p.add_argument("--per-gateway", type=int, default=2, help="most frequent histories per gateway")
    p.add_argument("--min-support", type=int, default=30, help="real cases a history needs")
    p.add_argument("--out", default="output/plausibility/plausibility.json")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    probe = Probe(args)
    if args.gateway:
        if args.gateway not in probe.decisions:
            sys.exit(f"unknown gateway {args.gateway}; known: {', '.join(sorted(probe.decisions))}")
        prefix = tuple(a.strip() for a in (args.history or "").split(",") if a.strip())
        unknown = set(prefix) - set(probe.pm.activities)
        if unknown:
            sys.exit(f"unknown activities {sorted(unknown)}")
        show(probe.scenario(args.gateway, prefix))
        return

    scenarios = probe.automatic(args.per_gateway, args.min_support)
    for s in scenarios:
        show(s)
    overall = probe.overall(args.min_support)
    print("\n== Gewichteter mittlerer Abstand zu den echten Fällen über alle Verläufe "
          f"mit >= {args.min_support} echten Fällen (TVD, kleiner ist besser)")
    print(f"   {'Gateway':8s} {'Verläufe':>8s} {'Entsch.':>8s} {'history':>8s} {'frequency':>10s} {'random':>7s}")
    for g, r in overall.items():
        print(f"   {g:8s} {r['groups']:>8d} {r['decisions']:>8d} {r['history']:>8.3f} "
              f"{r['frequency']:>10.3f} {r['random']:>7.3f}")
    wins = Counter(min(MODELS, key=s["tvd"].get) for s in scenarios if s["tvd"])
    print(f"\n   Szenarien, in denen das Modell den echten Fällen am nächsten ist: "
          + ", ".join(f"{m} {wins.get(m, 0)}" for m in MODELS) + f" (von {len(scenarios)})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {**probe.meta, "created": datetime.now().isoformat(timespec="seconds")},
                               "scenarios": scenarios, "overall": overall,
                               "closest": {m: wins.get(m, 0) for m in MODELS}},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
