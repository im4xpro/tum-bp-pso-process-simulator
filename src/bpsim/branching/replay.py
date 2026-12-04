"""Training targets for branching: replay of the historical log on the group model.

1. **Projection** (``load_traces``). One entry per activity *instance*:
   instant A_/O_ events (lifecycle ``complete``) and W_ work items. A work
   item is positioned at its creation (``schedule``) and also carries the
   time it ended (``complete``, ``ate_abort`` or ``withdraw``; paired FIFO per
   case and activity). The group BPMN orders work items by creation: aligned on
   the bundled sample this gives 74 of 100 perfectly fitting cases, versus 0 of
   100 when work items are positioned at their end (see IMPLEMENTATION_LOG).
   ``anchor="end"`` keeps that alternative for comparison. Activities that are
   not in the model are dropped and counted; the simulator can never produce
   them. Equal timestamps keep file order (stable sort).
2. **Alignment** (``extract_decisions``). Every distinct projected trace is
   aligned once on the Petri net (pm4py, state-equation A*). The model part is
   a complete firing sequence, including silent transitions, so every token in
   a choice place is consumed by exactly one transition: the chosen branch.
3. **What the engine knows at the decision.** The engine decides as soon as a
   token reaches a choice place (``ProcessModel._decide``), i.e. right after
   the activity that caused it *finished*, also when the chosen branch then
   waits at an AND-join, and ``Case.history`` holds every activity finished
   until then, in finishing order, including parallel branches. The replay
   gives every token a ready time: a visible transition produces at its end
   time, a silent one when its last input is ready. The prefix of a decision
   with ready time T is every visible firing of the case that ended before T
   (or at T and earlier in the firing sequence), ordered by end time. So the
   training features are built from the same information as ``case.history``
   online: finished activities only, nothing that finished after the decision.
4. Visible model moves (activities the model needs but the log lacks) are put
   into the history at the ready time of their inputs, because the simulator
   would have executed them; log moves are skipped. Alignment fitness is kept
   per case, so callers can filter non-fitting traces.
"""
from __future__ import annotations

import warnings
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..process_model import ProcessModel
from .identity import BranchIndex

END_LIFECYCLES = ("complete", "ate_abort", "withdraw")
CASE_COLUMN = "case:concept:name"
# Retrospective / outcome-like attributes that must never be predictors.
EXCLUDED_ATTRIBUTES = ("Accepted", "Selected", "CreditScore")
DEFAULT_ALIGN_TIMEOUT = 10.0  # seconds per distinct trace


@dataclass
class Traces:
    sequences: dict[str, tuple[str, ...]]          # case id -> projected activities
    end_times: dict[str, tuple[float, ...]]        # case id -> end time (s) per entry
    attributes: dict[str, dict[str, Any]]          # case id -> case attributes at arrival
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionSample:
    case_id: str
    gateway: str
    branch: str | None             # stable branch key (identity.transition_signature)
    prefix: tuple[str, ...]        # activities finished before the decision
    visit: int                     # 0 = first decision at this gateway in the case


@dataclass
class ReplayResult:
    samples: list[DecisionSample]
    fitness: dict[str, float]      # case id -> trace fitness (1.0 = fits)
    stats: dict[str, Any]


def _is_work_item(names: pd.Series) -> pd.Series:
    return ~names.str[:2].isin(["A_", "O_"])  # same rule as activities.activity_for


def load_traces(path: str | Path, activities: Iterable[str], anchor: str = "schedule") -> Traces:
    """Project a BPIC-2017-style CSV onto model activity instances."""
    if anchor not in ("schedule", "end"):
        raise ValueError(f"unknown anchor {anchor!r}")
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    attr_cols = [c for c in header if c.startswith("case:") and c != CASE_COLUMN]
    cols = [CASE_COLUMN, "concept:name", "lifecycle:transition", "time:timestamp", *attr_cols]
    df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False, na_values=[""])
    df = df[df[CASE_COLUMN] != CASE_COLUMN]  # repeated header rows
    n_events, n_cases = len(df), df[CASE_COLUMN].nunique()
    df = df.reset_index(drop=True)
    df["_row"] = np.arange(len(df))
    df["_t"] = pd.to_datetime(df["time:timestamp"], utc=True, format="ISO8601")
    df["_s"] = (df["_t"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

    attributes: dict[str, dict[str, Any]] = {}
    if attr_cols:
        first = df.groupby(CASE_COLUMN, sort=False)[attr_cols].first()
        for cid, row in first.iterrows():
            attributes[str(cid)] = {c.removeprefix("case:"): _value(v) for c, v in row.items()}

    known = set(activities)
    lc, work = df["lifecycle:transition"], _is_work_item(df["concept:name"])
    instant = df[~work & (lc == "complete")].copy()
    instant["_end"] = instant["_s"]
    ends = df[work & lc.isin(END_LIFECYCLES)].copy()
    ends = ends.sort_values([CASE_COLUMN, "_s", "_row"], kind="mergesort")
    ends["_k"] = ends.groupby([CASE_COLUMN, "concept:name"]).cumcount()
    unmatched = 0
    if anchor == "schedule":
        items = df[work & (lc == "schedule")].copy()
        items = items.sort_values([CASE_COLUMN, "_s", "_row"], kind="mergesort")
        items["_k"] = items.groupby([CASE_COLUMN, "concept:name"]).cumcount()
        items = items.merge(ends[[CASE_COLUMN, "concept:name", "_k", "_s"]]
                            .rename(columns={"_s": "_end"}),
                            on=[CASE_COLUMN, "concept:name", "_k"], how="left")
        unmatched = int(items["_end"].isna().sum())
        items["_end"] = items["_end"].fillna(items["_s"])
    else:
        items = ends.copy()
        items["_end"] = items["_s"]
    rows = pd.concat([instant, items], ignore_index=True)
    in_model = rows["concept:name"].isin(known)
    dropped = Counter(rows.loc[~in_model, "concept:name"])
    rows = rows[in_model].sort_values([CASE_COLUMN, "_s", "_row"], kind="mergesort")

    sequences: dict[str, tuple[str, ...]] = {}
    end_times: dict[str, tuple[float, ...]] = {}
    for cid, g in rows.groupby(CASE_COLUMN, sort=False):
        sequences[str(cid)] = tuple(g["concept:name"])
        end_times[str(cid)] = tuple(float(x) for x in g["_end"])
    for cid in df[CASE_COLUMN].unique():
        sequences.setdefault(str(cid), ())
        end_times.setdefault(str(cid), ())

    stats = {"events": n_events, "cases": n_cases, "anchor": anchor,
             "instances": int(len(rows)), "work_items_without_end": unmatched,
             "dropped_not_in_model": dict(sorted(dropped.items())),
             "attribute_columns": [c.removeprefix("case:") for c in attr_cols]}
    return Traces(sequences, end_times, attributes, stats)


def _value(v: Any) -> Any:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def align_variant(process_model: ProcessModel, variant: tuple[str, ...],
                  timeout: float = DEFAULT_ALIGN_TIMEOUT):
    """Optimal alignment of one projected trace; ``None`` if it timed out."""
    from pm4py.algo.conformance.alignments.petri_net import algorithm as alignments
    from pm4py.objects.log.obj import Event, Trace

    trace = Trace([Event({"concept:name": a}) for a in variant])
    params = {"ret_tuple_as_trans_desc": True, "max_align_time_trace": timeout}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return alignments.apply_trace(trace, process_model.net, process_model.im,
                                      process_model.fm, parameters=params)


def firing_from_alignment(alignment) -> list[tuple[str, int | None]]:
    """Model steps of an alignment: (transition name, index of the matched
    trace event or None for a model move)."""
    steps, i = [], 0
    for (log_name, model_name), _ in alignment:
        if model_name == ">>":           # log move
            i += 1
            continue
        if log_name == ">>":             # model move (silent or visible)
            steps.append((model_name, None))
        else:                            # synchronous move
            steps.append((model_name, i))
            i += 1
    return steps


def decisions_from_firing(process_model: ProcessModel, index: BranchIndex,
                          steps: list[tuple[str, int | None]],
                          end_times: tuple[float, ...] | None = None,
                          ) -> tuple[list[tuple[str, str | None, tuple[str, ...]]], bool]:
    """Replay a firing sequence and read off every decision.

    ``steps`` are (transition name, trace index or None). ``end_times`` gives
    the end time of each trace event; without it the firing order is used as
    time (each visible firing one tick later), i.e. a purely sequential log.
    Returns ``[(gateway, branch key, prefix), ...]`` in firing order and
    whether the replay ended exactly in the final marking."""
    by_name = {t.name: t for t in process_model.net.transitions}
    # a token is (ready time, firing index of its producer); ties in time are
    # broken by firing order, which is the order of the log for equal stamps
    tokens: dict[Any, deque] = defaultdict(deque)
    for place, n in process_model.im.items():
        tokens[place].extend([(-np.inf, -1)] * n)
    finished: list[tuple[float, int, str]] = []   # (end time, firing index, activity)
    pending: list[tuple[str, str | None, tuple[float, int]]] = []
    clock = 0.0
    for pos, (name, trace_idx) in enumerate(steps):
        t = by_name[name]
        ready = []
        for arc in t.in_arcs:
            q = tokens[arc.source]
            if not q:
                raise ValueError(f"firing sequence not executable at {name}")
            ready.append(q.popleft())  # FIFO; tokens of one place are indistinguishable
        start = max(ready, default=(-np.inf, -1))
        for arc, r in zip(t.in_arcs, ready):
            gateway = index.gateway_of.get(arc.source.name)
            if gateway is not None:
                pending.append((gateway, index.key_of_transition(gateway, name), r))
        if t.label is not None:
            if end_times is not None and trace_idx is not None:
                done = max(end_times[trace_idx], start[0])
            elif end_times is not None:   # visible model move: no own timestamp
                done = start[0] if np.isfinite(start[0]) else (end_times[0] if end_times else 0.0)
            else:
                clock += 1.0
                done = max(clock, start[0])
            finished.append((done, pos, t.label))
            produced = (done, pos)
        else:
            produced = start
        for arc in t.out_arcs:
            tokens[arc.target].extend([produced] * arc.weight)

    finished.sort()
    out = []
    for gateway, key, token in pending:
        # everything that finished up to the moment the token was produced
        prefix = tuple(a for (done, p, a) in finished if (done, p) <= token)
        out.append((gateway, key, prefix))
    final = {p: len(q) for p, q in tokens.items() if q} == dict(process_model.fm)
    return out, final


def extract_decisions(process_model: ProcessModel, traces: Traces,
                      timeout: float = DEFAULT_ALIGN_TIMEOUT,
                      index: BranchIndex | None = None,
                      case_ids: Iterable[str] | None = None) -> ReplayResult:
    index = index or BranchIndex(process_model)
    labels = {t.name: t.label for t in process_model.net.transitions}
    wanted = set(traces.sequences) if case_ids is None else set(case_ids)
    variants: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for cid in sorted(wanted):
        variants[traces.sequences[cid]].append(cid)

    samples: list[DecisionSample] = []
    fitness: dict[str, float] = {}
    timed_out = not_final = log_moves = visible_model_moves = 0
    for variant in sorted(variants, key=lambda v: (len(v), v)):
        cases = variants[variant]
        result = align_variant(process_model, variant, timeout)
        if result is None or result.get("alignment") is None:
            timed_out += len(cases)
            continue
        steps = firing_from_alignment(result["alignment"])
        log_moves += (len(variant) - sum(i is not None for _, i in steps)) * len(cases)
        visible_model_moves += sum(i is None and labels[n] is not None
                                   for n, i in steps) * len(cases)
        for cid in cases:
            decisions, final = decisions_from_firing(process_model, index, steps,
                                                     traces.end_times.get(cid))
            if not final:
                not_final += 1
                continue
            fitness[cid] = float(result["fitness"])
            visits: Counter = Counter()
            for gateway, key, prefix in decisions:
                samples.append(DecisionSample(cid, gateway, key, prefix, visits[gateway]))
                visits[gateway] += 1

    fits = list(fitness.values())
    stats = {
        "cases": len(wanted), "variants": len(variants),
        "aligned_cases": len(fitness), "timed_out_cases": timed_out,
        "not_final_cases": not_final,
        "perfectly_fitting_cases": sum(f >= 1.0 for f in fits),
        "mean_fitness": (sum(fits) / len(fits)) if fits else None,
        "log_moves": log_moves, "visible_model_moves": visible_model_moves,
        "decisions": len(samples), "align_timeout_s": timeout,
    }
    return ReplayResult(samples, fitness, stats)

