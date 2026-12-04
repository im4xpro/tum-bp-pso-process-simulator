"""Train branching models from ``Inputs`` and save/load them as JSON artifacts.

The artifact records everything needed to check that it still belongs to the
inputs: SHA-256 of BPMN and log, feature schema, branch keys, training
settings, replay statistics and package versions. A cached artifact is only
reused when BPMN hash, log hash and settings match; otherwise it is retrained.
Training is deterministic (no random split, zero-initialised L-BFGS).
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from ..inputs import Inputs
from ..process_model import ProcessModel
from .identity import BranchIndex
from .models import FeatureSpec, FrequencyBranching, HistoryBranching, LearnedBranching
from .replay import EXCLUDED_ATTRIBUTES, ReplayResult, Traces, extract_decisions, load_traces

ARTIFACT_SCHEMA = "bpsim.branching/1"
CASE_ATTRIBUTES_CATEGORICAL = ("ApplicationType", "LoanGoal")
CASE_ATTRIBUTES_NUMERIC = ("RequestedAmount",)


@dataclass(frozen=True)
class TrainingConfig:
    kind: str = "history"            # "history" or "frequency"
    anchor: str = "schedule"         # projection of work items, see replay.load_traces
    min_fitness: float = 0.0         # drop cases whose alignment fitness is lower
    alpha: float = 1.0               # additive smoothing of branch counts
    l2: float = 1e-4                 # L2 strength; chosen on validation log-loss (both splits)
    min_samples: int = 30            # fewer training decisions -> frequency fallback
    floor: float = 0.01              # share of the frequency model mixed in
    use_case_attributes: bool = False  # add ApplicationType/LoanGoal/RequestedAmount
    align_timeout: float = 10.0
    history_gateways: tuple[str, ...] | None = None  # None = all; else hybrid


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "pandas", "pm4py"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "missing"
    return out


def feature_spec(process_model: ProcessModel, traces: Traces | None,
                 use_case_attributes: bool, case_ids=None) -> FeatureSpec:
    if not use_case_attributes or traces is None:
        return FeatureSpec(list(process_model.activities))
    ids = traces.attributes.keys() if case_ids is None else case_ids
    cats = {}
    for k in CASE_ATTRIBUTES_CATEGORICAL:
        vals = sorted({str(traces.attributes[c].get(k)) for c in ids
                       if c in traces.attributes and traces.attributes[c].get(k) is not None})
        if vals:
            cats[k] = vals
    nums = [k for k in CASE_ATTRIBUTES_NUMERIC if k in traces.stats.get("attribute_columns", [])]
    return FeatureSpec(list(process_model.activities), cats, nums)


def fit(process_model: ProcessModel, traces: Traces, replay: ReplayResult,
        config: TrainingConfig, case_ids=None, index: BranchIndex | None = None
        ) -> LearnedBranching:
    """Fit on the replayed decisions of ``case_ids`` (default: all aligned cases)."""
    index = index or BranchIndex(process_model)
    keep = set(replay.fitness) if case_ids is None else set(case_ids) & set(replay.fitness)
    keep = {c for c in keep if replay.fitness[c] >= config.min_fitness}
    samples = [s for s in replay.samples if s.case_id in keep]
    if config.kind == "frequency":
        return FrequencyBranching.fit(index, samples, config.alpha)
    if config.kind == "history":
        spec = feature_spec(process_model, traces, config.use_case_attributes, keep)
        return HistoryBranching.fit(index, samples, spec, traces.attributes, config.l2,
                                    config.min_samples, config.floor, config.alpha,
                                    config.history_gateways)
    raise ValueError(f"unknown branching kind {config.kind!r}")


def train(inputs: Inputs, config: TrainingConfig) -> tuple[LearnedBranching, dict[str, Any]]:
    process_model = ProcessModel.from_bpmn(inputs.bpmn_path)
    index = BranchIndex(process_model)
    traces = load_traces(inputs.event_log_path, process_model.activities, config.anchor)
    replay = extract_decisions(process_model, traces, config.align_timeout, index)
    model = fit(process_model, traces, replay, config, index=index)
    used = [c for c, f in replay.fitness.items() if f >= config.min_fitness]
    meta = {
        "bpmn_sha256": sha256(inputs.bpmn_path),
        "log_sha256": sha256(inputs.event_log_path),
        "config": asdict(config),
        "split": "all aligned cases with fitness >= min_fitness (no hold-out; "
                 "see scripts/evaluate_branching.py for the evaluation split)",
        "training_cases": len(used),
        "load_stats": traces.stats, "replay_stats": replay.stats,
        "excluded_attributes": list(EXCLUDED_ATTRIBUTES),
        "versions": versions(),
    }
    return model, meta


# -- (de)serialisation -------------------------------------------------------------

def to_artifact(model: LearnedBranching, meta: dict[str, Any]) -> dict[str, Any]:
    art: dict[str, Any] = {"schema": ARTIFACT_SCHEMA, "meta": meta,
                           "branch_keys": {g: list(k) for g, k in model.index.keys.items()}}
    freq = model.fallback if isinstance(model, HistoryBranching) else model
    art["frequency"] = {"alpha": freq.alpha, "counts": freq.counts}
    if isinstance(model, HistoryBranching):
        art["kind"] = "history"
        art["history"] = {
            "features": model.spec.to_dict(), "floor": model.floor,
            "gateways": None if model.gateways is None else sorted(model.gateways),
            "classifiers": {g: {"classes": cls, "weights": W.tolist()}
                            for g, (cls, W) in model.classifiers.items()},
        }
    else:
        art["kind"] = "frequency"
    return art


def from_artifact(art: dict[str, Any], process_model: ProcessModel) -> LearnedBranching:
    if art.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"unknown artifact schema {art.get('schema')!r}")
    index = BranchIndex(process_model)
    saved = {g: tuple(k) for g, k in art["branch_keys"].items()}
    if saved != index.keys:
        raise ValueError("artifact was trained on a different process model (branch keys differ)")
    freq = FrequencyBranching(index, art["frequency"]["counts"], art["frequency"]["alpha"])
    if art["kind"] == "frequency":
        return freq
    h = art["history"]
    classifiers = {g: (list(c["classes"]), np.array(c["weights"], dtype=float))
                   for g, c in h["classifiers"].items()}
    return HistoryBranching(index, FeatureSpec.from_dict(h["features"]), classifiers, freq,
                            h["floor"], h.get("gateways"))


def save(path: str | Path, art: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(art, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def train_or_load(inputs: Inputs, config: TrainingConfig,
                  cache_dir: str | Path | None) -> LearnedBranching:
    """Reuse a cached artifact for exactly these inputs and settings, else train."""
    process_model = ProcessModel.from_bpmn(inputs.bpmn_path)
    if cache_dir is None:
        model, _ = train(inputs, config)
        return model
    bpmn_hash, log_hash = sha256(inputs.bpmn_path), sha256(inputs.event_log_path)
    wanted = json.loads(json.dumps(asdict(config)))  # as stored (tuples become lists)
    settings = hashlib.sha256(json.dumps(wanted, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"{config.kind}-{bpmn_hash[:12]}-{log_hash[:12]}-{settings[:12]}.json"
    if path.exists():
        try:
            art = load(path)
            m = art["meta"]
            if (m["bpmn_sha256"], m["log_sha256"], m["config"]) == (bpmn_hash, log_hash, wanted):
                return from_artifact(art, process_model)
        except (ValueError, KeyError, json.JSONDecodeError):
            pass  # stale or broken cache: retrain below
    model, meta = train(inputs, config)
    try:
        save(path, to_artifact(model, meta))
    except OSError:
        pass  # a read-only checkout still works, just without cache
    return model
