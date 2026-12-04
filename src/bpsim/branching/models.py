"""Learned branching models.

* ``FrequencyBranching`` (basic): per decision point, the relative frequency of
  each branch in the replayed log (counted per visit, so loops count every
  time), with additive smoothing so unseen branches stay possible.
* ``HistoryBranching`` (advanced II): per decision point a multinomial
  logistic regression on features of ``case.history`` (the activities finished
  before the decision); optionally also on case attributes sampled at arrival.
  Branches are *sampled* from the predicted probabilities with the engine's
  RNG (not argmax), so the simulation keeps the variability of the log. A
  small share of the frequency model is mixed in (``floor``) so every branch
  keeps a positive probability. Decision points with too little training data
  or a single observed branch use the frequency model.

Both models are plain data (dicts/lists) plus a ``BranchIndex`` and can be
saved to JSON. Nothing is learned or read from disk inside ``choose``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from ..case import Case
from ..process_model import Decision, Option
from .base import BranchingModel
from .identity import BranchIndex
from .replay import EXCLUDED_ATTRIBUTES

FEATURE_SCHEMA = "history-v1"
START = "<start>"


# -- features -------------------------------------------------------------------

@dataclass
class FeatureSpec:
    """Feature contract shared by training (replayed prefixes) and simulation
    (``case.history``/``case.attributes``)."""
    activities: list[str]                                   # model activity vocabulary
    categorical: dict[str, list[str]] = field(default_factory=dict)  # case attr -> values
    numeric: list[str] = field(default_factory=list)        # case attrs, log1p-scaled

    def __post_init__(self):
        bad = set(self.categorical) | set(self.numeric)
        if bad & set(EXCLUDED_ATTRIBUTES):
            raise ValueError(f"{sorted(bad & set(EXCLUDED_ATTRIBUTES))} are retrospective "
                             f"attributes and must not be predictors")
        self._pos = {a: i for i, a in enumerate(self.activities)}
        self._cat = {k: {v: i for i, v in enumerate(vals)} for k, vals in self.categorical.items()}

    @property
    def size(self) -> int:
        n = 2 * len(self.activities) + 2          # counts, last activity (+ start), length
        n += sum(len(v) for v in self.categorical.values())
        n += 2 * len(self.numeric)                # value + missing indicator
        return n

    def names(self) -> list[str]:
        out = [f"count:{a}" for a in self.activities]
        out += [f"last:{a}" for a in [*self.activities, START]]
        out += ["log_length"]
        for k, vals in self.categorical.items():
            out += [f"{k}={v}" for v in vals]
        for k in self.numeric:
            out += [f"log1p:{k}", f"missing:{k}"]
        return out

    def vector(self, history: Sequence[str], attributes: dict[str, Any] | None = None) -> np.ndarray:
        n_act = len(self.activities)
        x = np.zeros(self.size)
        for a in history:
            i = self._pos.get(a)
            if i is not None:
                x[i] += 1.0
        x[:n_act] = np.log1p(x[:n_act])
        last = self._pos.get(history[-1], None) if history else None
        x[n_act + (last if last is not None else n_act)] = 1.0
        x[2 * n_act + 1] = math.log1p(len(history))
        j = 2 * n_act + 2
        attributes = attributes or {}
        for k, vals in self.categorical.items():
            i = self._cat[k].get(str(attributes.get(k)))
            if i is not None:
                x[j + i] = 1.0                    # unknown / missing value: all zero
            j += len(vals)
        for k in self.numeric:
            v = _number(attributes.get(k))
            if v is None:
                x[j + 1] = 1.0
            else:
                x[j] = math.log1p(max(v, 0.0))
            j += 2
        return x

    def to_dict(self) -> dict:
        return {"schema": FEATURE_SCHEMA, "activities": self.activities,
                "categorical": self.categorical, "numeric": self.numeric}

    @classmethod
    def from_dict(cls, d: dict) -> FeatureSpec:
        if d.get("schema") != FEATURE_SCHEMA:
            raise ValueError(f"feature schema {d.get('schema')!r} != {FEATURE_SCHEMA!r}")
        return cls(list(d["activities"]), {k: list(v) for k, v in d["categorical"].items()},
                   list(d["numeric"]))


def _number(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# -- softmax regression -----------------------------------------------------------

def fit_softmax(X: np.ndarray, y: np.ndarray, n_classes: int, l2: float,
                weights: np.ndarray | None = None, max_iter: int = 500) -> np.ndarray:
    """Multinomial logistic regression, L2 on all but the bias column.
    Deterministic (zero start, L-BFGS). Returns W with shape (K, D+1)."""
    from scipy.optimize import minimize

    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    w_sum = w.sum()
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    mask = np.ones((n_classes, d + 1))
    mask[:, -1] = 0.0

    def loss(theta):
        W = theta.reshape(n_classes, d + 1)
        Z = Xb @ W.T
        Z -= Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        nll = -(w * (Y * logp).sum(axis=1)).sum() / w_sum
        reg = 0.5 * l2 * ((W * mask) ** 2).sum()
        grad = ((np.exp(logp) - Y) * w[:, None]).T @ Xb / w_sum + l2 * W * mask
        return nll + reg, grad.ravel()

    res = minimize(loss, np.zeros(n_classes * (d + 1)), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter})
    return res.x.reshape(n_classes, d + 1)


def softmax_proba(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    z = W[:, :-1] @ x + W[:, -1]
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


# -- models ---------------------------------------------------------------------

class LearnedBranching(BranchingModel):
    """Common part: resolve options to branch keys, sample with the engine RNG."""

    index: BranchIndex
    # "sample" (default): draw from the probabilities with the engine RNG.
    # "argmax": always the most likely branch (deterministic; for comparison).
    routing: str = "sample"

    def probabilities(self, case: Case, decision: Decision) -> np.ndarray:
        raise NotImplementedError

    def choose(self, case: Case, decision: Decision, rng: np.random.Generator) -> Option:
        p = self.probabilities(case, decision)
        if self.routing == "argmax":
            return decision.options[int(np.argmax(p))]
        return decision.options[int(rng.choice(len(p), p=p))]


class FrequencyBranching(LearnedBranching):

    def __init__(self, index: BranchIndex, counts: dict[str, dict[str, float]],
                 alpha: float = 1.0):
        self.index = index
        self.counts = counts
        self.alpha = alpha

    @classmethod
    def fit(cls, index: BranchIndex, samples: Iterable, alpha: float = 1.0) -> FrequencyBranching:
        counts: dict[str, dict[str, float]] = {g: {k: 0.0 for k in keys}
                                               for g, keys in index.keys.items()}
        for s in samples:
            if s.branch is not None and s.gateway in counts:
                counts[s.gateway][s.branch] = counts[s.gateway].get(s.branch, 0.0) + 1.0
        return cls(index, counts, alpha)

    def probabilities(self, case: Case, decision: Decision) -> np.ndarray:
        keys = self.index.resolve(decision)
        table = self.counts.get(decision.gateway, {})
        w = np.array([table.get(k, 0.0) + self.alpha if k is not None else self.alpha
                      for k in keys], dtype=float)
        if w.sum() <= 0:
            return np.full(len(keys), 1.0 / len(keys))
        return w / w.sum()


class HistoryBranching(LearnedBranching):

    def __init__(self, index: BranchIndex, spec: FeatureSpec,
                 classifiers: dict[str, tuple[list[str], np.ndarray]],
                 fallback: FrequencyBranching, floor: float = 0.01,
                 gateways: Iterable[str] | None = None):
        self.index = index
        self.spec = spec
        self.classifiers = classifiers  # gateway -> (branch keys, W)
        self.fallback = fallback
        self.floor = floor
        # None = use the classifier wherever one exists; otherwise only at these
        # decision points (hybrid), the frequency model everywhere else.
        self.gateways = None if gateways is None else frozenset(gateways)

    @classmethod
    def fit(cls, index: BranchIndex, samples: Sequence, spec: FeatureSpec,
            attributes: dict[str, dict[str, Any]] | None = None,
            l2: float | dict[str, float] = 1e-3, min_samples: int = 30,
            floor: float = 0.01, alpha: float = 1.0,
            gateways: Iterable[str] | None = None) -> HistoryBranching:
        fallback = FrequencyBranching.fit(index, samples, alpha)
        attributes = attributes or {}
        by_gateway: dict[str, list] = {}
        for s in samples:
            if s.branch is not None:
                by_gateway.setdefault(s.gateway, []).append(s)
        classifiers = {}
        for gateway in sorted(by_gateway):
            rows = by_gateway[gateway]
            classes = sorted({s.branch for s in rows})
            if len(rows) < min_samples or len(classes) < 2:
                continue
            X, y, w = _design(rows, spec, attributes, classes)
            reg = l2.get(gateway, 1e-3) if isinstance(l2, dict) else l2
            classifiers[gateway] = (classes, fit_softmax(X, y, len(classes), reg, w))
        return cls(index, spec, classifiers, fallback, floor, gateways)

    def model_probabilities(self, gateway: str, history: Sequence[str],
                            attributes: dict[str, Any] | None,
                            keys: Sequence[str | None]) -> np.ndarray | None:
        entry = self.classifiers.get(gateway)
        if entry is None or (self.gateways is not None and gateway not in self.gateways):
            return None
        classes, W = entry
        p_cls = dict(zip(classes, softmax_proba(W, self.spec.vector(history, attributes))))
        p = np.array([p_cls.get(k, 0.0) if k is not None else 0.0 for k in keys])
        return p / p.sum() if p.sum() > 0 else None

    def probabilities(self, case: Case, decision: Decision) -> np.ndarray:
        keys = self.index.resolve(decision)
        base = self.fallback.probabilities(case, decision)
        p = self.model_probabilities(decision.gateway, case.history, case.attributes, keys)
        if p is None:
            return base
        mixed = (1.0 - self.floor) * p + self.floor * base
        return mixed / mixed.sum()


def _design(rows, spec: FeatureSpec, attributes, classes):
    """Feature matrix with identical rows merged (weights = multiplicity)."""
    pos = {k: i for i, k in enumerate(classes)}
    seen: dict[tuple, int] = {}
    X, y, w = [], [], []
    for s in rows:
        key = (s.prefix, pos[s.branch], _attr_key(spec, attributes.get(s.case_id)))
        i = seen.get(key)
        if i is None:
            seen[key] = len(X)
            X.append(spec.vector(s.prefix, attributes.get(s.case_id)))
            y.append(pos[s.branch])
            w.append(1.0)
        else:
            w[i] += 1.0
    return np.array(X), np.array(y), np.array(w)


def _attr_key(spec: FeatureSpec, attrs: dict | None) -> tuple:
    if not attrs or (not spec.categorical and not spec.numeric):
        return ()
    return tuple(str(attrs.get(k)) for k in [*spec.categorical, *spec.numeric])
