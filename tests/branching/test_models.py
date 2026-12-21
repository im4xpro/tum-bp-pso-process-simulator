"""Frequency (basic) and history (advanced II) branching models."""
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from bpsim import contracts as c
from bpsim.activities import FixedLifecycle
from bpsim.branching import FrequencyBranching, HistoryBranching, build
from bpsim.branching.models import FeatureSpec, fit_softmax, softmax_proba
from bpsim.branching.replay import DecisionSample
from bpsim.branching.training import (TrainingConfig, feature_spec, fit, from_artifact,
                                      to_artifact)
from bpsim.case import Case
from bpsim.case_attributes import RandomCaseAttributes
from bpsim.case_generator import SimpleCaseGenerator
from bpsim.core import SimulationConfig, Simulator
from bpsim.event_attributes import NoEventAttributes
from bpsim.process_model import Decision, Option, ProcessModel
from bpsim.processing_times import ExponentialProcessingTime
from bpsim.resource_allocation import RandomAllocation
from bpsim.resource_availability import AlwaysAvailable
from bpsim.resource_permissions import AllPermitted

T0 = datetime(2016, 1, 4, 9, 0)


@pytest.fixture(scope="module")
def frequency(own_model, traces, replay, index):
    return fit(own_model, traces, replay, TrainingConfig(kind="frequency"), index=index)


@pytest.fixture(scope="module")
def history(own_model, traces, replay, index):
    return fit(own_model, traces, replay, TrainingConfig(kind="history"), index=index)


@pytest.fixture(scope="module")
def engine_model(bpmn_path):
    """A separate load, like the engine's: D6/D9 option ids differ from ours."""
    return ProcessModel.from_bpmn(bpmn_path)


def test_both_models_satisfy_the_contract(frequency, history, engine_model):
    c.check_branching_model(frequency, engine_model)
    c.check_branching_model(history, engine_model)


def test_frequency_matches_smoothed_counts(frequency, replay, engine_model):
    d1 = next(d for d in engine_model.decisions() if d.gateway == "D1")
    keys = frequency.index.resolve(d1)
    n = {k: sum(1 for s in replay.samples if s.gateway == "D1" and s.branch == k) for k in keys}
    expected = np.array([n[k] + 1.0 for k in keys]) / (sum(n.values()) + 2.0)
    assert np.allclose(frequency.probabilities(Case("1", T0), d1), expected)


def test_unseen_branch_keeps_positive_probability(frequency, history, engine_model):
    # D2 has no silent branch in the sample (every D2 visit did W_Handle leads)
    d2 = next(d for d in engine_model.decisions() if d.gateway == "D2")
    for model in (frequency, history):
        p = model.probabilities(Case("1", T0, history=["A_Create Application", "A_Submitted"]), d2)
        assert (p > 0).all() and np.isclose(p.sum(), 1.0)


def test_unknown_decision_falls_back_to_uniform(frequency, history):
    d = Decision("not-in-model", (Option("x", "A"), Option("y", None), Option("z", None)))
    for model in (frequency, history):
        assert np.allclose(model.probabilities(Case("1", T0), d), 1 / 3)


def test_history_changes_the_prediction(history, engine_model):
    """A loop gateway depends on what already happened in the case."""
    changed = False
    for d in engine_model.decisions():
        if d.gateway not in history.classifiers:
            continue
        a = history.probabilities(Case("1", T0, history=["A_Create Application"]), d)
        b = history.probabilities(Case("1", T0, history=["A_Create Application", "O_Create Offer",
                                                         "O_Created", "O_Create Offer",
                                                         "O_Created", "W_Call after offers"]), d)
        changed |= not np.allclose(a, b)
    assert changed


def test_choose_uses_only_the_given_rng(history, engine_model):
    case = Case("1", T0, history=["A_Create Application"])
    for d in engine_model.decisions():
        picks = [history.choose(case, d, np.random.default_rng(7)) for _ in range(3)]
        assert picks[0] == picks[1] == picks[2] and picks[0] in d.options


def test_sampling_follows_the_probabilities(frequency, engine_model):
    d10 = next(d for d in engine_model.decisions() if d.gateway == "D10")
    rng = np.random.default_rng(0)
    case = Case("1", T0)
    picks = [frequency.choose(case, d10, rng) for _ in range(4000)]
    freq = np.array([picks.count(o) for o in d10.options]) / len(picks)
    assert np.allclose(freq, frequency.probabilities(case, d10), atol=0.03)


# -- features -------------------------------------------------------------------

def test_retrospective_attributes_are_rejected():
    with pytest.raises(ValueError):
        FeatureSpec(["A"], {"Selected": ["True"]})
    with pytest.raises(ValueError):
        FeatureSpec(["A"], numeric=["CreditScore"])


def test_missing_and_unknown_attribute_values(own_model):
    spec = FeatureSpec(list(own_model.activities), {"LoanGoal": ["Car", "Home"]},
                       ["RequestedAmount"])
    x_missing = spec.vector(["A_Create Application"], {})
    x_unknown = spec.vector(["A_Create Application"], {"LoanGoal": "Boat",
                                                       "RequestedAmount": "n/a"})
    assert np.array_equal(x_missing, x_unknown)
    assert len(x_missing) == spec.size == len(spec.names())
    assert x_missing[spec.names().index("missing:RequestedAmount")] == 1.0


def test_activities_outside_the_model_are_ignored(own_model):
    spec = feature_spec(own_model, None, False)
    # allclose, not array_equal: log1p(1) + (log1p(2) - log1p(1)) need not round
    # to exactly log1p(2); on Linux CI it differs in the last bit.
    assert np.allclose(spec.vector(["A_Create Application", "W_Assess potential fraud"]),
                       spec.vector(["A_Create Application"]) + _length_shift(spec, 1, 2),
                       rtol=0, atol=1e-12)


def _length_shift(spec, n_before, n_after):
    d = np.zeros(spec.size)
    d[spec.names().index("log_length")] = np.log1p(n_after) - np.log1p(n_before)
    d[spec.names().index("last:<start>")] = 1.0
    d[spec.names().index("last:A_Create Application")] = -1.0
    return d


def test_softmax_regression_learns_a_separable_rule():
    X = np.array([[0.0], [0.0], [1.0], [1.0]] * 10)
    y = np.array([0, 0, 1, 1] * 10)
    W = fit_softmax(X, y, 2, l2=1e-4)
    assert softmax_proba(W, np.array([0.0]))[0] > 0.9
    assert softmax_proba(W, np.array([1.0]))[1] > 0.9


def test_case_attribute_model_variant_trains(own_model, traces, replay, index, engine_model):
    m = fit(own_model, traces, replay, TrainingConfig(use_case_attributes=True), index=index)
    assert "ApplicationType" in m.spec.categorical and m.spec.numeric == ["RequestedAmount"]
    c.check_branching_model(m, engine_model, {"ApplicationType": "New credit",
                                              "LoanGoal": "Car", "RequestedAmount": 5000.0})


def test_min_fitness_filters_training_cases(own_model, traces, replay, index):
    all_cases = fit(own_model, traces, replay, TrainingConfig(kind="frequency"), index=index)
    fitting = fit(own_model, traces, replay, TrainingConfig(kind="frequency", min_fitness=1.0),
                  index=index)
    total = lambda m: sum(sum(v.values()) for v in m.counts.values())
    assert total(fitting) < total(all_cases)


# -- serialisation ------------------------------------------------------------------

def test_artifact_round_trip_on_a_fresh_model_load(history, bpmn_path, engine_model):
    art = json.loads(json.dumps(to_artifact(history, {"note": "test"})))
    loaded = from_artifact(art, ProcessModel.from_bpmn(bpmn_path))
    case = Case("1", T0, history=["A_Create Application", "A_Submitted", "W_Handle leads"])
    for d in engine_model.decisions():
        assert np.allclose(loaded.probabilities(case, d), history.probabilities(case, d))


def test_artifact_for_another_model_is_refused(history, bpmn_path):
    art = to_artifact(history, {})
    art["branch_keys"]["D1"] = ["something else"]
    with pytest.raises(ValueError):
        from_artifact(art, ProcessModel.from_bpmn(bpmn_path))


def test_factory_cache_is_reused(inputs, monkeypatch, tmp_path):
    monkeypatch.setenv("BPSIM_BRANCHING_CACHE", str(tmp_path))
    first = build(inputs)
    files = list(tmp_path.glob("history-*.json"))
    assert len(files) == 1
    meta = json.loads(files[0].read_text())["meta"]
    assert meta["replay_stats"]["aligned_cases"] == 100 and len(meta["log_sha256"]) == 64
    again = build(inputs)
    assert isinstance(again, HistoryBranching)
    assert again.classifiers.keys() == first.classifiers.keys()


@pytest.mark.parametrize("kind, cls", [("frequency", FrequencyBranching),
                                       ("history", HistoryBranching)])
def test_factory_selects_model(inputs, monkeypatch, kind, cls):
    monkeypatch.setenv("BPSIM_BRANCHING", kind)
    assert isinstance(build(inputs), cls)


# -- in the engine ------------------------------------------------------------------

def _simulate(engine_model, branching, seed, cases=40):
    sim = Simulator(
        config=SimulationConfig(start_time=T0, seed=seed, max_cases=cases),
        process_model=engine_model,
        case_generator=SimpleCaseGenerator(timedelta(minutes=10)),
        case_attributes=RandomCaseAttributes({}),
        processing_times=ExponentialProcessingTime(timedelta(minutes=20)),
        branching=branching, availability=AlwaysAvailable(),
        permissions=AllPermitted(["R1", "R2", "R3"]), allocation=RandomAllocation(),
        lifecycle=FixedLifecycle(), event_attributes=NoEventAttributes())
    log = sim.run().to_dataframe()
    return sim, log


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seeded_simulation_terminates_and_repeats(history, engine_model, seed):
    sim, log = _simulate(engine_model, history, seed)
    assert sim.n_arrived == sim.n_finished == 40
    _, again = _simulate(engine_model, history, seed)
    assert log.equals(again)


def test_simulated_branch_shares_follow_the_frequency_model(frequency, engine_model):
    """Engine + frequency model reproduce D1 shares of the sample (64/36)."""
    sim, log = _simulate(engine_model, frequency, seed=5, cases=300)
    submitted = log[log["concept:name"] == "A_Submitted"]["case:concept:name"].nunique()
    assert 0.55 < submitted / 300 < 0.73


# -- routing variants -----------------------------------------------------------------

def test_argmax_routing_picks_the_most_likely_branch(history, engine_model):
    import copy
    m = copy.copy(history)
    m.routing = "argmax"
    case = Case("1", T0, history=["A_Create Application"])
    for d in engine_model.decisions():
        chosen = m.choose(case, d, np.random.default_rng(0))
        assert chosen == d.options[int(np.argmax(m.probabilities(case, d)))]
    c.check_branching_model(m, engine_model)


def test_hybrid_uses_history_only_at_selected_gateways(own_model, traces, replay, index,
                                                       engine_model, frequency):
    hybrid = fit(own_model, traces, replay,
                 TrainingConfig(history_gateways=("D10",)), index=index)
    case = Case("1", T0, history=["A_Create Application", "O_Create Offer", "O_Created",
                                  "O_Sent (mail and online)", "O_Returned"])
    for d in engine_model.decisions():
        p = hybrid.probabilities(case, d)
        if d.gateway == "D10":
            assert not np.allclose(p, frequency.probabilities(case, d))
        else:
            assert np.allclose(p, frequency.probabilities(case, d))


def test_hybrid_survives_artifact_and_cache(inputs, monkeypatch, tmp_path, bpmn_path):
    monkeypatch.setenv("BPSIM_BRANCHING_CACHE", str(tmp_path))
    monkeypatch.setenv("BPSIM_BRANCHING_GATEWAYS", "D10, D9")
    first = build(inputs)
    assert first.gateways == {"D9", "D10"}
    files = list(tmp_path.glob("history-*.json"))
    assert len(files) == 1
    mtime = files[0].stat().st_mtime_ns
    again = build(inputs)  # must come from the cache, not be retrained
    assert again.gateways == {"D9", "D10"}
    assert files[0].stat().st_mtime_ns == mtime and len(list(tmp_path.glob("*.json"))) == 1
    loaded = from_artifact(json.loads(files[0].read_text()), ProcessModel.from_bpmn(bpmn_path))
    assert loaded.gateways == {"D9", "D10"}
