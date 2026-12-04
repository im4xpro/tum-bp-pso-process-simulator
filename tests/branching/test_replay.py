"""Label extraction by alignment/replay on the group model."""
from collections import Counter

import pytest
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from bpsim.branching.identity import BranchIndex
from bpsim.branching.replay import (Traces, decisions_from_firing, extract_decisions,
                                    load_traces)
from bpsim.process_model import ProcessModel


def test_sample_replays_completely(replay, traces):
    s = replay.stats
    assert s["aligned_cases"] == len(traces.sequences) == 100
    assert s["timed_out_cases"] == s["not_final_cases"] == 0
    assert s["perfectly_fitting_cases"] >= 70  # 74 with pm4py 2.7.23.16
    assert all(x.branch is not None for x in replay.samples)


def test_every_decision_point_is_observed(replay, index):
    assert {x.gateway for x in replay.samples} == set(index.keys)


def test_silent_branches_are_labels(replay):
    silent = [x for x in replay.samples if x.branch.startswith("tau|")]
    assert silent and {x.gateway for x in silent} >= {"D12", "D5", "D6", "D9"}


def test_repeat_visits_are_counted_per_visit(replay):
    loops = Counter(x.gateway for x in replay.samples if x.visit > 0)
    assert loops, "the sample contains loops (e.g. several offers)"
    seen: dict = {}
    for x in replay.samples:
        seen.setdefault((x.case_id, x.gateway), []).append(x.visit)
    assert all(v == list(range(len(v))) for v in seen.values())


def test_prefixes_only_contain_model_activities(replay, own_model):
    known = set(own_model.activities)
    assert all(set(x.prefix) <= known for x in replay.samples)


def test_schedule_anchor_fits_better_than_end_anchor(own_model, inputs):
    end = load_traces(inputs.event_log_path, own_model.activities, anchor="end")
    r = extract_decisions(own_model, end, case_ids=list(end.sequences)[:20])
    sched = load_traces(inputs.event_log_path, own_model.activities, anchor="schedule")
    q = extract_decisions(own_model, sched, case_ids=list(sched.sequences)[:20])
    assert q.stats["mean_fitness"] > r.stats["mean_fitness"]


def test_non_fitting_trace_is_aligned_and_flagged(own_model, index):
    seq = ("A_Create Application", "O_Accepted", "A_Submitted")  # nonsense order
    traces = Traces({"bad": seq}, {"bad": (1.0, 2.0, 3.0)}, {})
    r = extract_decisions(own_model, traces, index=index)
    assert r.fitness["bad"] < 1.0
    assert r.samples, "the aligned model path still yields decisions"


# -- causal/temporal prefix on a tiny hand-made net ---------------------------------

def _tiny():
    """start -> split -> (pA: A -> choice{B, tau} -> e1) || (pB: C -> e2) -> join."""
    net = PetriNet("tiny")
    P = {n: PetriNet.Place(n) for n in ["start", "pA", "pB", "exi_g", "e1", "e2", "end"]}
    T = {"split": PetriNet.Transition("split", None), "A": PetriNet.Transition("tA", "A"),
         "B": PetriNet.Transition("tB", "B"), "tau": PetriNet.Transition("ttau", None),
         "C": PetriNet.Transition("tC", "C"), "join": PetriNet.Transition("join", None)}
    for p in P.values():
        net.places.add(p)
    for t in T.values():
        net.transitions.add(t)
    for a, b in [("start", "split"), ("split", "pA"), ("split", "pB"), ("pA", "A"),
                 ("A", "exi_g"), ("exi_g", "B"), ("exi_g", "tau"), ("B", "e1"), ("tau", "e1"),
                 ("pB", "C"), ("C", "e2"), ("e1", "join"), ("e2", "join"), ("join", "end")]:
        add_arc_from_to(P.get(a) or T[a], T.get(b) or P[b], net)
    pm = ProcessModel(net, Marking({P["start"]: 1}), Marking({P["end"]: 1}), {"exi_g": "G"})
    return pm, BranchIndex(pm)


@pytest.mark.parametrize("c_end, expected", [(100.0, ("A",)), (10.0, ("C", "A"))])
def test_parallel_activity_is_in_prefix_only_if_finished_before(c_end, expected):
    pm, index = _tiny()
    steps = [("split", None), ("tC", 0), ("tA", 1), ("tB", 2), ("join", None)]
    decisions, final = decisions_from_firing(pm, index, steps, (c_end, 50.0, 120.0))
    assert final
    (gateway, key, prefix), = decisions
    assert gateway == "G" and key.startswith("B|")
    assert prefix == expected  # finished before the decision, in finishing order


def test_chosen_branch_activity_is_never_in_its_own_prefix():
    pm, index = _tiny()
    steps = [("split", None), ("tA", 0), ("tB", 1), ("tC", 2), ("join", None)]
    (_, _, prefix), = decisions_from_firing(pm, index, steps, (5.0, 5.0, 5.0))[0]
    assert "B" not in prefix and prefix == ("A",)
