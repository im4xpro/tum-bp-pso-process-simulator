import pytest
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils import petri_utils

from bpsim.process_model import Decision, Option, ProcessModel


def build(arcs: list[tuple[str, str]], labels: dict[str, str | None], source="i", sink="o"):
    """Toy net from arcs; names in ``labels`` are transitions (label None = silent),
    every other name is a place."""
    net = PetriNet("toy")
    nodes: dict = {}
    for name in {n for arc in arcs for n in arc}:
        if name in labels:
            nodes[name] = PetriNet.Transition(name, labels[name])
            net.transitions.add(nodes[name])
        else:
            nodes[name] = PetriNet.Place(name)
            net.places.add(nodes[name])
    for a, b in arcs:
        petri_utils.add_arc_from_to(nodes[a], nodes[b], net)
    return ProcessModel(net, Marking({nodes[source]: 1}), Marking({nodes[sink]: 1}))


def never(decision):
    raise AssertionError(f"unexpected decision {decision}")


def labels(transitions):
    return sorted(t.label for t in transitions)


def test_sequence_starts_one_activity_and_ends_in_final_marking():
    pm = build([("i", "A"), ("A", "o")], {"A": "A"})
    m = pm.initial_marking()
    [a] = pm.advance(m, never)
    assert a.label == "A" and not pm.is_final(m)
    pm.complete(m, a)
    assert pm.advance(m, never) == []
    assert pm.is_final(m)


def test_and_split_starts_both_branches_without_a_decision():
    pm = build([("i", "split"), ("split", "p1"), ("split", "p2"), ("p1", "B"), ("p2", "C"),
                ("B", "q1"), ("C", "q2"), ("q1", "join"), ("q2", "join"), ("join", "o")],
               {"split": None, "B": "B", "C": "C", "join": None})
    m = pm.initial_marking()
    assert labels(pm.advance(m, never)) == ["B", "C"]


def test_and_join_waits_for_all_branches():
    pm = build([("i", "split"), ("split", "p1"), ("split", "p2"), ("p1", "B"), ("p2", "C"),
                ("B", "q1"), ("C", "q2"), ("q1", "join"), ("q2", "join"), ("join", "o")],
               {"split": None, "B": "B", "C": "C", "join": None})
    m = pm.initial_marking()
    b, c = sorted(pm.advance(m, never), key=lambda t: t.label)
    pm.complete(m, b)
    assert pm.advance(m, never) == [] and not pm.is_final(m)
    pm.complete(m, c)
    assert pm.advance(m, never) == [] and pm.is_final(m)


def test_exclusive_choice_asks_once_and_starts_only_the_chosen_branch():
    pm = build([("i", "B"), ("i", "C"), ("B", "o"), ("C", "o")], {"B": "B", "C": "C"})
    asked = []

    def choose(decision: Decision) -> Option:
        asked.append(decision)
        return next(o for o in decision.options if o.activity == "C")

    m = pm.initial_marking()
    assert labels(pm.advance(m, choose)) == ["C"]
    assert len(asked) == 1
    assert sorted(o.activity for o in asked[0].options) == ["B", "C"]


def test_choice_between_silent_paths_also_goes_through_choose():
    # skip pattern: either do A or skip it via a silent transition
    pm = build([("i", "A"), ("i", "skip"), ("A", "o"), ("skip", "o")],
               {"A": "A", "skip": None})
    m = pm.initial_marking()
    started = pm.advance(m, lambda d: next(o for o in d.options if o.activity is None))
    assert started == [] and pm.is_final(m)


def test_decision_is_named_after_the_gateway():
    pm = build([("i", "B"), ("i", "C"), ("B", "o"), ("C", "o")], {"B": "B", "C": "C"})
    pm.gateway_names = {"i": "D1"}
    seen = []
    pm.advance(pm.initial_marking(), lambda d: seen.append(d.gateway) or d.options[0])
    assert seen == ["D1"]


def test_choosing_an_option_not_offered_is_rejected():
    pm = build([("i", "B"), ("i", "C"), ("B", "o"), ("C", "o")], {"B": "B", "C": "C"})
    with pytest.raises(ValueError):
        pm.advance(pm.initial_marking(), lambda d: Option(id="nope", activity="X"))


def test_endless_silent_loop_is_detected():
    pm = build([("i", "loop"), ("loop", "i"), ("i", "exit"), ("exit", "o")],
               {"loop": None, "exit": None})
    with pytest.raises(RuntimeError):
        pm.advance(pm.initial_marking(), lambda d: next(o for o in d.options if o.id == "loop"))


def test_real_model_loads_with_named_decision_points(bpmn_path):
    pm = ProcessModel.from_bpmn(bpmn_path)
    assert len(pm.activities) == 22
    assert {"D1", "D12"} <= set(pm.gateway_names.values())


# XOR branch that flows straight into an AND-join (D6 and D9 in the real model):
# the decision must not depend on whether the join can fire yet.
XOR_INTO_JOIN = dict(
    arcs=[("i", "split"), ("split", "p1"), ("split", "q0"),
          ("p1", "X"), ("X", "p"), ("p", "loop"), ("loop", "p1"), ("p", "exit"),
          ("q0", "W"), ("W", "q"), ("q", "exit"), ("exit", "o")],
    labels={"split": None, "X": "X", "loop": None, "exit": None, "W": "W"},
)


def start_xor_into_join():
    pm = build(**XOR_INTO_JOIN)
    m = pm.initial_marking()
    w, x = sorted(pm.advance(m, never), key=lambda t: t.label)
    pm.complete(m, x)
    return pm, m, w


def test_decision_offers_a_branch_into_a_join_that_cannot_fire_yet():
    pm, m, _ = start_xor_into_join()
    asked = []
    pm.advance(m, lambda d: asked.append(sorted(o.id for o in d.options)) or d.options[0])
    assert asked == [["exit", "loop"]]


def test_chosen_branch_into_a_join_waits_for_the_parallel_branch():
    pm, m, w = start_xor_into_join()
    exit_ = lambda d: next(o for o in d.options if o.id == "exit")
    assert pm.advance(m, exit_) == [] and not pm.is_final(m)
    pm.complete(m, w)
    assert pm.advance(m, never) == []  # no second decision: the token was already committed
    assert pm.is_final(m)


def test_chosen_loop_is_taken_even_though_the_join_could_not_fire():
    pm, m, _ = start_xor_into_join()
    loop = lambda d: next(o for o in d.options if o.id == "loop")
    assert labels(pm.advance(m, loop)) == ["X"]


def test_decisions_lists_every_decision_point_with_all_its_options(process_model):
    decisions = process_model.decisions()
    assert {d.gateway for d in decisions} == {f"D{i}" for i in range(1, 13)}
    assert all(len(d.options) >= 2 for d in decisions)
