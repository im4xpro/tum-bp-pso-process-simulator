"""Stable branch identity across separate BPMN loads (D6/D9 get uuid names)."""
from bpsim.branching.identity import BranchIndex
from bpsim.process_model import Decision, Option, ProcessModel


def test_branch_keys_are_identical_across_loads(bpmn_path, index):
    other = BranchIndex(ProcessModel.from_bpmn(bpmn_path))
    assert other.keys == index.keys
    assert set(index.keys) == {f"D{i}" for i in range(1, 13)}
    assert len(index.keys["D10"]) == 3


def test_engine_options_resolve_to_unique_keys(bpmn_path, index):
    # several fresh loads, as the engine would do them
    for _ in range(3):
        for decision in ProcessModel.from_bpmn(bpmn_path).decisions():
            keys = index.resolve(decision)
            assert None not in keys, decision
            assert sorted(keys) == list(index.keys[decision.gateway])


def test_merged_and_join_options_really_change_name(bpmn_path):
    """Documents why raw Option.id cannot be the model key."""
    a = {d.gateway: {o.id for o in d.options} for d in ProcessModel.from_bpmn(bpmn_path).decisions()}
    b = {d.gateway: {o.id for o in d.options} for d in ProcessModel.from_bpmn(bpmn_path).decisions()}
    changed = {g for g in a if a[g] != b[g]}
    assert changed <= {"D6", "D9"}


def test_unknown_or_ambiguous_options_stay_unresolved(index):
    unknown = Decision("not-a-gateway", (Option("x", None), Option("y", None)))
    assert index.resolve(unknown) == (None, None)
    # D12 has two silent branches; two foreign ids cannot be told apart
    ambiguous = Decision("D12", (Option("foreign-1", None), Option("foreign-2", None)))
    assert index.resolve(ambiguous) == (None, None)
