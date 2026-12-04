"""Whatever build() in src/bpsim/case_attributes/factory.py returns must satisfy the contract.

Runs without the engine. When you switch build() to your real component, this
test checks it automatically.
"""
from bpsim import contracts as c
from bpsim.case_attributes import build


def test_built_component_satisfies_the_contract(inputs):
    c.check_case_attribute_model(build(inputs))


def test_baseline_samples_the_bpic2017_case_attributes(inputs):
    model = build(inputs)
    assert set(model.values) == {"LoanGoal", "ApplicationType", "RequestedAmount"}
    assert len(model.values["LoanGoal"]) == 14
