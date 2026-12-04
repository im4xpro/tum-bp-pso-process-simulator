"""Whatever build() in src/bpsim/event_attributes/factory.py returns must satisfy the contract.

Runs without the engine. When you switch build() to your real component, this
test checks it automatically.
"""
from bpsim import contracts as c
from bpsim.event_attributes import build


def test_built_component_satisfies_the_contract(inputs, process_model):
    c.check_event_attribute_model(build(inputs), process_model)
