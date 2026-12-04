"""Whatever build() in src/bpsim/resource_allocation/factory.py returns must satisfy the contract.

Runs without the engine. When you switch build() to your real component, this
test checks it automatically.
"""
from bpsim import contracts as c
from bpsim.resource_allocation import build


def test_built_component_satisfies_the_contract(inputs, process_model):
    c.check_resource_allocation(build(inputs))
