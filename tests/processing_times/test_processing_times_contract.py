"""Whatever build() in src/bpsim/processing_times/factory.py returns must satisfy the contract.

Runs without the engine. When you switch build() to your real component, this
test checks it automatically.
"""
from bpsim import contracts as c
from bpsim.processing_times import build


def test_built_component_satisfies_the_contract(inputs, process_model):
    c.check_processing_time_model(build(inputs), process_model)
