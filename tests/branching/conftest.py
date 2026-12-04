import pytest

from bpsim.branching.identity import BranchIndex
from bpsim.branching.replay import extract_decisions, load_traces
from bpsim.process_model import ProcessModel


@pytest.fixture(autouse=True)
def _no_branching_cache(monkeypatch):
    """Branching tests train from the bundled sample and never write a cache."""
    monkeypatch.setenv("BPSIM_BRANCHING_CACHE", "")
    monkeypatch.delenv("BPSIM_BRANCHING", raising=False)


@pytest.fixture(scope="session")
def own_model(bpmn_path):
    """The component's own load of the BPMN (the engine loads it separately)."""
    return ProcessModel.from_bpmn(bpmn_path)


@pytest.fixture(scope="session")
def index(own_model):
    return BranchIndex(own_model)


@pytest.fixture(scope="session")
def traces(own_model, inputs):
    return load_traces(inputs.event_log_path, own_model.activities)


@pytest.fixture(scope="session")
def replay(own_model, traces, index):
    return extract_decisions(own_model, traces, index=index)
