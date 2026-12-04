from pathlib import Path

import pytest

from bpsim.inputs import Inputs
from bpsim.process_model import ProcessModel

# Test inputs live in the repository (input/ is gitignored), so the tests also
# run in CI: the BPMN and a 100-case sample of BPIC 2017 (see data/make_sample.py).
DATA = Path(__file__).parent / "data"
BPMN = DATA / "final_model_annotated_manual.bpmn"
EVENT_LOG = DATA / "bpic2017_sample.csv"


@pytest.fixture(scope="session")
def bpmn_path():
    return BPMN


@pytest.fixture(scope="session")
def inputs():
    """What every component factory receives (see bpsim.inputs)."""
    return Inputs(bpmn_path=BPMN, event_log_path=EVENT_LOG)


@pytest.fixture(scope="session")
def process_model():
    return ProcessModel.from_bpmn(BPMN)
