from pathlib import Path

import pytest

from bpsim.inputs import Inputs
from bpsim.process_model import ProcessModel

ROOT = Path(__file__).parents[1]
BPMN = ROOT / "input" / "final_model_annotated_manual.bpmn"
EVENT_LOG = ROOT / "input" / "bpic2017.csv"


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
