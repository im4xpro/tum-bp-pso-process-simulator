from datetime import datetime

import numpy as np
import pytest

from bpsim.case import Case
from bpsim.branching import BranchingModel, RandomBranching
from bpsim.process_model import Decision, Option

T0 = datetime(2026, 1, 1, 8, 0)


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        BranchingModel()  # type: ignore[abstract]


def test_random_branching_picks_one_of_the_options():
    options = (Option("a", "A"), Option("b", None))
    rng = np.random.default_rng(0)
    picks = {RandomBranching().choose(Case("1", T0), Decision("D1", options), rng) for _ in range(50)}
    assert picks == set(options)
