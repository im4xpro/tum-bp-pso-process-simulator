from datetime import datetime

import numpy as np
import pytest

from bpsim.case import Case
from bpsim.resource_allocation import RandomAllocation, ResourceAllocation

T0 = datetime(2026, 1, 1, 8, 0)


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        ResourceAllocation()  # type: ignore[abstract]


def test_random_allocation_picks_one_of_the_candidates():
    rng = np.random.default_rng(0)
    case = Case("1", T0)
    picks = {RandomAllocation().choose("A", case, ["R1", "R2", "R3"], rng) for _ in range(50)}
    assert picks == {"R1", "R2", "R3"}
