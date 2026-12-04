from datetime import datetime

import numpy as np
import pytest

from bpsim.case import Case
from bpsim.event_attributes import EventAttributeModel, NoEventAttributes

T0 = datetime(2026, 1, 1, 8, 0)


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        EventAttributeModel()  # type: ignore[abstract]


def test_stub_adds_no_attributes():
    model = NoEventAttributes()
    assert model.attribute_names == ()
    assert model.sample("O_Create Offer", Case("1", T0), "complete", T0,
                        np.random.default_rng(0)) == {}
