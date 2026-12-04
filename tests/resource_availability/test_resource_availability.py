from datetime import datetime

import pytest

from bpsim.resource_availability import AlwaysAvailable, ResourceAvailability

T0 = datetime(2026, 1, 1, 8, 0)


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        ResourceAvailability()  # type: ignore[abstract]


def test_always_available_never_changes():
    model = AlwaysAvailable()
    assert model.is_available("R1", T0)
    assert model.next_change(T0) is None
