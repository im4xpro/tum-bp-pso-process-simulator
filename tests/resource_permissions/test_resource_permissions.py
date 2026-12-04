import pytest

from bpsim.resource_permissions import AllPermitted, ResourcePermissions


def test_interface_is_abstract():
    with pytest.raises(TypeError):
        ResourcePermissions()  # type: ignore[abstract]


def test_all_permitted_allows_every_resource_for_every_activity():
    assert AllPermitted(["R1", "R2"]).resources_for("anything") == ["R1", "R2"]
