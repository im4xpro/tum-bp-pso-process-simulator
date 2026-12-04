"""1.7 Resource permissions: which resources may perform which activity."""
from .base import ResourcePermissions
from .all_permitted import AllPermitted
from .factory import build

__all__ = ['ResourcePermissions', 'AllPermitted', 'build']
