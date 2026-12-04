"""1.6 Resource availabilities: when is a resource working."""
from .base import ResourceAvailability
from .always_available import AlwaysAvailable
from .factory import build

__all__ = ['ResourceAvailability', 'AlwaysAvailable', 'build']
