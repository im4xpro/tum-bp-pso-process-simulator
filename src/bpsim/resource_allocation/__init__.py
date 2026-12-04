"""1.8 Resource allocation: which of the free, permitted, available"""
from .base import ResourceAllocation
from .random_allocation import RandomAllocation
from .factory import build

__all__ = ['ResourceAllocation', 'RandomAllocation', 'build']
