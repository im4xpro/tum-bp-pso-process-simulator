from __future__ import annotations

from .random_branching import RandomBranching

from ..inputs import Inputs
from .base import BranchingModel


def build(inputs: Inputs) -> BranchingModel:
    return RandomBranching()
