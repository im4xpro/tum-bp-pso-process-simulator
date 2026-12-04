from __future__ import annotations

import os

from ..inputs import Inputs
from .base import BranchingModel
from .random_branching import RandomBranching
from .training import TrainingConfig, train_or_load

# Selection without touching the CLI or the engine:
#   BPSIM_BRANCHING        history (default) | frequency | random
#   BPSIM_BRANCHING_CACHE  directory for trained artifacts (default
#                          output/branching_cache); empty = no cache
DEFAULT_CACHE = "output/branching_cache"


def build(inputs: Inputs) -> BranchingModel:
    kind = os.environ.get("BPSIM_BRANCHING", "history").strip().lower()
    if kind == "random":
        return RandomBranching()
    cache = os.environ.get("BPSIM_BRANCHING_CACHE", DEFAULT_CACHE) or None
    return train_or_load(inputs, TrainingConfig(kind=kind), cache)
