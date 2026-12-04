from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import timedelta

import numpy as np

from ..case import Case

# Abstract Base Class
class LifecycleModel(ABC):

    @abstractmethod
    def withdraw(self, activity, case: Case, rng: np.random.Generator) -> timedelta | None:
        """At schedule: None = the work item will be worked on; otherwise it
        is withdrawn after this delay without ever being started."""

    @abstractmethod
    def suspend(self, activity, case: Case, rng: np.random.Generator) -> bool:
        """After a work segment: True = suspend (wait for the customer),
        False = complete."""

    @abstractmethod
    def resume(self, activity, case: Case, rng: np.random.Generator) -> bool:
        """After the customer wait: True = resume, False = abort (ate_abort)."""


class FixedLifecycle(LifecycleModel):
    """Stub: the same probabilities for every work item. Defaults are the
    shares measured on BPIC 2017 (149,104 work items):
    withdraw 15% of scheduled items; suspend after 84% of work segments;
    resume after 60% of suspensions (otherwise abort); mean delay
    schedule -> withdraw about 46 h (exponential here; heavy-tailed in the log).

    TODO: fit per activity on the log (e.g. W_Call after offers is aborted
    in 90% of cases, W_Handle leads withdrawn in 82%).
    """

    def __init__(self, p_withdraw: float = 0.15, p_suspend: float = 0.84,
                 p_resume: float = 0.60, mean_withdraw_delay: timedelta = timedelta(hours=46)):
        self.p_withdraw = p_withdraw
        self.p_suspend = p_suspend
        self.p_resume = p_resume
        self.mean_withdraw_delay = mean_withdraw_delay

    def withdraw(self, activity, case, rng):
        if rng.random() < self.p_withdraw:
            return _exponential(self.mean_withdraw_delay, rng)
        return None

    def suspend(self, activity, case, rng):
        return bool(rng.random() < self.p_suspend)

    def resume(self, activity, case, rng):
        return bool(rng.random() < self.p_resume)


def _exponential(mean: timedelta, rng: np.random.Generator) -> timedelta:
    return max(timedelta(seconds=rng.exponential(mean.total_seconds())), timedelta(microseconds=1))
