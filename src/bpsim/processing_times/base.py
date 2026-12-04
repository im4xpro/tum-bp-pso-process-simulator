"""1.3 Processing times: how long work takes, and how long a case waits for the customer.

Only W_ work items take time (A_/O_ events are instant). A work item is
worked on in one or more segments (see bpsim.activities.work_item):

    start ──work──► suspend ──wait──► resume ──work──► complete
          sample()          waiting_time()     sample()

* ``sample``: length of ONE work segment, from start or resume until
  suspend or complete. Fit it on those intervals in the log
  (start->suspend, start->complete, resume->suspend, resume->complete).
* ``waiting_time``: how long the work item stays suspended until the
  customer replies (1.3 Advanced II); after it, the work item resumes or is
  aborted (that decision is not part of this model). Fit it on
  suspend->resume and suspend->ate_abort.

To implement (Basic): 1) distributions fitted per activity on the event log,
2) a point-estimation ML model using context (case attributes, time,
resource, case.history). Advanced I: probabilistic models.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta

import numpy as np

from ..case import Case


class ProcessingTimeModel(ABC):

    @abstractmethod
    def sample(self, activity: str, case: Case, resource: str, start: datetime,
               rng: np.random.Generator) -> timedelta:
        """Length of one work segment of ``activity`` for ``case``, done by
        ``resource`` starting at ``start``. Must be positive."""

    @abstractmethod
    def waiting_time(self, activity: str, case: Case, start: datetime,
                     rng: np.random.Generator) -> timedelta:
        """How long ``activity`` stays suspended, waiting for the customer,
        from ``start`` (the suspend). Must be positive."""
