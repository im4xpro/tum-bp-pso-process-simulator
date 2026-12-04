from __future__ import annotations

from .base import Activity

ID_PREFIX = "Workitem"


class WorkItem(Activity):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resource: str | None = None # resource working on it currently
        self.suspensions = 0

    def on_enabled(self, sim) -> None:
        self._log(sim, "schedule", None, "Created")

        delay = sim.lifecycle.withdraw(self, self.case, sim.rng["lifecycle"])
        
        if delay is not None:
            sim.schedule(self, delay, "withdraw")
        else:
            sim.request_resource(self) # join the queue for a resource

    def on_resource(self, sim, resource: str) -> None:
        self.resource = resource # assign the resource to this work item
        self.case.runtime["last_resource"] = resource
        
        # First segment = start, every later one is resume
        self._log(sim, "resume" if self.suspensions else "start", resource, "Obtained")
        
        # Duration of the work segment comes from the ProcessingTimeModel
        work = sim.processing_times.sample(self.name, self.case, resource, sim.now, sim.rng["processing_times"])
        sim.schedule(self, work, "work_done")

    def on_timer(self, sim, tag: str) -> None:
        if tag == "withdraw":
            # Removed without ever being worked on.
            self._end(sim, "withdraw", None)

        elif tag == "work_done":
            # The work segment is over: either put aside (suspend) or finished.
            if sim.lifecycle.suspend(self, self.case, sim.rng["lifecycle"]):
                self._log(sim, "suspend", self.resource, "Released")
                self._release(sim)  # the resource is free for other work meanwhile
                self.suspensions += 1
                
                # Wait for the customer, no resource involved. (The waiting time comes from the ProcessingTimeModel.)
                wait = sim.processing_times.waiting_time(self.name, self.case, sim.now,
                                                         sim.rng["processing_times"])
                sim.schedule(self, wait, "customer_reply")
            else:
                self._end(sim, "complete", self.resource)

        elif tag == "customer_reply":
            if sim.lifecycle.resume(self, self.case, sim.rng["lifecycle"]):
                sim.request_resource(self)
            else:
                self._end(sim, "ate_abort", None)

        else:
            raise ValueError(f"unknown timer {tag!r}")

    # -- Helpers -----------------------------------------------------------------

    def _log(self, sim, lifecycle: str, resource: str | None, action: str) -> None:
        """Log an intermediate lifecycle event (no event attributes)."""
        self._record(sim, lifecycle, resource, action, ID_PREFIX)

    def _end(self, sim, lifecycle: str, resource: str | None) -> None:
        """Log the final event (with event attributes), free the resource if
        one is held, and hand the case back to the process model."""
        self._record_end(sim, lifecycle, resource, "Deleted", ID_PREFIX)
        if resource is not None:
            self._release(sim)
        sim.finish(self)

    def _release(self, sim) -> None:
        sim.release(self.resource)
        self.resource = None
