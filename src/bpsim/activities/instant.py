from __future__ import annotations

from .base import Activity

CREATES = {"A_Create Application", "O_Create Offer"}
ID_PREFIX = {"Application": ("Application", "ApplState"), "Offer": ("Offer", "OfferState")}

# InstantActivity is a subclass of Activity that represents activities that complete immediately (without waiting for a resource or timer)
class InstantActivity(Activity):

    def on_enabled(self, sim) -> None:
        creates = self.name in CREATES
        created_prefix, state_prefix = ID_PREFIX.get(self.origin or "", ("Event", "Event"))
        attributes = {}
        
        # If this is an Offer activity that does not create an Offer, record the OfferID from the case runtime
        if self.origin == "Offer" and not creates:
            attributes["OfferID"] = self.case.runtime.get("OfferID")
        
        # Record the complete event
        event_id = self._record_end(sim, "complete", self.case.runtime.get("last_resource"), "Created" if creates else "statechange", created_prefix if creates else state_prefix, **attributes)
        
        # If this is an Offer activity that creates an Offer, store the EventID in the case runtime as OfferID
        if self.origin == "Offer" and creates:
            self.case.runtime["OfferID"] = event_id
        
        sim.finish(self)
