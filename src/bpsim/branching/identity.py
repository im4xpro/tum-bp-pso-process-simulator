"""Stable identity of branches across separate loads of the same BPMN.

``Option.id`` is the name of a Petri-net transition. For most transitions
pm4py derives that name from the BPMN (``sfl_<sequence flow id>`` for silent
flows, the task id for visible ones), but a transition that pm4py *merges*
with an AND-join (D6, D9 in the group model) gets a fresh uuid on every
``ProcessModel.from_bpmn`` call. The engine and this component load the BPMN
separately, so a learned model must not be keyed by raw transition names.

A branch is therefore identified by a *signature*: its label plus the names
of its input and output places. Place names are derived from BPMN ids
(``exi_<gateway>``, ``ent_<node>`` or the sequence flow id) and are stable
across loads (checked in tests/branching/test_identity.py).

At run time only ``Decision``/``Option`` objects are available. An option
whose id is a stable name maps directly to its signature; the remaining
options of a decision (the merged, uuid-named ones) are matched by
elimination among the unmatched signatures with the same activity label.
If that is not unique the option stays unresolved (``None``) and the models
treat it as an unseen branch instead of guessing.
"""
from __future__ import annotations

from ..process_model import Decision, ProcessModel


def transition_signature(transition) -> str:
    ins = sorted(a.source.name for a in transition.in_arcs)
    outs = sorted(a.target.name for a in transition.out_arcs)
    return f"{transition.label or 'tau'}|{','.join(ins)}>{','.join(outs)}"


class BranchIndex:
    """Gateway name -> stable branch keys, built from this component's own
    load of the process model."""

    def __init__(self, process_model: ProcessModel):
        self.place_of: dict[str, str] = {}             # gateway name -> choice place name
        self.gateway_of: dict[str, str] = {}           # choice place name -> gateway name
        self.keys: dict[str, tuple[str, ...]] = {}     # gateway -> all branch keys (sorted)
        self.label_of: dict[str, str | None] = {}      # branch key -> activity label
        self._by_name: dict[str, dict[str, str]] = {}  # gateway -> transition name -> key
        self._cache: dict[tuple, tuple[str | None, ...]] = {}

        for place in process_model.choice_places:
            gateway = process_model.gateway_names.get(place.name, place.name)
            if gateway in self.place_of:
                raise ValueError(f"two decision points share the name {gateway!r}")
            targets = [a.target for a in place.out_arcs]
            sigs = {t.name: transition_signature(t) for t in targets}
            if len(set(sigs.values())) != len(sigs):
                raise ValueError(f"branches of {gateway} are not distinguishable: {sigs}")
            self.place_of[gateway] = place.name
            self.gateway_of[place.name] = gateway
            self.keys[gateway] = tuple(sorted(sigs.values()))
            self._by_name[gateway] = sigs
            for t in targets:
                self.label_of[sigs[t.name]] = t.label

    def key_of_transition(self, gateway: str, transition_name: str) -> str | None:
        return self._by_name.get(gateway, {}).get(transition_name)

    def resolve(self, decision: Decision) -> tuple[str | None, ...]:
        """Branch key for every option of ``decision`` (same order), ``None``
        where the option cannot be identified unambiguously."""
        cache_key = (decision.gateway, decision.options)
        hit = self._cache.get(cache_key)
        if hit is not None:
            return hit
        by_name = self._by_name.get(decision.gateway)
        if by_name is None:
            result: tuple[str | None, ...] = (None,) * len(decision.options)
        else:
            keys: list[str | None] = [by_name.get(o.id) for o in decision.options]
            unused = [k for k in self.keys[decision.gateway] if k not in keys]
            for i, option in enumerate(decision.options):
                if keys[i] is not None:
                    continue
                same_label = [k for k in unused if self.label_of[k] == option.activity]
                open_same = [o for j, o in enumerate(decision.options)
                             if keys[j] is None and o.activity == option.activity]
                if len(same_label) == 1 and len(open_same) == 1:
                    keys[i] = same_label[0]
                    unused.remove(same_label[0])
            result = tuple(keys)
        self._cache[cache_key] = result
        return result
