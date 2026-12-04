from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pm4py
from pm4py.objects.bpmn.obj import BPMN
from pm4py.objects.petri_net.obj import Marking, PetriNet

MAX_FIRINGS = 10_000  # guard against endless silent loops


@dataclass(frozen=True)
class Option:
    """One outgoing branch of a decision"""
    id: str
    activity: str | None


@dataclass(frozen=True)
class Decision:
    """An exclusive choice (XOR)"""
    gateway: str
    options: tuple[Option, ...]


class CaseMarking(Counter):
    """Tokens per place for one case, plus the transition each decided
    choice-place token is reserved for."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reserved: dict = {}  # place -> transition


class ProcessModel:
    def __init__(self, net: PetriNet, initial_marking: Marking, final_marking: Marking,
                 gateway_names: dict[str, str] | None = None):
        self.net = net
        self.im = initial_marking
        self.fm = final_marking
        self.gateway_names = gateway_names or {}  # place name -> gateway name
        # Fixed order so that the same seed always gives the same log.
        self.transitions = sorted(net.transitions, key=lambda t: t.name)
        self.activities = sorted({t.label for t in net.transitions if t.label is not None})
        # Places with several outgoing transitions = XOR gateways (decision points).
        self.choice_places = sorted((p for p in net.places if len(p.out_arcs) > 1),
                                    key=lambda p: p.name)
        self._final = Counter(dict(final_marking))

    @classmethod
    def from_bpmn(cls, path: str | Path) -> ProcessModel:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bpmn = pm4py.read_bpmn(str(path))
        net, im, fm = pm4py.convert_to_petri_net(bpmn)
        # pm4py names the place behind an exclusive gateway "exi_<gateway id>".
        names = {f"exi_{n.get_id()}": n.get_name() or n.get_id()
                 for n in bpmn.get_nodes() if isinstance(n, BPMN.ExclusiveGateway)}
        return cls(net, im, fm, names)

    def initial_marking(self) -> CaseMarking:
        return CaseMarking(dict(self.im))

    def is_final(self, marking: CaseMarking) -> bool:
        return marking == self._final and not marking.reserved

    def advance(self, marking: CaseMarking,
                choose: Callable[[Decision], Option]) -> list[PetriNet.Transition]:
        """Fire until nothing is enabled. Returns the visible transitions
        that were started (input tokens consumed); the caller executes them
        and calls ``complete`` for each."""
        started = []
        for _ in range(MAX_FIRINGS):
            self._decide(marking, choose)
            enabled = [t for t in self.transitions if self._may_fire(t, marking)]
            if not enabled:
                return started
            t = enabled[0]
            for arc in t.in_arcs:
                marking[arc.source] -= arc.weight
                marking.reserved.pop(arc.source, None)  # the next token is decided anew
            if t.label is None:
                self._produce(marking, t)
            else:
                started.append(t)
        raise RuntimeError(f"more than {MAX_FIRINGS} firings without stopping: endless loop?")

    def decisions(self) -> list[Decision]:
        """Every decision point of the model, with all its options."""
        return [self._decision_at(place)[0] for place in self.choice_places]

    def complete(self, marking: CaseMarking, transition: PetriNet.Transition) -> None:
        self._produce(marking, transition)

    # -- internals --------------------------------------------------------------

    def _decide(self, marking: CaseMarking, choose) -> None:
        """BPMN XOR semantics: a token in a choice place is decided at once,
        among ALL outgoing transitions, and reserved for the chosen one.
        So a branch that flows straight into an AND-join (D6, D9 in the BPIC
        2017 model; pm4py merges branch and join into one transition) can be
        chosen and then waits for its parallel branches, instead of the other
        option firing only because it is the one enabled at that moment."""
        for place in self.choice_places:
            if marking[place] > 0 and place not in marking.reserved:
                decision, options = self._decision_at(place)
                chosen = choose(decision)
                match = [t for t in options if t.name == chosen.id]
                if not match:
                    raise ValueError(f"{chosen} is not one of the options of {decision.gateway}")
                marking.reserved[place] = match[0]

    def _decision_at(self, place) -> tuple[Decision, list[PetriNet.Transition]]:
        options = sorted((a.target for a in place.out_arcs), key=lambda t: t.name)
        name = place.name or ""
        decision = Decision(gateway=self.gateway_names.get(name, name),
                            options=tuple(Option(t.name, t.label) for t in options))
        return decision, options

    @staticmethod
    def _may_fire(t: PetriNet.Transition, marking: CaseMarking) -> bool:
        """Enabled, and no input token is reserved for another transition."""
        return all(marking[a.source] >= a.weight and marking.reserved.get(a.source, t) is t
                   for a in t.in_arcs)

    @staticmethod
    def _produce(marking: CaseMarking, t: PetriNet.Transition) -> None:
        for arc in t.out_arcs:
            marking[arc.target] += arc.weight
