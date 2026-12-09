"""The method interface. Every rival and MIDIAN subclass this.

    needs   subset of {"declared", "probe", "reports", "bus"}; the View raises
            on any access outside it (see midian.world.View).
    build   pre-emptive step; may spend budget.b * n * K
            probes through view.probe / view.probe_many.
    fetch   returns an agent id in [0, n); charges hops/comparisons/messages
            through view.ledger.
    observe online update after the runner executed the task; default no-op.
    busy    called by the runner after agents joined or left the current team wave (view.busy changed); default
            no-op (methods that pick through _est.scan_argmax / _decl.scan read view.busy at fetch).
    churn   called by the runner after agents are replaced (departed/arrived are agent-id arrays);
            the new agents have fresh probe indices; default no-op (a method that does nothing routes
            stale picks until observe() corrects them).
"""
from __future__ import annotations

from typing import Any

from ..budget import Budget


class Method:
    name: str = "base"
    needs: frozenset = frozenset()

    def __init__(self, **params: Any):
        self.params = params
        self.view = None

    def build(self, view, budget: Budget) -> None:
        self.view = view

    def fetch(self, task) -> int:
        raise NotImplementedError

    def observe(self, task, agent: int, outcome: int) -> None:
        return None

    def busy(self, agents) -> None:
        return None

    def churn(self, departed, arrived) -> None:
        return None

    def __repr__(self):
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"
