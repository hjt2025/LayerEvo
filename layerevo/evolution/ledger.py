# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Budget ledger — full-search-cost accounting (paper §3.3, §7.5).

Every payable action charges the ledger: cold start, probes, candidate
generation, failed candidates, surrogate compute, training forward/backward
passes, tool interaction, and promotion validation.  The ledger enforces
*hard* quotas (task count, timeouts, currency caps) — expected costs never
substitute for feasibility.

Cost dimensions follow §7.5: GPU time, model tokens, tool calls,
environment steps, API fees, wall-clock time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Iterator

from layerevo.core.runloop import BudgetExceededError


@dataclass(frozen=True, slots=True)
class BudgetItem:
    """One charged cost item; all fields default to zero."""

    input_tokens: int = 0
    output_tokens: int = 0
    gpu_seconds: float = 0.0
    tool_calls: int = 0
    env_steps: int = 0
    usd: float = 0.0
    wall_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def is_zero(self) -> bool:
        return self == BudgetItem()

    def __add__(self, other: "BudgetItem") -> "BudgetItem":
        if not isinstance(other, BudgetItem):
            return NotImplemented
        return BudgetItem(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            gpu_seconds=self.gpu_seconds + other.gpu_seconds,
            tool_calls=self.tool_calls + other.tool_calls,
            env_steps=self.env_steps + other.env_steps,
            usd=self.usd + other.usd,
            wall_seconds=self.wall_seconds + other.wall_seconds,
        )


@dataclass(frozen=True, slots=True)
class BudgetQuota:
    """Hard ceilings for one evolution run.  ``None`` disables a dimension."""

    total_usd: float | None = None
    total_tokens: int | None = None
    gpu_seconds: float | None = None
    tool_calls: int | None = None
    env_steps: int | None = None
    wall_seconds: float | None = None
    max_actions: int | None = None
    #: Every payable action costs at least this much (§5.2 termination).
    min_action_cost: float = 1e-9

    def allows(self, spent: BudgetItem, actions: int, extra: BudgetItem) -> bool:
        if self.max_actions is not None and actions + 1 > self.max_actions:
            return False
        projected = spent + extra
        checks = (
            (self.total_usd, projected.usd),
            (self.total_tokens, projected.total_tokens),
            (self.gpu_seconds, projected.gpu_seconds),
            (self.tool_calls, projected.tool_calls),
            (self.env_steps, projected.env_steps),
            (self.wall_seconds, projected.wall_seconds),
        )
        return all(limit is None or value <= limit + 1e-9 for limit, value in checks)


@dataclass(slots=True)
class _Charge:
    label: str
    item: BudgetItem
    ts: float


@dataclass(slots=True)
class BudgetLedger:
    """Global cost account for one evolution run (Algorithm 1, line 1).

    ``require_capacity()`` checks a known action bound before execution.
    ``record_actual()`` records incurred cost even if a provider exceeds its
    bound; it then raises to stop further work. Hosts enforce per-task caps.
    """

    quota: BudgetQuota = field(default_factory=BudgetQuota)
    spent: BudgetItem = field(default_factory=BudgetItem)
    charges: list[_Charge] = field(default_factory=list)

    # ── accounting ────────────────────────────────────────────────────────

    @property
    def remaining_usd(self) -> float | None:
        return None if self.quota.total_usd is None else self.quota.total_usd - self.spent.usd

    @property
    def actions(self) -> int:
        return len(self.charges)

    def charge(self, label: str, item: BudgetItem) -> BudgetItem:
        """Record actual cost of ``label``; raises when a quota would break."""
        if not self.quota.allows(self.spent, self.actions, item):
            raise BudgetExceededError(
                f"budget exhausted while charging '{label}': "
                f"spent={self.spent} + {item} exceeds quota {self.quota}"
            )
        self.spent = self.spent + item
        self.charges.append(_Charge(label=label, item=item, ts=time.time()))
        return self.spent

    def require_capacity(self, item: BudgetItem) -> None:
        """Reject a bounded operation before it begins when it cannot fit."""
        if not self.quota.allows(self.spent, self.actions, item):
            raise BudgetExceededError(f"insufficient remaining budget for {item}")

    def record_actual(self, label: str, item: BudgetItem) -> BudgetItem:
        """Record already incurred cost, including an unexpected overrun."""
        allowed = self.quota.allows(self.spent, self.actions, item)
        self.spent = self.spent + item
        self.charges.append(_Charge(label=label, item=item, ts=time.time()))
        if not allowed:
            raise BudgetExceededError(f"actual cost of '{label}' exceeded quota {self.quota}")
        return self.spent

    def charge_wall(self, label: str, seconds: float) -> None:
        self.charge(label, BudgetItem(wall_seconds=seconds))

    def has_budget(self, min_action_cost: float | None = None) -> bool:
        """Whether at least one more payable action fits (Algorithm 1, line 4)."""
        floor = self.quota.min_action_cost if min_action_cost is None else min_action_cost
        probe_item = BudgetItem(usd=floor)
        return self.quota.allows(self.spent, self.actions, probe_item)

    def iter_charges(self) -> Iterator[tuple[str, BudgetItem, float]]:
        for c in self.charges:
            yield c.label, c.item, c.ts

    def by_label(self) -> dict[str, BudgetItem]:
        out: dict[str, BudgetItem] = {}
        for c in self.charges:
            out[c.label] = out.get(c.label, BudgetItem()) + c.item
        return out

    def snapshot(self) -> dict:
        from dataclasses import asdict

        return {
            "quota": {
                k: getattr(self.quota, k)
                for k in (
                    "total_usd",
                    "total_tokens",
                    "gpu_seconds",
                    "tool_calls",
                    "env_steps",
                    "wall_seconds",
                    "max_actions",
                )
            },
            "spent": asdict(self.spent),
            "actions": self.actions,
        }

    def copy(self) -> "BudgetLedger":
        return BudgetLedger(
            quota=replace(self.quota),
            spent=replace(self.spent),
            charges=list(self.charges),
        )
