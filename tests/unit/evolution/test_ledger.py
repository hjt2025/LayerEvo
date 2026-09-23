"""Budget ledger tests (paper §7.5)."""

from __future__ import annotations

import pytest

from layerevo.core.runloop import BudgetExceededError
from layerevo.evolution.ledger import BudgetItem, BudgetLedger, BudgetQuota


class TestBudgetItem:
    def test_defaults_are_zero(self):
        item = BudgetItem()
        assert item.total_tokens == 0
        assert item.is_zero

    def test_addition_sums_all_dimensions(self):
        a = BudgetItem(input_tokens=10, output_tokens=5, usd=0.1, env_steps=2)
        b = BudgetItem(input_tokens=1, output_tokens=2, usd=0.05, tool_calls=3)
        c = a + b
        assert c.input_tokens == 11
        assert c.output_tokens == 7
        assert c.total_tokens == 18
        assert c.usd == pytest.approx(0.15)
        assert c.env_steps == 2
        assert c.tool_calls == 3

    def test_addition_with_non_item(self):
        with pytest.raises(TypeError):
            BudgetItem() + 5


class TestBudgetQuota:
    def test_none_limits_disable_dimension(self):
        quota = BudgetQuota()
        assert quota.allows(BudgetItem(usd=1e9), 0, BudgetItem(usd=1e9))

    def test_usd_cap_enforced(self):
        quota = BudgetQuota(total_usd=1.0)
        assert quota.allows(BudgetItem(usd=0.5), 0, BudgetItem(usd=0.5))
        assert not quota.allows(BudgetItem(usd=0.5), 0, BudgetItem(usd=0.6))

    def test_token_cap_uses_total_tokens(self):
        quota = BudgetQuota(total_tokens=100)
        assert quota.allows(BudgetItem(input_tokens=60, output_tokens=30), 0, BudgetItem(input_tokens=5, output_tokens=5))
        assert not quota.allows(BudgetItem(), 0, BudgetItem(input_tokens=200))

    def test_max_actions_cap(self):
        quota = BudgetQuota(max_actions=2)
        assert quota.allows(BudgetItem(), 1, BudgetItem())
        assert not quota.allows(BudgetItem(), 2, BudgetItem())


class TestBudgetLedger:
    def test_charge_accumulates(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=10.0))
        ledger.charge("cold_start", BudgetItem(usd=2.0, input_tokens=100))
        ledger.charge("probe/1", BudgetItem(usd=1.0))
        assert ledger.spent.usd == pytest.approx(3.0)
        assert ledger.actions == 2
        assert ledger.remaining_usd == pytest.approx(7.0)

    def test_charge_raises_on_quota_break(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=1.0))
        ledger.charge("a", BudgetItem(usd=0.9))
        with pytest.raises(BudgetExceededError):
            ledger.charge("b", BudgetItem(usd=0.5))
        # the failing charge must not be recorded
        assert ledger.spent.usd == pytest.approx(0.9)
        assert ledger.actions == 1

    def test_record_actual_keeps_unexpected_overrun(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=1.0))
        with pytest.raises(BudgetExceededError):
            ledger.record_actual("model_call", BudgetItem(usd=1.2))
        assert ledger.spent.usd == pytest.approx(1.2)
        assert ledger.actions == 1

    def test_require_capacity_rejects_before_spending(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=0.1))
        with pytest.raises(BudgetExceededError):
            ledger.require_capacity(BudgetItem(usd=0.2))
        assert ledger.spent.is_zero
        assert ledger.actions == 0

    def test_has_budget(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=1.0, max_actions=1))
        assert ledger.has_budget()
        ledger.charge("a", BudgetItem(usd=0.1))
        assert not ledger.has_budget()  # action cap, not usd cap

    def test_by_label_aggregates(self):
        ledger = BudgetLedger()
        ledger.charge("probe/x", BudgetItem(usd=1.0))
        ledger.charge("probe/x", BudgetItem(usd=2.0))
        ledger.charge("train/y", BudgetItem(usd=5.0))
        by_label = ledger.by_label()
        assert by_label["probe/x"].usd == pytest.approx(3.0)
        assert by_label["train/y"].usd == pytest.approx(5.0)

    def test_snapshot_round_trip(self):
        ledger = BudgetLedger(quota=BudgetQuota(total_usd=5.0, max_actions=3))
        ledger.charge("a", BudgetItem(usd=1.0, input_tokens=10))
        snap = ledger.snapshot()
        assert snap["spent"]["usd"] == pytest.approx(1.0)
        assert snap["actions"] == 1
        assert snap["quota"]["total_usd"] == 5.0

    def test_copy_is_independent(self):
        ledger = BudgetLedger()
        ledger.charge("a", BudgetItem(usd=1.0))
        clone = ledger.copy()
        clone.charge("b", BudgetItem(usd=1.0))
        assert ledger.spent.usd == pytest.approx(1.0)
        assert clone.spent.usd == pytest.approx(2.0)
