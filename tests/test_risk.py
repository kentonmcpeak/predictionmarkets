"""Tests for execution/risk.py — all risk checks enforce correctly."""

from __future__ import annotations

from pathlib import Path

import pytest

from execution.risk import KillSwitchTriggered, RiskManager, RiskViolation


@pytest.fixture
def risk_manager(tmp_path: Path) -> RiskManager:
    return RiskManager(bankroll=500.0, db_path=tmp_path / "test.db")


class TestPositionLimit:
    def test_within_limit(self, risk_manager: RiskManager):
        # 10% of $500 = $50
        risk_manager.approve_order(500.0, 45.0, "contract-1")

    def test_exceeds_limit(self, risk_manager: RiskManager):
        with pytest.raises(RiskViolation, match="Position"):
            risk_manager.approve_order(500.0, 55.0, "contract-1")

    def test_cumulative_position(self, risk_manager: RiskManager):
        risk_manager.approve_order(500.0, 40.0, "contract-1")
        risk_manager.record_fill("contract-1", 40.0)
        with pytest.raises(RiskViolation, match="Position"):
            risk_manager.approve_order(500.0, 15.0, "contract-1")


class TestTotalExposure:
    def test_within_limit(self, risk_manager: RiskManager):
        # 50% of $500 = $250; size must also pass position limit (10%=$50)
        risk_manager.approve_order(500.0, 45.0, "contract-1")

    def test_exceeds_limit(self, risk_manager: RiskManager):
        # Fill positions via record_fill (bypasses approve_order checks)
        risk_manager.record_fill("contract-1", 45.0)
        risk_manager.record_fill("contract-2", 45.0)
        risk_manager.record_fill("contract-3", 45.0)
        risk_manager.record_fill("contract-4", 45.0)
        risk_manager.record_fill("contract-5", 45.0)
        # total = 225, adding 30 to new contract → 255 > 250
        with pytest.raises(RiskViolation, match="exposure"):
            risk_manager.approve_order(500.0, 30.0, "contract-6")

    def test_multiple_positions(self, risk_manager: RiskManager):
        risk_manager.record_fill("a", 50.0)
        risk_manager.record_fill("b", 50.0)
        risk_manager.record_fill("c", 50.0)
        risk_manager.record_fill("d", 50.0)
        # total = 200, adding 40 → 240 < 250
        risk_manager.approve_order(500.0, 40.0, "e")
        risk_manager.record_fill("e", 40.0)
        # total = 240, adding 20 → 260 > 250
        with pytest.raises(RiskViolation, match="exposure"):
            risk_manager.approve_order(500.0, 20.0, "f")


class TestDailyLoss:
    def test_no_loss(self, risk_manager: RiskManager):
        risk_manager.approve_order(500.0, 10.0, "contract-1")

    def test_within_limit(self, risk_manager: RiskManager):
        risk_manager.record_pnl(-20.0)  # -4% of $500
        risk_manager.approve_order(500.0, 10.0, "contract-1")

    def test_exceeds_limit(self, risk_manager: RiskManager):
        risk_manager.record_pnl(-26.0)  # > 5% of $500
        with pytest.raises(RiskViolation, match="Daily loss"):
            risk_manager.approve_order(500.0, 10.0, "contract-1")


class TestDrawdownKillSwitch:
    def test_no_drawdown(self, risk_manager: RiskManager):
        risk_manager.approve_order(500.0, 10.0, "contract-1")

    def test_kill_switch_triggers(self, risk_manager: RiskManager):
        # Peak is $500, current is $420 → 16% drawdown > 15%
        risk_manager._update_peak(500.0)
        with pytest.raises(KillSwitchTriggered):
            risk_manager.approve_order(420.0, 10.0, "contract-1")

    def test_kill_switch_stays_active(self, risk_manager: RiskManager):
        risk_manager._kill_switch = True
        with pytest.raises(KillSwitchTriggered):
            risk_manager.approve_order(500.0, 10.0, "contract-1")

    def test_kill_switch_reset(self, risk_manager: RiskManager):
        risk_manager._kill_switch = True
        risk_manager.reset_kill_switch()
        assert not risk_manager.is_kill_switch_active
        risk_manager.approve_order(500.0, 10.0, "contract-1")


class TestMinBankroll:
    def test_above_minimum(self, tmp_path: Path):
        # Use a fresh risk manager with lower initial bankroll to avoid drawdown
        rm = RiskManager(bankroll=100.0, db_path=tmp_path / "min.db")
        rm.approve_order(100.0, 5.0, "contract-1")

    def test_below_minimum(self, tmp_path: Path):
        rm = RiskManager(bankroll=40.0, db_path=tmp_path / "min2.db")
        with pytest.raises(RiskViolation, match="Bankroll"):
            rm.approve_order(40.0, 5.0, "contract-1")


class TestPositionTracking:
    def test_record_fill(self, risk_manager: RiskManager):
        risk_manager.record_fill("contract-1", 50.0)
        assert risk_manager.positions["contract-1"] == 50.0

    def test_close_position(self, risk_manager: RiskManager):
        risk_manager.record_fill("contract-1", 50.0)
        risk_manager.close_position("contract-1")
        assert "contract-1" not in risk_manager.positions

    def test_total_exposure(self, risk_manager: RiskManager):
        risk_manager.record_fill("a", 50.0)
        risk_manager.record_fill("b", 75.0)
        assert risk_manager.total_exposure == 125.0

    def test_daily_pnl(self, risk_manager: RiskManager):
        risk_manager.record_pnl(10.0)
        risk_manager.record_pnl(-5.0)
        assert risk_manager.get_daily_pnl() == 5.0
