"""Risk management — position sizing, exposure checks, kill switches.

All risk limits are hardcoded constants.  The system refuses to place
orders that violate any constraint regardless of signal strength.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from config import (
    MAX_DAILY_LOSS,
    MAX_DRAWDOWN_TOTAL,
    MAX_POSITION_SINGLE_MARKET,
    MAX_TOTAL_EXPOSURE,
    MIN_BANKROLL,
)

logger = logging.getLogger("weather_arb.risk")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class RiskViolation(Exception):
    """A proposed order violates a risk limit."""


class KillSwitchTriggered(Exception):
    """The kill switch has been activated — all trading must halt."""


# ---------------------------------------------------------------------------
# Risk manager
# ---------------------------------------------------------------------------
class RiskManager:
    """Enforces non-negotiable risk controls.

    Every order must pass through :meth:`approve_order` before submission.
    """

    def __init__(self, bankroll: float, db_path: Path) -> None:
        self._initial_bankroll = bankroll
        self._db_path = db_path
        self._peak_bankroll = bankroll
        self._kill_switch = False
        # In-memory exposure tracking
        self._positions: dict[str, float] = {}  # contract_id → dollars deployed
        self._daily_pnl: dict[str, float] = {}  # "YYYY-MM-DD" → realized P&L

    # -- main gate -----------------------------------------------------------

    def approve_order(
        self,
        bankroll: float,
        order_size_usd: float,
        contract_id: str,
    ) -> None:
        """Run all risk checks.  Raises on violation.

        Call this before every order placement.
        """
        if self._kill_switch:
            raise KillSwitchTriggered("Kill switch is active — trading halted")

        self._check_min_bankroll(bankroll)
        self._check_drawdown(bankroll)
        self._check_daily_loss(bankroll)
        self._check_position_limit(bankroll, order_size_usd, contract_id)
        self._check_total_exposure(bankroll, order_size_usd)

    # -- individual checks ---------------------------------------------------

    def _check_min_bankroll(self, bankroll: float) -> None:
        if bankroll < MIN_BANKROLL:
            raise RiskViolation(
                f"Bankroll ${bankroll:.2f} below minimum ${MIN_BANKROLL:.2f}"
            )

    def _check_drawdown(self, bankroll: float) -> None:
        self._update_peak(bankroll)
        if self._peak_bankroll <= 0:
            return
        drawdown = (self._peak_bankroll - bankroll) / self._peak_bankroll
        if drawdown >= MAX_DRAWDOWN_TOTAL:
            self._kill_switch = True
            raise KillSwitchTriggered(
                f"Total drawdown {drawdown:.1%} exceeds limit {MAX_DRAWDOWN_TOTAL:.1%} — KILL SWITCH"
            )

    def _check_daily_loss(self, bankroll: float) -> None:
        today = date.today().isoformat()
        daily_pnl = self._daily_pnl.get(today, 0.0)
        if daily_pnl < 0 and abs(daily_pnl) >= bankroll * MAX_DAILY_LOSS:
            raise RiskViolation(
                f"Daily loss ${abs(daily_pnl):.2f} exceeds limit "
                f"${bankroll * MAX_DAILY_LOSS:.2f} ({MAX_DAILY_LOSS:.0%} of bankroll)"
            )

    def _check_position_limit(
        self, bankroll: float, order_size: float, contract_id: str
    ) -> None:
        current = self._positions.get(contract_id, 0.0)
        new_total = current + order_size
        limit = bankroll * MAX_POSITION_SINGLE_MARKET
        if new_total > limit:
            raise RiskViolation(
                f"Position in {contract_id} would be ${new_total:.2f}, "
                f"exceeds limit ${limit:.2f} ({MAX_POSITION_SINGLE_MARKET:.0%} of bankroll)"
            )

    def _check_total_exposure(self, bankroll: float, order_size: float) -> None:
        current_exposure = sum(self._positions.values())
        new_exposure = current_exposure + order_size
        limit = bankroll * MAX_TOTAL_EXPOSURE
        if new_exposure > limit:
            raise RiskViolation(
                f"Total exposure would be ${new_exposure:.2f}, "
                f"exceeds limit ${limit:.2f} ({MAX_TOTAL_EXPOSURE:.0%} of bankroll)"
            )

    # -- state updates -------------------------------------------------------

    def record_fill(self, contract_id: str, size_usd: float) -> None:
        """Record a filled order, updating position tracking."""
        self._positions[contract_id] = self._positions.get(contract_id, 0.0) + size_usd
        logger.info("Position updated: %s → $%.2f", contract_id, self._positions[contract_id])

    def record_pnl(self, amount: float) -> None:
        """Record realized P&L."""
        today = date.today().isoformat()
        self._daily_pnl[today] = self._daily_pnl.get(today, 0.0) + amount
        logger.info("P&L recorded: $%.2f (daily total: $%.2f)", amount, self._daily_pnl[today])

    def close_position(self, contract_id: str) -> None:
        """Remove a position after resolution."""
        removed = self._positions.pop(contract_id, 0.0)
        if removed:
            logger.info("Position closed: %s ($%.2f)", contract_id, removed)

    def _update_peak(self, bankroll: float) -> None:
        if bankroll > self._peak_bankroll:
            self._peak_bankroll = bankroll

    # -- queries -------------------------------------------------------------

    @property
    def is_kill_switch_active(self) -> bool:
        return self._kill_switch

    @property
    def total_exposure(self) -> float:
        return sum(self._positions.values())

    @property
    def positions(self) -> dict[str, float]:
        return dict(self._positions)

    def get_daily_pnl(self, day: str | None = None) -> float:
        key = day or date.today().isoformat()
        return self._daily_pnl.get(key, 0.0)

    def reset_kill_switch(self) -> None:
        """Manual reset — requires human decision."""
        logger.warning("Kill switch manually reset")
        self._kill_switch = False
