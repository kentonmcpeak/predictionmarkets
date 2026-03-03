"""Order placement, cancellation, and monitoring.

Places limit orders on Polymarket's CLOB via ``py-clob-client``.  Every
order is logged to SQLite.  Unfilled orders are cancelled and
re-evaluated after 5 minutes.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from config import DB_PATH, Settings
from execution.risk import KillSwitchTriggered, RiskManager, RiskViolation
from signals.generator import Signal

logger = logging.getLogger("weather_arb.orders")

ORDER_TIMEOUT_SECONDS = 300  # 5 minutes


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
class OrderRecord(BaseModel):
    """A row in the trades table."""

    id: int | None = None
    timestamp: str
    contract_id: str
    contract_description: str
    side: str
    price: float
    size: float
    noaa_datapoint: str
    noaa_implied_prob: float
    market_price_at_signal: float
    edge: float
    order_id: str = ""
    fill_status: str = "pending"
    fill_price: float | None = None
    pnl: float | None = None


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    contract_id TEXT NOT NULL,
    contract_description TEXT,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    size REAL NOT NULL,
    noaa_datapoint TEXT,
    noaa_implied_prob REAL,
    market_price_at_signal REAL,
    edge REAL,
    order_id TEXT,
    fill_status TEXT DEFAULT 'pending',
    fill_price REAL,
    pnl REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def init_db(db_path: Path) -> None:
    """Create the trades table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_CREATE_TABLE_SQL)
    logger.info("Trade database initialised at %s", db_path)


def insert_trade(db_path: Path, record: OrderRecord) -> int:
    """Insert a trade record and return its row ID."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO trades
               (timestamp, contract_id, contract_description, side, price, size,
                noaa_datapoint, noaa_implied_prob, market_price_at_signal, edge,
                order_id, fill_status, fill_price, pnl)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.timestamp,
                record.contract_id,
                record.contract_description,
                record.side,
                record.price,
                record.size,
                record.noaa_datapoint,
                record.noaa_implied_prob,
                record.market_price_at_signal,
                record.edge,
                record.order_id,
                record.fill_status,
                record.fill_price,
                record.pnl,
            ),
        )
        return cur.lastrowid  # type: ignore[return-value]


def update_trade_status(
    db_path: Path,
    trade_id: int,
    fill_status: str,
    fill_price: float | None = None,
    pnl: float | None = None,
) -> None:
    """Update fill status and optionally P&L for an existing trade."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """UPDATE trades SET fill_status = ?, fill_price = ?, pnl = ? WHERE id = ?""",
            (fill_status, fill_price, pnl, trade_id),
        )


def get_recent_trades(db_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent trades as dicts."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_total_pnl(db_path: Path) -> float:
    """Sum of all realised P&L."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE pnl IS NOT NULL").fetchone()
        return float(row[0])


# ---------------------------------------------------------------------------
# Order manager
# ---------------------------------------------------------------------------
class OrderManager:
    """Manages the full order lifecycle: place → monitor → cancel/fill → log."""

    def __init__(
        self,
        settings: Settings,
        risk: RiskManager,
        db_path: Path = DB_PATH,
        dry_run: bool = True,
    ) -> None:
        self._settings = settings
        self._risk = risk
        self._db_path = db_path
        self._dry_run = dry_run
        self._clob_client: Any = None
        self._pending: dict[str, tuple[int, float]] = {}  # order_id → (trade_db_id, placed_ts)

        init_db(self._db_path)

    def authenticate(self) -> None:
        """Set up the authenticated CLOB client for live trading."""
        if self._dry_run:
            logger.info("Dry-run mode — skipping CLOB authentication")
            return

        try:
            from py_clob_client.client import ClobClient

            self._clob_client = ClobClient(
                host=self._settings.clob_host,
                key=self._settings.polymarket_api_key,
                chain_id=self._settings.chain_id,
                private_key=self._settings.private_key,
            )
            logger.info("Authenticated with Polymarket CLOB")
        except Exception:
            logger.exception("Failed to authenticate with CLOB")
            raise

    # -- order placement -----------------------------------------------------

    def execute_signal(self, signal: Signal, bankroll: float) -> str | None:
        """Execute a trading signal.

        Returns the order ID on success, ``None`` if blocked by risk or dry-run.
        """
        size_usd = signal.suggested_size_usd

        # Risk gate
        try:
            self._risk.approve_order(bankroll, size_usd, signal.condition_id)
        except (RiskViolation, KillSwitchTriggered) as exc:
            logger.warning("Order blocked by risk: %s", exc)
            return None

        # Build record
        record = OrderRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            contract_id=signal.condition_id,
            contract_description=signal.question,
            side=signal.side,
            price=signal.market_price,
            size=size_usd,
            noaa_datapoint=f"{signal.location}/{signal.metric}/{signal.threshold}",
            noaa_implied_prob=signal.calibrated_prob,
            market_price_at_signal=signal.market_price,
            edge=signal.edge,
        )

        if self._dry_run:
            record.fill_status = "dry_run"
            trade_id = insert_trade(self._db_path, record)
            logger.info(
                "[DRY RUN] Signal: %s %s @ $%.2f | edge=%.2f%% | size=$%.2f",
                signal.side,
                signal.question[:60],
                signal.market_price,
                signal.edge * 100,
                size_usd,
            )
            return f"dry_run_{trade_id}"

        # Live order
        order_id = self._place_limit_order(
            token_id=signal.token_id,
            side=signal.side,
            price=signal.market_price,
            size=size_usd,
        )
        record.order_id = order_id
        record.fill_status = "open"
        trade_id = insert_trade(self._db_path, record)
        self._pending[order_id] = (trade_id, time.time())

        logger.info(
            "Order placed: %s %s @ $%.4f | size=$%.2f | order_id=%s",
            signal.side,
            signal.question[:60],
            signal.market_price,
            size_usd,
            order_id,
        )
        return order_id

    def _place_limit_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
    ) -> str:
        """Place a GTC limit order via py-clob-client."""
        if self._clob_client is None:
            raise RuntimeError("CLOB client not authenticated")

        from py_clob_client.clob_types import OrderArgs

        order_args = OrderArgs(
            token_id=token_id,
            price=price,
            size=size / price,  # convert USD to token quantity
        )
        side_int = 0 if side == "BUY" else 1  # BUY=0, SELL=1 in py-clob-client
        signed = self._clob_client.create_and_post_order(order_args)
        return signed.get("orderID", signed.get("id", "unknown"))

    # -- order monitoring ----------------------------------------------------

    def check_pending_orders(self) -> None:
        """Check and update all pending orders.  Cancel stale ones."""
        now = time.time()
        to_cancel: list[str] = []

        for order_id, (trade_id, placed_at) in list(self._pending.items()):
            elapsed = now - placed_at
            if elapsed > ORDER_TIMEOUT_SECONDS:
                to_cancel.append(order_id)
                continue

            # Check fill status
            status = self._check_fill(order_id)
            if status == "filled":
                update_trade_status(self._db_path, trade_id, "filled")
                self._risk.record_fill(
                    self._pending[order_id][0].__class__.__name__, 0  # placeholder
                )
                del self._pending[order_id]
                logger.info("Order filled: %s", order_id)
            elif status == "cancelled":
                update_trade_status(self._db_path, trade_id, "cancelled")
                del self._pending[order_id]

        for order_id in to_cancel:
            self._cancel_order(order_id)
            trade_id = self._pending[order_id][0]
            update_trade_status(self._db_path, trade_id, "cancelled_timeout")
            del self._pending[order_id]
            logger.info("Order cancelled (timeout): %s", order_id)

    def _check_fill(self, order_id: str) -> str:
        """Check fill status of an order.  Returns 'open', 'filled', or 'cancelled'."""
        if self._clob_client is None:
            return "open"
        try:
            order = self._clob_client.get_order(order_id)
            status = order.get("status", "open").lower()
            if status in ("matched", "filled"):
                return "filled"
            if status in ("cancelled", "expired"):
                return "cancelled"
            return "open"
        except Exception:
            logger.exception("Failed to check order %s", order_id)
            return "open"

    def _cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        if self._clob_client is None:
            return True
        try:
            self._clob_client.cancel(order_id)
            return True
        except Exception:
            logger.exception("Failed to cancel order %s", order_id)
            return False

    def cancel_all(self) -> int:
        """Cancel all pending orders.  Returns count of cancellations."""
        count = 0
        for order_id in list(self._pending.keys()):
            if self._cancel_order(order_id):
                trade_id = self._pending[order_id][0]
                update_trade_status(self._db_path, trade_id, "cancelled_shutdown")
                del self._pending[order_id]
                count += 1
        return count

    @property
    def pending_count(self) -> int:
        return len(self._pending)
