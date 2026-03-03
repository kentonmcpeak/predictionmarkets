"""Rich terminal dashboard for live monitoring.

Displays system status, active signals, positions, rolling performance
metrics, risk status, and edge decay warnings.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table

from execution.risk import RiskManager

logger = logging.getLogger("weather_arb.dashboard")
console = Console()


class Dashboard:
    """Terminal dashboard powered by ``rich``."""

    def __init__(self, db_path: Path, risk: RiskManager) -> None:
        self._db_path = db_path
        self._risk = risk
        self._last_signals: list[Any] = []
        self._last_noaa_poll: datetime | None = None
        self._noaa_success: bool = True
        self._cycle_count: int = 0

    def update(self, signals: list[Any], forecasts: dict[str, Any]) -> None:
        """Refresh dashboard data after a poll cycle."""
        self._last_signals = signals
        self._last_noaa_poll = datetime.now(timezone.utc)
        self._noaa_success = len(forecasts) > 0
        self._cycle_count += 1

    def print_status(self) -> None:
        """Print a full dashboard refresh to the terminal."""
        console.clear()
        console.print(self._build_header())
        console.print()
        console.print(self._build_signals_table())
        console.print()
        console.print(self._build_metrics_panel())
        console.print()
        console.print(self._build_risk_panel())

    # -- panels --------------------------------------------------------------

    def _build_header(self) -> Panel:
        lines = []
        lines.append(f"Cycle: {self._cycle_count}")
        poll_str = self._last_noaa_poll.strftime("%H:%M:%S UTC") if self._last_noaa_poll else "—"
        status = "[green]OK[/green]" if self._noaa_success else "[red]FAIL[/red]"
        lines.append(f"Last NOAA poll: {poll_str}  Status: {status}")
        lines.append(f"Exposure: ${self._risk.total_exposure:.2f}")
        kill = "[red]ACTIVE[/red]" if self._risk.is_kill_switch_active else "[green]OK[/green]"
        lines.append(f"Kill switch: {kill}")
        return Panel("\n".join(lines), title="System Status")

    def _build_signals_table(self) -> Table:
        table = Table(title="Recent Signals (last cycle)")
        table.add_column("#", style="dim", width=4)
        table.add_column("Market", max_width=50)
        table.add_column("Side", width=6)
        table.add_column("NOAA Prob", justify="right", width=10)
        table.add_column("Mkt Price", justify="right", width=10)
        table.add_column("Edge", justify="right", width=8)
        table.add_column("Size $", justify="right", width=8)

        for i, sig in enumerate(self._last_signals[:10], 1):
            edge_style = "green" if sig.edge > 0 else "red"
            table.add_row(
                str(i),
                sig.question[:50],
                sig.side,
                f"{sig.calibrated_prob:.1%}",
                f"{sig.market_price:.1%}",
                f"[{edge_style}]{sig.edge:+.1%}[/{edge_style}]",
                f"${sig.suggested_size_usd:.2f}",
            )

        if not self._last_signals:
            table.add_row("—", "No signals this cycle", "", "", "", "", "")

        return table

    def _build_metrics_panel(self) -> Panel:
        """Rolling 7-day performance metrics."""
        metrics = self._calculate_rolling_metrics(7)
        lines = []
        lines.append(f"Win rate (7d):      {metrics['win_rate']:.1%}  {'[green]OK' if metrics['win_rate'] >= 0.55 else '[yellow]LOW'}[/]")
        lines.append(f"Avg edge (7d):      {metrics['avg_edge']:.1%}")
        lines.append(f"Profit factor (7d): {metrics['profit_factor']:.2f}  {'[green]OK' if metrics['profit_factor'] >= 1.3 else '[yellow]LOW'}[/]")
        lines.append(f"Trades (7d):        {metrics['trade_count']}")
        lines.append(f"Total P&L (7d):     ${metrics['total_pnl']:.2f}")

        decay = self._detect_edge_decay(metrics)
        if decay:
            lines.append(f"\n[yellow bold]{decay}[/yellow bold]")

        return Panel("\n".join(lines), title="Performance Metrics (Rolling 7d)")

    def _build_risk_panel(self) -> Panel:
        daily_pnl = self._risk.get_daily_pnl()
        lines = []
        lines.append(f"Daily P&L:      ${daily_pnl:+.2f}")
        lines.append(f"Total exposure: ${self._risk.total_exposure:.2f}")
        lines.append(f"Open positions: {len(self._risk.positions)}")

        if self._risk.positions:
            for cid, size in list(self._risk.positions.items())[:5]:
                lines.append(f"  {cid[:30]:30s} ${size:.2f}")

        return Panel("\n".join(lines), title="Risk Status")

    # -- metrics calculation --------------------------------------------------

    def _calculate_rolling_metrics(self, window_days: int = 7) -> dict[str, Any]:
        """Calculate rolling window performance metrics from the trade log."""
        default = {
            "win_rate": 0.0,
            "avg_edge": 0.0,
            "profit_factor": 0.0,
            "trade_count": 0,
            "total_pnl": 0.0,
        }

        if not self._db_path.exists():
            return default

        try:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
            with sqlite3.connect(self._db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT edge, pnl, fill_status FROM trades WHERE timestamp >= ?",
                    (cutoff,),
                ).fetchall()
        except Exception:
            return default

        if not rows:
            return default

        wins = 0
        losses = 0
        gross_profit = 0.0
        gross_loss = 0.0
        total_edge = 0.0
        total_pnl = 0.0
        count = 0

        for row in rows:
            pnl = row["pnl"]
            edge = row["edge"]
            if pnl is not None:
                total_pnl += pnl
                if pnl > 0:
                    wins += 1
                    gross_profit += pnl
                else:
                    losses += 1
                    gross_loss += abs(pnl)
            if edge is not None:
                total_edge += abs(edge)
            count += 1

        return {
            "win_rate": wins / (wins + losses) if (wins + losses) > 0 else 0.0,
            "avg_edge": total_edge / count if count > 0 else 0.0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else 0.0,
            "trade_count": count,
            "total_pnl": total_pnl,
        }

    def _detect_edge_decay(self, metrics: dict[str, Any]) -> str | None:
        """Detect declining edge and suggest threshold widening."""
        if metrics["trade_count"] < 10:
            return None
        if metrics["avg_edge"] < 0.05:
            return "Edge decay detected: average edge < 5%. Consider widening EDGE_THRESHOLD."
        if metrics["win_rate"] < 0.52:
            return "Win rate < 52% for 7 days. Investigate signal quality."
        if metrics["profit_factor"] < 1.1:
            return "Profit factor < 1.1 — edge may be gone. Consider pausing."
        return None
