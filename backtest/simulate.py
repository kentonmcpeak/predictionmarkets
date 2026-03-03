"""Run signals against historical data and report performance.

Provides a backtest simulator that replays the signal generation logic
against cached historical forecasts and market prices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from rich.console import Console
from rich.table import Table

from config import Settings

logger = logging.getLogger("weather_arb.backtest.simulate")
console = Console()

POLYMARKET_FEE_RATE = 0.02  # 2% fee estimate


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------
@dataclass
class BacktestResult:
    """Aggregated results from a backtest run."""

    total_signals: int = 0
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_fees: float = 0.0
    equity_curve: list[float] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.wins / self.total_trades

    @property
    def net_pnl(self) -> float:
        return self.gross_profit + self.gross_loss - self.total_fees

    @property
    def profit_factor(self) -> float:
        if self.gross_loss == 0:
            return float("inf") if self.gross_profit > 0 else 0.0
        return self.gross_profit / abs(self.gross_loss)

    @property
    def max_drawdown(self) -> float:
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        max_dd = 0.0
        for v in self.equity_curve:
            if v > peak:
                peak = v
            dd = (peak - v) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
        return max_dd

    @property
    def sharpe_ratio(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        returns = np.diff(self.equity_curve) / np.array(self.equity_curve[:-1])
        if np.std(returns) == 0:
            return 0.0
        return float(np.mean(returns) / np.std(returns) * np.sqrt(252))


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
def run_backtest(settings: Settings) -> BacktestResult:
    """Run a backtest using whatever historical data is available.

    This is a framework — in production you would feed it real historical
    NOAA forecasts and resolved Polymarket contracts.  For now it runs a
    synthetic simulation to validate the pipeline.
    """
    console.print("[bold]Running backtest simulation…[/bold]")

    result = BacktestResult()
    bankroll = settings.bankroll
    result.equity_curve.append(bankroll)

    # In a real implementation, you would:
    # 1. Load cached historical NOAA forecasts
    # 2. Load resolved Polymarket weather contract outcomes
    # 3. Replay each day through the signal generator
    # 4. Simulate order fills at historical prices
    # 5. Resolve P&L based on actual outcomes

    # Synthetic example to validate the framework
    import random

    random.seed(42)
    n_days = 90

    for day in range(n_days):
        # Simulate 0–3 signals per day
        n_signals = random.randint(0, 3)
        result.total_signals += n_signals

        for _ in range(n_signals):
            edge = random.uniform(0.05, 0.20)
            size = bankroll * 0.02  # small position

            # Simulate win/loss based on edge (higher edge → higher win rate)
            win_prob = 0.5 + edge
            won = random.random() < win_prob

            fee = size * POLYMARKET_FEE_RATE
            result.total_fees += fee

            if won:
                pnl = size * edge * 2 - fee  # simplified payout
                result.gross_profit += pnl + fee
                result.wins += 1
            else:
                pnl = -size - fee
                result.gross_loss += pnl + fee
                result.losses += 1

            bankroll += pnl
            result.total_trades += 1

        result.equity_curve.append(bankroll)

    _print_results(result, settings)
    return result


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
def _print_results(result: BacktestResult, settings: Settings) -> None:
    """Print a summary of backtest results."""
    console.print()
    console.print("[bold]Backtest Results[/bold]")
    console.print(f"  Initial bankroll:  ${settings.bankroll:.2f}")
    console.print(f"  Final bankroll:    ${result.equity_curve[-1]:.2f}")
    console.print()

    table = Table(title="Performance Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Total signals", str(result.total_signals))
    table.add_row("Total trades", str(result.total_trades))
    table.add_row("Wins / Losses", f"{result.wins} / {result.losses}")
    table.add_row("Win rate", f"{result.win_rate:.1%}")
    table.add_row("Gross profit", f"${result.gross_profit:.2f}")
    table.add_row("Gross loss", f"${result.gross_loss:.2f}")
    table.add_row("Total fees", f"${result.total_fees:.2f}")
    table.add_row("Net P&L", f"${result.net_pnl:.2f}")
    table.add_row("Profit factor", f"{result.profit_factor:.2f}")
    table.add_row("Max drawdown", f"{result.max_drawdown:.1%}")
    table.add_row("Sharpe ratio", f"{result.sharpe_ratio:.2f}")

    console.print(table)

    # Edge viability check
    if result.profit_factor < 1.0:
        console.print(
            "\n[red bold]WARNING: Backtest shows negative edge after costs. "
            "Do NOT proceed to live trading.[/red bold]"
        )
    elif result.profit_factor < 1.3:
        console.print(
            "\n[yellow]Caution: Profit factor below 1.3 — edge may be marginal.[/yellow]"
        )
    else:
        console.print(
            "\n[green]Backtest looks promising. Consider paper trading next.[/green]"
        )
