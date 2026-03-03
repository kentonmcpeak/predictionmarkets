"""Main entry point — poll → signal → execute loop.

Runs continuously, polling NOAA for forecast updates and Polymarket for
weather contracts.  When the NOAA-implied probability diverges from the
market price by more than the configured edge threshold, a limit order
is placed (or logged in dry-run mode).
"""

from __future__ import annotations

import asyncio
import logging
import signal as signal_mod
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from config import (
    CALIBRATION_PATH,
    DATA_DIR,
    DB_PATH,
    Settings,
    UNIQUE_GRID_POINTS,
    setup_logging,
)
from execution.orders import OrderManager, init_db
from execution.risk import KillSwitchTriggered, RiskManager
from ingestion.noaa import NOAAClient
from ingestion.polymarket import PolymarketClient
from monitor.dashboard import Dashboard
from signals.calibration import CalibrationTable
from signals.generator import SignalGenerator

console = Console()
logger = logging.getLogger("weather_arb")


# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------
class WeatherArbBot:
    """Orchestrates the weather latency arbitrage pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._running = False

        # Ensure data directory exists
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Components
        self._noaa = NOAAClient(self._settings.noaa_user_agent)
        self._poly = PolymarketClient(self._settings.clob_host)
        self._calibration = CalibrationTable(CALIBRATION_PATH)
        self._calibration.load()

        self._risk = RiskManager(self._settings.bankroll, DB_PATH)
        self._orders = OrderManager(
            self._settings,
            self._risk,
            db_path=DB_PATH,
            dry_run=self._settings.dry_run,
        )
        self._signal_gen = SignalGenerator(
            calibration=self._calibration,
            edge_threshold=self._settings.edge_threshold,
        )
        self._dashboard = Dashboard(DB_PATH, self._risk)

    # -- lifecycle -----------------------------------------------------------

    async def run(self) -> None:
        """Main async loop."""
        self._running = True
        logger.info(
            "Weather Arb Bot starting | bankroll=$%.2f | dry_run=%s | poll=%ds",
            self._settings.bankroll,
            self._settings.dry_run,
            self._settings.poll_interval_seconds,
        )

        if not self._settings.dry_run:
            self._orders.authenticate()

        cycle = 0
        while self._running:
            cycle += 1
            try:
                await self._poll_cycle(cycle)
            except KillSwitchTriggered as exc:
                logger.critical("KILL SWITCH: %s", exc)
                self._orders.cancel_all()
                break
            except Exception:
                logger.exception("Error in poll cycle %d", cycle)

            # Sleep until next poll
            await asyncio.sleep(self._settings.poll_interval_seconds)

        # Cleanup
        await self._noaa.close()
        self._poly.close()
        logger.info("Bot stopped")

    async def _poll_cycle(self, cycle: int) -> None:
        """Single poll → signal → execute cycle."""
        logger.info("=== Poll cycle %d ===", cycle)

        # 1. Fetch NOAA forecasts for all configured cities
        forecasts = await self._noaa.poll_all_cities(UNIQUE_GRID_POINTS)
        logger.info("Fetched forecasts for %d grid points", len(forecasts))

        # 2. Discover weather markets on Polymarket
        try:
            markets = self._poly.get_weather_markets(max_pages=10)
        except Exception:
            logger.exception("Failed to fetch Polymarket markets")
            markets = []

        if not markets:
            logger.info("No weather markets found this cycle")
            self._dashboard.update([], forecasts)
            return

        # 3. Fetch order books for YES tokens
        order_books = {}
        for mkt in markets:
            for t in mkt.tokens:
                if t.outcome.lower() == "yes":
                    try:
                        book = self._poly.get_order_book(t.token_id)
                        order_books[t.token_id] = book
                    except Exception:
                        logger.warning("Failed to fetch book for %s", t.token_id)

        # 4. Generate signals
        bankroll = self._get_bankroll()
        signals = self._signal_gen.scan(markets, order_books, forecasts, bankroll)

        # 5. Execute top signals
        for sig in signals:
            if self._risk.is_kill_switch_active:
                break
            self._orders.execute_signal(sig, bankroll)

        # 6. Monitor pending orders
        self._orders.check_pending_orders()

        # 7. Update dashboard
        self._dashboard.update(signals, forecasts)

        logger.info(
            "Cycle %d complete | markets=%d | signals=%d | pending=%d",
            cycle,
            len(markets),
            len(signals),
            self._orders.pending_count,
        )

    def _get_bankroll(self) -> float:
        """Current bankroll = initial + total realised P&L."""
        from execution.orders import get_total_pnl

        return self._settings.bankroll + get_total_pnl(DB_PATH)

    def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("Shutdown requested")
        self._running = False
        cancelled = self._orders.cancel_all()
        if cancelled:
            logger.info("Cancelled %d pending orders", cancelled)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    console.print("[bold blue]Polymarket Weather Latency Arbitrage[/bold blue]")
    console.print()

    # Parse CLI args
    dry_run = "--dry-run" in sys.argv or "-d" in sys.argv
    backtest_mode = "--backtest" in sys.argv

    # Load settings
    try:
        settings = Settings()
    except Exception as exc:
        console.print(f"[red]Configuration error: {exc}[/red]")
        console.print("[dim]Copy .env.example to .env and fill in required values[/dim]")
        sys.exit(1)

    if dry_run:
        settings.dry_run = True

    setup_logging(settings)

    if backtest_mode:
        console.print("[yellow]Backtest mode — running historical simulation…[/yellow]")
        from backtest.simulate import run_backtest

        run_backtest(settings)
        return

    # Print status
    console.print(f"  Bankroll:  [green]${settings.bankroll:.2f}[/green]")
    console.print(f"  Edge:      [cyan]{settings.edge_threshold:.0%}[/cyan]")
    console.print(f"  Dry run:   {'[yellow]YES[/yellow]' if settings.dry_run else '[red]NO — LIVE TRADING[/red]'}")
    console.print(f"  Poll:      every {settings.poll_interval_seconds}s")
    console.print()

    bot = WeatherArbBot(settings)

    # Register signal handlers
    def _on_signal(sig: int, frame: Any) -> None:
        bot.shutdown()

    signal_mod.signal(signal_mod.SIGINT, _on_signal)
    signal_mod.signal(signal_mod.SIGTERM, _on_signal)

    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
