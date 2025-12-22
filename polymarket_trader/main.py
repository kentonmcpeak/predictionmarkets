"""
Polymarket Trader - Command Line Interface.

Main entry point for running trading strategies.

Usage:
    # Run arbitrage in dry-run mode
    python -m polymarket_trader arbitrage --dry-run
    
    # Run with specific config
    python -m polymarket_trader arbitrage --config .env.prod
    
    # Scan for opportunities only
    python -m polymarket_trader scan --strategy arbitrage
    
    # Get portfolio status
    python -m polymarket_trader status
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from polymarket_trader import __version__
from polymarket_trader.config.settings import Settings, load_settings
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.data_client import DataClient
from polymarket_trader.utils.logging_utils import setup_logging

console = Console()
logger = logging.getLogger(__name__)


def print_banner() -> None:
    """Print welcome banner."""
    banner = """
╔═══════════════════════════════════════════════════════════╗
║             POLYMARKET TRADER v{}                  ║
║         Automated Trading for Prediction Markets          ║
╚═══════════════════════════════════════════════════════════╝
    """.format(__version__.center(10))
    console.print(banner, style="bold blue")


def create_settings(env_file: Optional[str]) -> Settings:
    """Create settings from environment file."""
    if env_file:
        return load_settings(Path(env_file))
    return Settings()


@click.group()
@click.version_option(__version__)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """
    Polymarket Trader - Automated trading strategies for prediction markets.
    
    Strategies available:
    - arbitrage: Dutch-book arbitrage (buy YES + NO < $1)
    - stat-arb: Statistical arbitrage on correlated markets
    - ai-model: ML-based probability estimation
    - market-maker: Spread farming / liquidity provision
    - copy-trader: Mirror successful traders
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(level=log_level)


# =============================================================================
# Strategy Commands
# =============================================================================

@cli.command()
@click.option("--dry-run", is_flag=True, help="Run without executing trades")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--poll-interval", type=float, default=2.0, help="Seconds between scans")
@click.option("--min-profit", type=float, default=0.01, help="Minimum profit threshold")
@click.pass_context
def arbitrage(
    ctx: click.Context,
    dry_run: bool,
    config: Optional[str],
    poll_interval: float,
    min_profit: float,
) -> None:
    """Run the arbitrage strategy (Dutch-book)."""
    print_banner()
    
    console.print(Panel(
        "[bold green]Starting Arbitrage Strategy[/bold green]\n\n"
        f"Mode: {'[yellow]DRY RUN[/yellow]' if dry_run else '[red]LIVE[/red]'}\n"
        f"Poll Interval: {poll_interval}s\n"
        f"Min Profit: {min_profit * 100:.1f}%",
        title="Configuration"
    ))
    
    try:
        settings = create_settings(config)
        settings.arbitrage.poll_interval = poll_interval
        settings.arbitrage.min_profit = min_profit
        
        from polymarket_trader.strategies.arbitrage import ArbitrageStrategy
        
        strategy = ArbitrageStrategy(settings=settings, dry_run=dry_run)
        
        console.print("\n[bold]Press Ctrl+C to stop[/bold]\n")
        strategy.start(poll_interval=poll_interval)
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise


@cli.command("stat-arb")
@click.option("--dry-run", is_flag=True, help="Run without executing trades")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--pair", multiple=True, type=str, help="Market pair slugs (e.g., --pair slug1:slug2)")
@click.pass_context
def stat_arb(
    ctx: click.Context,
    dry_run: bool,
    config: Optional[str],
    pair: tuple,
) -> None:
    """Run the statistical arbitrage strategy (pairs trading)."""
    print_banner()
    
    console.print(Panel(
        "[bold green]Starting Statistical Arbitrage Strategy[/bold green]\n\n"
        f"Mode: {'[yellow]DRY RUN[/yellow]' if dry_run else '[red]LIVE[/red]'}\n"
        f"Pairs: {len(pair)}",
        title="Configuration"
    ))
    
    try:
        settings = create_settings(config)
        
        from polymarket_trader.strategies.stat_arb import StatArbStrategy
        
        strategy = StatArbStrategy(settings=settings, dry_run=dry_run)
        
        # Add pairs
        for p in pair:
            if ":" in p:
                slug_a, slug_b = p.split(":", 1)
                if strategy.add_pair_by_slugs(slug_a, slug_b):
                    console.print(f"  Added pair: {slug_a} vs {slug_b}")
        
        if not pair:
            console.print("[yellow]No pairs specified. Use --pair slug1:slug2[/yellow]")
            return
        
        console.print("\n[bold]Press Ctrl+C to stop[/bold]\n")
        strategy.start()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise


@cli.command("ai-model")
@click.option("--dry-run", is_flag=True, help="Run without executing trades")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--model-path", type=str, help="Path to trained model file")
@click.pass_context
def ai_model(
    ctx: click.Context,
    dry_run: bool,
    config: Optional[str],
    model_path: Optional[str],
) -> None:
    """Run the AI model strategy."""
    print_banner()
    
    console.print(Panel(
        "[bold green]Starting AI Model Strategy[/bold green]\n\n"
        f"Mode: {'[yellow]DRY RUN[/yellow]' if dry_run else '[red]LIVE[/red]'}\n"
        f"Model: {model_path or 'None (training required)'}",
        title="Configuration"
    ))
    
    try:
        settings = create_settings(config)
        
        from polymarket_trader.strategies.ai_model import AIModelStrategy
        
        strategy = AIModelStrategy(settings=settings, dry_run=dry_run)
        
        if model_path:
            if strategy.load_models(Path(model_path)):
                console.print(f"[green]Loaded model from {model_path}[/green]")
            else:
                console.print(f"[red]Failed to load model from {model_path}[/red]")
                return
        else:
            console.print("[yellow]No model loaded. Train first or provide --model-path[/yellow]")
            return
        
        console.print("\n[bold]Press Ctrl+C to stop[/bold]\n")
        strategy.start()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise


@cli.command("market-maker")
@click.option("--dry-run", is_flag=True, help="Run without executing trades")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--market", multiple=True, type=str, help="Market slugs to make")
@click.pass_context
def market_maker(
    ctx: click.Context,
    dry_run: bool,
    config: Optional[str],
    market: tuple,
) -> None:
    """Run the market maker (spread farming) strategy."""
    print_banner()
    
    console.print(Panel(
        "[bold green]Starting Market Maker Strategy[/bold green]\n\n"
        f"Mode: {'[yellow]DRY RUN[/yellow]' if dry_run else '[red]LIVE[/red]'}\n"
        f"Markets: {len(market)}",
        title="Configuration"
    ))
    
    try:
        settings = create_settings(config)
        
        from polymarket_trader.strategies.market_maker import MarketMakerStrategy
        
        strategy = MarketMakerStrategy(settings=settings, dry_run=dry_run)
        
        for slug in market:
            if strategy.add_market_by_slug(slug):
                console.print(f"  Added market: {slug}")
        
        if not market:
            console.print("[yellow]No markets specified. Use --market SLUG[/yellow]")
            return
        
        console.print("\n[bold]Press Ctrl+C to stop[/bold]\n")
        strategy.start()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise


@cli.command("copy-trader")
@click.option("--dry-run", is_flag=True, help="Run without executing trades")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--target", multiple=True, type=str, help="Wallet addresses to copy")
@click.pass_context
def copy_trader(
    ctx: click.Context,
    dry_run: bool,
    config: Optional[str],
    target: tuple,
) -> None:
    """Run the copy trading strategy."""
    print_banner()
    
    console.print(Panel(
        "[bold green]Starting Copy Trading Strategy[/bold green]\n\n"
        f"Mode: {'[yellow]DRY RUN[/yellow]' if dry_run else '[red]LIVE[/red]'}\n"
        f"Targets: {len(target)}",
        title="Configuration"
    ))
    
    try:
        settings = create_settings(config)
        
        from polymarket_trader.strategies.copy_trader import CopyTradingStrategy
        
        strategy = CopyTradingStrategy(settings=settings, dry_run=dry_run)
        
        for address in target:
            if strategy.add_target(address):
                console.print(f"  Added target: {address[:10]}...{address[-6:]}")
        
        if not target:
            console.print("[yellow]No targets specified. Use --target ADDRESS[/yellow]")
            return
        
        console.print("\n[bold]Press Ctrl+C to stop[/bold]\n")
        strategy.start()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise


# =============================================================================
# Utility Commands
# =============================================================================

@cli.command()
@click.option("--strategy", type=click.Choice(["arbitrage", "stat-arb", "ai-model"]), 
              default="arbitrage", help="Strategy to scan with")
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--limit", type=int, default=10, help="Maximum opportunities to show")
def scan(strategy: str, config: Optional[str], limit: int) -> None:
    """Scan for opportunities without trading."""
    print_banner()
    
    console.print(f"[bold]Scanning for {strategy} opportunities...[/bold]\n")
    
    try:
        settings = create_settings(config)
        
        if strategy == "arbitrage":
            from polymarket_trader.strategies.arbitrage import ArbitrageStrategy
            strat = ArbitrageStrategy(settings=settings, dry_run=True)
            opportunities = strat.find_best_opportunities(limit=limit)
            
            if opportunities:
                table = Table(title="Arbitrage Opportunities")
                table.add_column("Market", style="cyan")
                table.add_column("Total Cost", justify="right")
                table.add_column("Profit %", justify="right", style="green")
                table.add_column("Max Size", justify="right")
                
                for opp in opportunities:
                    table.add_row(
                        opp.market.question[:50] + "...",
                        f"${opp.total_cost:.4f}",
                        f"{opp.profit_percentage:.2f}%",
                        f"${opp.max_size:.2f}",
                    )
                
                console.print(table)
            else:
                console.print("[yellow]No opportunities found[/yellow]")
        
        else:
            console.print(f"[yellow]Scan not implemented for {strategy}[/yellow]")
    
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
@click.option("--config", type=str, help="Path to .env config file")
def status(config: Optional[str]) -> None:
    """Show portfolio status and positions."""
    print_banner()
    
    try:
        settings = create_settings(config)
        
        # Check API connection
        gamma = GammaClient(settings.gamma_host)
        markets = gamma.get_markets(limit=1)
        
        console.print("[green]✓ Gamma API connected[/green]")
        
        # Try CLOB connection
        clob = ClobClientWrapper(settings)
        if clob.check_connection():
            console.print("[green]✓ CLOB API connected[/green]")
        else:
            console.print("[yellow]✗ CLOB API not responding[/yellow]")
        
        # Get portfolio info (requires auth)
        try:
            clob.authenticate()
            data = DataClient(settings, clob_client=clob, gamma_client=gamma)
            
            summary = data.get_portfolio_summary()
            
            console.print("\n[bold]Portfolio Summary[/bold]")
            console.print(f"  Positions: {summary['positions_count']}")
            console.print(f"  Total Value: ${summary['total_value']:.2f}")
            console.print(f"  Total Cost: ${summary['total_cost']:.2f}")
            console.print(f"  Unrealized PnL: ${summary['pnl']['unrealized_pnl']:.2f}")
            
            if summary['positions']:
                table = Table(title="Open Positions")
                table.add_column("Token", style="cyan")
                table.add_column("Size", justify="right")
                table.add_column("Avg Price", justify="right")
                table.add_column("Current", justify="right")
                table.add_column("PnL", justify="right")
                
                for pos in summary['positions']:
                    pnl_style = "green" if pos['pnl'] >= 0 else "red"
                    table.add_row(
                        pos['token_id'][:10] + "...",
                        f"{pos['size']:.2f}",
                        f"${pos['avg_price']:.4f}",
                        f"${pos['current_price']:.4f}",
                        f"[{pnl_style}]${pos['pnl']:.2f}[/{pnl_style}]",
                    )
                
                console.print(table)
            
        except Exception as e:
            console.print(f"[yellow]Could not get portfolio: {e}[/yellow]")
            console.print("[dim]Configure PRIVATE_KEY in .env for portfolio access[/dim]")
    
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
@click.option("--config", type=str, help="Path to .env config file")
@click.option("--query", type=str, help="Search query")
@click.option("--limit", type=int, default=20, help="Maximum markets to show")
def markets(config: Optional[str], query: Optional[str], limit: int) -> None:
    """List active markets."""
    try:
        settings = create_settings(config)
        gamma = GammaClient(settings.gamma_host)
        
        if query:
            market_list = gamma.search_markets(query, limit=limit)
            console.print(f"[bold]Search results for '{query}':[/bold]\n")
        else:
            market_list = gamma.get_markets(limit=limit, order="volume")
            console.print("[bold]Top markets by volume:[/bold]\n")
        
        table = Table()
        table.add_column("Question", style="cyan")
        table.add_column("YES", justify="right", style="green")
        table.add_column("Volume", justify="right")
        table.add_column("Liquidity", justify="right")
        
        for m in market_list:
            table.add_row(
                m.question[:60] + ("..." if len(m.question) > 60 else ""),
                f"{(m.yes_price or 0) * 100:.1f}%",
                f"${m.volume:,.0f}",
                f"${m.liquidity:,.0f}",
            )
        
        console.print(table)
    
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    cli()
