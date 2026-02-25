# CLAUDE.md - Polymarket Trader

## Project Overview

Automated trading system for Polymarket prediction markets. Implements five trading strategies (arbitrage, statistical arbitrage, AI/ML, market making, copy trading) with a CLI interface, Polymarket API integration, risk management, and structured logging.

**Language:** Python 3.9+
**Build system:** Hatchling
**Package name:** `polymarket_trader`

## Quick Reference

```bash
# Install in dev mode
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run tests with coverage
pytest tests/ --cov=polymarket_trader --cov-report=term-missing

# Lint
ruff check polymarket_trader/

# Type check
mypy polymarket_trader/
```

## Project Structure

```
polymarket_trader/
├── __init__.py                  # Package root, exports Settings
├── main.py                      # CLI entry point (Click commands)
├── config/
│   └── settings.py              # Pydantic settings (nested: ArbitrageSettings, StatArbSettings, etc.)
├── api/
│   ├── gamma_client.py          # Read-only market data API (no auth required)
│   ├── clob_client.py           # Trading API wrapper around py-clob-client (auth required for trades)
│   └── data_client.py           # Position/trade history aggregation
├── models/
│   └── data_models.py           # All Pydantic models (Market, Order, OrderBook, Position, etc.)
├── strategies/
│   ├── base.py                  # Abstract BaseStrategy with lifecycle, risk checks, metrics
│   ├── arbitrage.py             # Dutch-book arbitrage (buy all outcomes < $1)
│   ├── stat_arb.py              # Statistical arbitrage (pairs trading, z-score based)
│   ├── ai_model.py              # ML probability estimation (RandomForest + GradientBoosting ensemble)
│   ├── market_maker.py          # Spread farming with inventory skew
│   └── copy_trader.py           # Mirror trades (placeholder - needs blockchain integration)
└── utils/
    ├── helpers.py               # Formatting, retry decorator, address parsing
    └── logging_utils.py         # setup_logging(), TradeLogger (CSV-based)
tests/
├── test_config.py               # Settings validation tests
├── test_models.py               # Pydantic model tests
└── test_arbitrage.py            # Arbitrage strategy tests (mocked API clients)
```

## Architecture & Key Patterns

### Configuration
- All config via `pydantic-settings` (`Settings` class in `config/settings.py`)
- Loads from environment variables and `.env` file
- Nested settings classes with env prefixes: `ARBITRAGE_`, `STAT_ARB_`, `AI_MODEL_`, `MM_`, `COPY_TRADE_`
- Private key stored as `SecretStr` - access via `settings.get_private_key()`
- See `.env.example` for all available configuration options

### API Clients
- **GammaClient** (`api/gamma_client.py`): Read-only market data. No auth. Has built-in rate limiting (100ms min between requests) and retry logic (3 retries with backoff). Custom exception: `GammaAPIError`.
- **ClobClientWrapper** (`api/clob_client.py`): Wraps `py-clob-client`. Read-only ops work without auth. Call `authenticate()` before placing/cancelling orders. Custom exception: `ClobAPIError`.
- **DataClient** (`api/data_client.py`): Aggregates CLOB + Gamma data for positions, trade history, PnL calculation. Uses FIFO matching for realized PnL.

### Strategy Pattern
All strategies inherit from `BaseStrategy` (`strategies/base.py`):
- Must implement `scan_opportunities() -> List[Any]` and `execute_trade(opportunity) -> Optional[OrderResponse]`
- `start()` runs a polling loop; `stop()` for graceful shutdown
- `run_once()` for single-iteration testing
- Built-in risk checks: position size limits, portfolio exposure, daily loss limit
- `StrategyMetrics` dataclass tracks scans, trades, PnL, errors
- `dry_run=True` logs trades without executing

### Data Models
All models in `models/data_models.py` use Pydantic v2 with `computed_field` for derived properties:
- `Market` - core market representation with binary/multi-outcome support
- `OrderBook` / `OrderBookLevel` - with computed `best_bid`, `best_ask`, `midpoint`, `spread`
- `Order` / `OrderResponse` / `Trade` - trading primitives
- `Position` - with computed `unrealized_pnl`, `cost_basis`, `current_value`
- `ArbitrageOpportunity` - with computed `profit_per_dollar`, `is_profitable`
- `PairTrade`, `StrategySignal`, `TraderProfile` - strategy-specific models

### CLI
Entry point: `polymarket_trader.main:cli` (Click group)
- Commands: `arbitrage`, `stat-arb`, `ai-model`, `market-maker`, `copy-trader`, `scan`, `status`, `markets`
- All strategy commands support `--dry-run`, `--config`, and strategy-specific options
- Uses `rich` for formatted terminal output (tables, panels)

## Development Conventions

### Code Style
- **Line length:** 100 characters (configured in `pyproject.toml`)
- **Ruff rules:** E, F, W, I, N, UP, B, C4 (E501 ignored)
- **Type hints:** Required on all function definitions (`disallow_untyped_defs = true` in mypy)
- **Docstrings:** Google-style with Args/Returns/Raises sections
- **Logging:** Use `logging.getLogger(__name__)` per module; structured log format

### Testing
- **Framework:** pytest with pytest-asyncio
- **Async mode:** `auto`
- **Coverage:** pytest-cov configured to report on `polymarket_trader` package
- **Test patterns:** Use `unittest.mock.Mock` for API clients, `pytest.fixture` for test setup
- **Test location:** `tests/` directory, files prefixed with `test_`
- All tests use mocked API clients - no live API calls in tests
- `os.environ` manipulation for Settings tests (clean up in each test)

### Dependencies
Core: `py-clob-client`, `requests`, `pydantic`, `pydantic-settings`, `pandas`, `numpy`, `scikit-learn`, `click`, `rich`, `structlog`
Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `mypy`, `ruff`

## Important Warnings

- **Never commit `.env` files** - contains private keys. `.gitignore` already excludes them.
- **Dry-run first** - always test strategies with `--dry-run` before live trading.
- **Copy trader is incomplete** - `_get_recent_trades()` returns empty list; requires blockchain integration for production use.
- **AI model needs training data** - `AIModelStrategy` requires calling `train_models()` or `load_models()` before `scan_opportunities()` will produce results.
- **Prices are 0-1 range** - Polymarket prices represent probabilities (0.50 = 50 cents = 50% probability).
- **Private key security** - stored as `SecretStr` in Settings; accessed via `get_private_key()` method.
