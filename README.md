# Polymarket Trader

Automated trading system for Polymarket prediction markets. Includes multiple trading strategies, comprehensive API clients, and a CLI interface.

## Features

- **5 Trading Strategies**:
  - 🎯 **Arbitrage**: Dutch-book arbitrage (buy YES + NO < $1)
  - 📊 **Statistical Arbitrage**: Pairs trading on correlated markets
  - 🤖 **AI Models**: ML-based probability estimation
  - 💹 **Market Making**: Spread farming / liquidity provision
  - 👥 **Copy Trading**: Mirror successful traders

- **Complete API Integration**:
  - Gamma API (market data, metadata)
  - CLOB API (order placement, orderbooks)
  - Built-in rate limiting and retry logic

- **Risk Management**:
  - Position size limits
  - Portfolio exposure limits
  - Daily loss limits
  - Stop-loss monitoring

- **Production Ready**:
  - CLI interface with rich output
  - Structured logging
  - Trade logging for analysis
  - Dry-run mode for testing

## Installation

```bash
# Clone the repository
cd /path/to/PredictionMarkets

# Install in development mode
pip install -e ".[dev]"

# Or install dependencies only
pip install -r requirements.txt
```

## Quick Start

### 1. Configure Environment

```bash
# Copy example config
cp .env.example .env

# Edit with your private key
nano .env
```

Required configuration:
```env
PRIVATE_KEY=your_polygon_private_key
```

### 2. Run Arbitrage Strategy (Dry Run)

```bash
# Scan for opportunities without trading
polymarket-trader scan --strategy arbitrage

# Run in dry-run mode
polymarket-trader arbitrage --dry-run
```

### 3. Check Market Data

```bash
# List top markets
polymarket-trader markets --limit 20

# Search markets
polymarket-trader markets --query "bitcoin"

# Check portfolio status
polymarket-trader status
```

## Strategies

### Arbitrage (Dutch-Book)

Buy a complete set of outcomes when total price < $1.

```bash
# Run with custom settings
polymarket-trader arbitrage --dry-run --min-profit 0.02 --poll-interval 1.0
```

**How it works:**
1. Scan all active markets
2. Get best ask price for each outcome
3. If sum of asks < $1, profit is guaranteed
4. Buy all outcomes simultaneously

**Example:**
- YES ask: $0.48
- NO ask: $0.49
- Total: $0.97
- Profit: $0.03 per $1 (3%)

### Statistical Arbitrage

Trade correlated markets that temporarily diverge.

```bash
polymarket-trader stat-arb --dry-run --pair "trump-wins:gop-senate"
```

**How it works:**
1. Monitor pairs of correlated markets
2. Calculate z-score of price spread
3. When z-score exceeds threshold, enter trade
4. Exit when prices converge

### AI Model

Use machine learning to estimate true probabilities.

```bash
# Train model first (requires historical data)
# Then run with trained model
polymarket-trader ai-model --dry-run --model-path models/ensemble.pkl
```

**Features:**
- Ensemble of RandomForest + GradientBoosting
- Feature engineering from market data
- Kelly criterion for position sizing
- Model persistence and retraining

### Market Maker

Provide liquidity and capture bid-ask spread.

```bash
polymarket-trader market-maker --dry-run --market "bitcoin-100k"
```

**Features:**
- Quote both bid and ask sides
- Inventory skew to manage risk
- Automatic quote refreshing

### Copy Trading

Mirror trades from successful wallets.

```bash
polymarket-trader copy-trader --dry-run --target "0x..."
```

> ⚠️ **Warning**: Copy trading requires blockchain monitoring which is not fully implemented in this version.

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PRIVATE_KEY` | Polygon wallet private key | Required |
| `FUNDER_ADDRESS` | Proxy wallet address | None |
| `SIGNATURE_TYPE` | 0=EOA, 1=Email, 2=Proxy | 0 |
| `CLOB_HOST` | CLOB API endpoint | https://clob.polymarket.com |
| `GAMMA_HOST` | Gamma API endpoint | https://gamma-api.polymarket.com |
| `CHAIN_ID` | Polygon chain ID | 137 |

### Strategy Settings

```env
# Arbitrage
ARBITRAGE_POLL_INTERVAL=2.0
ARBITRAGE_MIN_PROFIT=0.01
ARBITRAGE_MAX_POSITION=100.0

# Statistical Arbitrage
STAT_ARB_ZSCORE_ENTRY=2.0
STAT_ARB_ZSCORE_EXIT=0.5

# Risk Management
MAX_POSITION_SIZE=100.0
MAX_PORTFOLIO_EXPOSURE=1000.0
DAILY_LOSS_LIMIT=50.0
```

## Python API

### Basic Usage

```python
from polymarket_trader.config import Settings
from polymarket_trader.api import GammaClient, ClobClientWrapper
from polymarket_trader.strategies import ArbitrageStrategy

# Load settings
settings = Settings()

# Get market data
gamma = GammaClient()
markets = gamma.get_markets(limit=100)

# Run strategy (dry run)
strategy = ArbitrageStrategy(settings, dry_run=True)
opportunities = strategy.scan_opportunities()

for opp in opportunities:
    print(f"Market: {opp.market.question}")
    print(f"Profit: {opp.profit_percentage:.2f}%")
```

### Place Orders

```python
from polymarket_trader.api import ClobClientWrapper

clob = ClobClientWrapper(settings)
clob.authenticate()

# Get orderbook
book = clob.get_orderbook("token-id")
print(f"Best bid: {book.best_bid}, Best ask: {book.best_ask}")

# Place limit order
response = clob.place_limit_order(
    token_id="token-id",
    side="BUY",
    price=0.50,
    size=10,
)
print(f"Order ID: {response.order_id}")
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=polymarket_trader --cov-report=html

# Run specific test file
pytest tests/test_arbitrage.py -v
```

## Project Structure

```
polymarket_trader/
├── config/
│   └── settings.py          # Configuration management
├── api/
│   ├── gamma_client.py      # Market data API
│   ├── clob_client.py       # Trading API
│   └── data_client.py       # Position/trade data
├── models/
│   └── data_models.py       # Pydantic models
├── strategies/
│   ├── base.py              # Base strategy class
│   ├── arbitrage.py         # Dutch-book arbitrage
│   ├── stat_arb.py          # Statistical arbitrage
│   ├── ai_model.py          # ML probability models
│   ├── market_maker.py      # Spread farming
│   └── copy_trader.py       # Copy trading
├── utils/
│   ├── logging_utils.py     # Logging setup
│   └── helpers.py           # Utility functions
└── main.py                  # CLI entry point
```

## Risk Warning

⚠️ **IMPORTANT**: Trading on prediction markets involves significant risk.

- Start with small amounts ($100-$1000)
- Always use dry-run mode first
- Understand each strategy before using
- Monitor positions regularly
- Set appropriate risk limits

This software is provided as-is with no guarantees. Use at your own risk.

## License

MIT License - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a pull request

## Resources

- [Polymarket Documentation](https://docs.polymarket.com)
- [py-clob-client](https://github.com/Polymarket/py-clob-client)
- [Polymarket Agents](https://github.com/Polymarket/agents)
