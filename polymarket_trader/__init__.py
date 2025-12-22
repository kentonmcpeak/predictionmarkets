"""
Polymarket Trader - Automated trading system for Polymarket prediction markets.

Strategies:
- Arbitrage: Dutch-book arbitrage (buy YES + NO < $1)
- Statistical Arbitrage: Trade correlated markets
- AI Models: ML-based probability estimation
- Market Making: Spread farming
- Copy Trading: Mirror successful traders
"""

__version__ = "0.1.0"
__author__ = "Antonio Mele"

from polymarket_trader.config.settings import Settings

__all__ = ["Settings", "__version__"]
