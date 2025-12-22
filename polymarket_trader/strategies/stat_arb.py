"""
Statistical Arbitrage Strategy for Polymarket.

Pairs trading on correlated prediction markets. When normally correlated
markets diverge, we go long on the cheap one and short on the expensive one,
expecting mean reversion.

Example:
- Market A: "Trump wins 2024" at 0.55
- Market B: "GOP controls Senate" at 0.48
- Historical correlation: 0.85
- When A and B diverge significantly, trade the spread
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import (
    Market,
    Order,
    OrderResponse,
    OrderSide,
    OrderType,
    PairTrade,
)
from polymarket_trader.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class StatArbStrategy(BaseStrategy):
    """
    Statistical arbitrage strategy using pairs trading.
    
    This strategy:
    1. Identifies pairs of correlated markets
    2. Monitors the spread between their prices
    3. Trades when the spread deviates significantly (high z-score)
    4. Closes when the spread reverts to the mean
    
    Key concepts:
    - Correlation: How closely two markets move together
    - Cointegration: Long-term equilibrium relationship
    - Spread: Difference between market prices
    - Z-score: How many standard deviations from the mean
    
    Configuration:
        settings.stat_arb.zscore_entry: Z-score to enter trade (default: 2.0)
        settings.stat_arb.zscore_exit: Z-score to exit trade (default: 0.5)
        settings.stat_arb.lookback_days: Historical data window (default: 30)
    
    Usage:
        strategy = StatArbStrategy(settings)
        strategy.add_pair_by_slugs("trump-wins", "gop-senate")
        strategy.start()
    """
    
    name = "stat_arb"
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
        dry_run: bool = False,
    ):
        """
        Initialize statistical arbitrage strategy.
        
        Args:
            settings: Configuration settings
            clob_client: CLOB API client
            gamma_client: Gamma API client
            dry_run: If True, log trades without executing
        """
        super().__init__(
            settings=settings,
            clob_client=clob_client,
            gamma_client=gamma_client,
            dry_run=dry_run,
        )
        
        # Configuration
        self.zscore_entry = self.settings.stat_arb.zscore_entry
        self.zscore_exit = self.settings.stat_arb.zscore_exit
        self.lookback_days = self.settings.stat_arb.lookback_days
        
        # Track pairs and their history
        self._pairs: List[Tuple[Market, Market]] = []
        self._price_history: Dict[str, pd.DataFrame] = {}
        self._active_trades: Dict[str, PairTrade] = {}
        
        logger.info(
            f"StatArb strategy configured: "
            f"entry_zscore={self.zscore_entry}, exit_zscore={self.zscore_exit}"
        )
    
    # -------------------------------------------------------------------------
    # Pair management
    # -------------------------------------------------------------------------
    
    def add_pair(self, market_a: Market, market_b: Market) -> None:
        """
        Add a market pair to monitor.
        
        Args:
            market_a: First market
            market_b: Second market
        """
        self._pairs.append((market_a, market_b))
        logger.info(
            f"Added pair: '{market_a.question[:30]}...' vs '{market_b.question[:30]}...'"
        )
    
    def add_pair_by_slugs(self, slug_a: str, slug_b: str) -> bool:
        """
        Add a pair by market slugs.
        
        Args:
            slug_a: Slug of first market
            slug_b: Slug of second market
            
        Returns:
            True if pair was added successfully
        """
        market_a = self.gamma.get_market_by_slug(slug_a)
        market_b = self.gamma.get_market_by_slug(slug_b)
        
        if market_a and market_b:
            self.add_pair(market_a, market_b)
            return True
        else:
            logger.warning(f"Could not find markets for slugs: {slug_a}, {slug_b}")
            return False
    
    def add_pair_by_ids(self, id_a: str, id_b: str) -> bool:
        """
        Add a pair by market IDs.
        
        Args:
            id_a: ID of first market
            id_b: ID of second market
            
        Returns:
            True if pair was added successfully
        """
        market_a = self.gamma.get_market(id_a)
        market_b = self.gamma.get_market(id_b)
        
        if market_a and market_b:
            self.add_pair(market_a, market_b)
            return True
        else:
            logger.warning(f"Could not find markets for IDs: {id_a}, {id_b}")
            return False
    
    def clear_pairs(self) -> None:
        """Clear all monitored pairs."""
        self._pairs.clear()
        logger.info("Cleared all pairs")
    
    # -------------------------------------------------------------------------
    # Price history and analysis
    # -------------------------------------------------------------------------
    
    def _get_current_price(self, market: Market) -> Optional[float]:
        """Get current YES price for a market."""
        if not market.clob_token_ids:
            return market.yes_price
        
        try:
            return self.clob.get_midpoint(market.clob_token_ids[0])
        except Exception:
            return market.yes_price
    
    def _update_price_history(self, market: Market) -> None:
        """Update price history for a market."""
        price = self._get_current_price(market)
        if price is None:
            return
        
        timestamp = datetime.utcnow()
        
        if market.id not in self._price_history:
            self._price_history[market.id] = pd.DataFrame(
                columns=["timestamp", "price"]
            )
        
        new_row = pd.DataFrame([{"timestamp": timestamp, "price": price}])
        self._price_history[market.id] = pd.concat(
            [self._price_history[market.id], new_row],
            ignore_index=True
        )
        
        # Trim old data
        cutoff = timestamp - timedelta(days=self.lookback_days)
        df = self._price_history[market.id]
        self._price_history[market.id] = df[df["timestamp"] > cutoff]
    
    def _get_spread(
        self,
        market_a: Market,
        market_b: Market,
    ) -> Optional[float]:
        """Calculate current spread between two markets."""
        price_a = self._get_current_price(market_a)
        price_b = self._get_current_price(market_b)
        
        if price_a is None or price_b is None:
            return None
        
        return price_a - price_b
    
    def _calculate_zscore(
        self,
        market_a: Market,
        market_b: Market,
    ) -> Optional[float]:
        """
        Calculate z-score of current spread.
        
        Args:
            market_a: First market
            market_b: Second market
            
        Returns:
            Z-score or None if insufficient data
        """
        df_a = self._price_history.get(market_a.id)
        df_b = self._price_history.get(market_b.id)
        
        if df_a is None or df_b is None:
            return None
        
        if len(df_a) < 10 or len(df_b) < 10:
            return None
        
        # Merge on timestamp (approximate)
        # In production, you'd want matching timestamps
        prices_a = df_a["price"].values[-50:]  # Last 50 observations
        prices_b = df_b["price"].values[-50:]
        
        min_len = min(len(prices_a), len(prices_b))
        if min_len < 10:
            return None
        
        prices_a = prices_a[-min_len:]
        prices_b = prices_b[-min_len:]
        
        # Calculate spread history
        spreads = prices_a - prices_b
        
        # Current spread
        current_spread = self._get_spread(market_a, market_b)
        if current_spread is None:
            return None
        
        # Z-score
        mean_spread = np.mean(spreads)
        std_spread = np.std(spreads)
        
        if std_spread == 0:
            return 0.0
        
        zscore = (current_spread - mean_spread) / std_spread
        return float(zscore)
    
    def _calculate_correlation(
        self,
        market_a: Market,
        market_b: Market,
    ) -> Optional[float]:
        """Calculate correlation between two markets."""
        df_a = self._price_history.get(market_a.id)
        df_b = self._price_history.get(market_b.id)
        
        if df_a is None or df_b is None:
            return None
        
        if len(df_a) < 20 or len(df_b) < 20:
            return None
        
        prices_a = df_a["price"].values[-50:]
        prices_b = df_b["price"].values[-50:]
        
        min_len = min(len(prices_a), len(prices_b))
        if min_len < 20:
            return None
        
        correlation = np.corrcoef(prices_a[-min_len:], prices_b[-min_len:])[0, 1]
        return float(correlation)
    
    # -------------------------------------------------------------------------
    # Strategy implementation
    # -------------------------------------------------------------------------
    
    def scan_opportunities(self) -> List[PairTrade]:
        """
        Scan all pairs for trading opportunities.
        
        Returns:
            List of PairTrade opportunities
        """
        opportunities: List[PairTrade] = []
        
        for market_a, market_b in self._pairs:
            # Update price history
            self._update_price_history(market_a)
            self._update_price_history(market_b)
            
            # Check for existing position
            pair_key = f"{market_a.id}_{market_b.id}"
            existing_trade = self._active_trades.get(pair_key)
            
            # Calculate current metrics
            spread = self._get_spread(market_a, market_b)
            zscore = self._calculate_zscore(market_a, market_b)
            correlation = self._calculate_correlation(market_a, market_b)
            
            if zscore is None:
                logger.debug(f"Insufficient data for pair {pair_key}")
                continue
            
            logger.debug(
                f"Pair {pair_key}: spread={spread:.4f}, zscore={zscore:.2f}, "
                f"correlation={correlation:.2f if correlation else 'N/A'}"
            )
            
            if existing_trade:
                # Check for exit signal
                if abs(zscore) < self.zscore_exit:
                    logger.info(
                        f"Exit signal for pair: zscore={zscore:.2f} < {self.zscore_exit}"
                    )
                    # Update trade for exit
                    existing_trade.zscore = zscore
                    existing_trade.spread = spread or 0
                    opportunities.append(existing_trade)
            else:
                # Check for entry signal
                if abs(zscore) > self.zscore_entry:
                    # Determine direction
                    # If zscore > 0: A is expensive, B is cheap
                    # Short A, Long B
                    if zscore > 0:
                        long_market = market_b
                        short_market = market_a
                    else:
                        long_market = market_a
                        short_market = market_b
                    
                    trade = PairTrade(
                        market_a=long_market,
                        market_b=short_market,
                        spread=spread or 0,
                        zscore=zscore,
                        correlation=correlation or 0,
                        entry_zscore=zscore,
                        entry_timestamp=datetime.utcnow(),
                    )
                    
                    logger.info(
                        f"Entry signal: Long '{long_market.question[:30]}...', "
                        f"Short '{short_market.question[:30]}...', "
                        f"zscore={zscore:.2f}"
                    )
                    
                    opportunities.append(trade)
        
        return opportunities
    
    def execute_trade(
        self,
        opportunity: PairTrade,
    ) -> Optional[OrderResponse]:
        """
        Execute a pair trade.
        
        Args:
            opportunity: PairTrade to execute
            
        Returns:
            OrderResponse if successful
        """
        pair_key = f"{opportunity.market_a.id}_{opportunity.market_b.id}"
        existing_trade = self._active_trades.get(pair_key)
        
        if existing_trade:
            # Exit trade
            return self._close_pair_trade(opportunity)
        else:
            # Enter trade
            return self._open_pair_trade(opportunity)
    
    def _open_pair_trade(
        self,
        trade: PairTrade,
    ) -> Optional[OrderResponse]:
        """Open a new pair trade position."""
        pair_key = f"{trade.market_a.id}_{trade.market_b.id}"
        
        # Calculate position size
        position_size = min(
            self.settings.risk.max_position_size / 2,  # Split between two legs
            50.0  # Conservative default
        )
        
        logger.info(
            f"{'[DRY RUN] ' if self.dry_run else ''}"
            f"Opening pair trade: "
            f"Long {position_size} on '{trade.market_a.question[:25]}...', "
            f"Short {position_size} on '{trade.market_b.question[:25]}...'"
        )
        
        if self.dry_run:
            trade.position_size = position_size
            self._active_trades[pair_key] = trade
            return OrderResponse(
                order_id=f"dry_run_open_{pair_key}",
                status="FILLED",
                filled_size=position_size,
                message="Dry run - pair trade opened",
            )
        
        try:
            # Long leg (buy market_a YES)
            if trade.market_a.clob_token_ids:
                price_a = self._get_current_price(trade.market_a)
                if price_a:
                    self.clob.place_limit_order(
                        token_id=trade.market_a.clob_token_ids[0],
                        side="BUY",
                        price=min(price_a + 0.01, 0.99),  # Slightly above midpoint
                        size=position_size,
                        order_type=OrderType.GTC,
                    )
            
            # Short leg (buy market_b NO)
            if trade.market_b.clob_token_ids and len(trade.market_b.clob_token_ids) > 1:
                price_b = self._get_current_price(trade.market_b)
                if price_b:
                    # Buy NO token (index 1 typically)
                    self.clob.place_limit_order(
                        token_id=trade.market_b.clob_token_ids[1],
                        side="BUY",
                        price=min((1 - price_b) + 0.01, 0.99),
                        size=position_size,
                        order_type=OrderType.GTC,
                    )
            
            trade.position_size = position_size
            self._active_trades[pair_key] = trade
            
            return OrderResponse(
                order_id=f"pair_open_{pair_key}",
                status="OPEN",
                filled_size=position_size,
            )
            
        except Exception as e:
            logger.error(f"Failed to open pair trade: {e}")
            return None
    
    def _close_pair_trade(
        self,
        trade: PairTrade,
    ) -> Optional[OrderResponse]:
        """Close an existing pair trade position."""
        pair_key = f"{trade.market_a.id}_{trade.market_b.id}"
        existing = self._active_trades.get(pair_key)
        
        if not existing:
            return None
        
        logger.info(
            f"{'[DRY RUN] ' if self.dry_run else ''}"
            f"Closing pair trade: {pair_key}"
        )
        
        if self.dry_run:
            del self._active_trades[pair_key]
            return OrderResponse(
                order_id=f"dry_run_close_{pair_key}",
                status="FILLED",
                filled_size=existing.position_size,
                message="Dry run - pair trade closed",
            )
        
        try:
            # Close long leg (sell market_a YES)
            if trade.market_a.clob_token_ids:
                self.clob.place_limit_order(
                    token_id=trade.market_a.clob_token_ids[0],
                    side="SELL",
                    price=0.01,  # Market sell
                    size=existing.position_size,
                    order_type=OrderType.FOK,
                )
            
            # Close short leg (sell market_b NO)
            if trade.market_b.clob_token_ids and len(trade.market_b.clob_token_ids) > 1:
                self.clob.place_limit_order(
                    token_id=trade.market_b.clob_token_ids[1],
                    side="SELL",
                    price=0.01,
                    size=existing.position_size,
                    order_type=OrderType.FOK,
                )
            
            del self._active_trades[pair_key]
            
            return OrderResponse(
                order_id=f"pair_close_{pair_key}",
                status="FILLED",
                filled_size=existing.position_size,
            )
            
        except Exception as e:
            logger.error(f"Failed to close pair trade: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # Analysis utilities
    # -------------------------------------------------------------------------
    
    def find_correlated_pairs(
        self,
        min_correlation: float = 0.7,
        category: Optional[str] = None,
        limit: int = 20,
    ) -> List[Tuple[Market, Market, float]]:
        """
        Find pairs of correlated markets.
        
        This is computationally expensive - use sparingly!
        
        Args:
            min_correlation: Minimum correlation threshold
            category: Optional category filter
            limit: Maximum pairs to return
            
        Returns:
            List of (market_a, market_b, correlation) tuples
        """
        # Fetch markets
        markets = self.gamma.get_markets(
            limit=100,
            closed=False,
            active=True,
            category=category,
        )
        
        # Filter for binary markets with prices
        binary_markets = [
            m for m in markets
            if m.is_binary and m.yes_price is not None
        ]
        
        logger.info(f"Analyzing {len(binary_markets)} binary markets for correlation")
        
        # Build price matrix (simplified - using current prices only)
        # In production, you'd use historical price data
        pairs_with_correlation: List[Tuple[Market, Market, float]] = []
        
        for i, market_a in enumerate(binary_markets):
            for market_b in binary_markets[i + 1:]:
                # Simple correlation proxy based on price similarity
                # Real implementation would use historical data
                price_a = market_a.yes_price or 0.5
                price_b = market_b.yes_price or 0.5
                
                # Check if markets might be related (similar prices suggest correlation)
                price_diff = abs(price_a - price_b)
                
                # This is a placeholder - real correlation requires historical data
                estimated_corr = 1.0 - price_diff
                
                if estimated_corr >= min_correlation:
                    pairs_with_correlation.append((market_a, market_b, estimated_corr))
        
        # Sort by correlation
        pairs_with_correlation.sort(key=lambda x: x[2], reverse=True)
        
        return pairs_with_correlation[:limit]
    
    def get_pair_status(self) -> Dict[str, Any]:
        """Get status of all monitored pairs."""
        status = []
        
        for market_a, market_b in self._pairs:
            pair_key = f"{market_a.id}_{market_b.id}"
            
            spread = self._get_spread(market_a, market_b)
            zscore = self._calculate_zscore(market_a, market_b)
            correlation = self._calculate_correlation(market_a, market_b)
            
            active_trade = self._active_trades.get(pair_key)
            
            status.append({
                "pair_key": pair_key,
                "market_a": market_a.question[:50],
                "market_b": market_b.question[:50],
                "spread": spread,
                "zscore": zscore,
                "correlation": correlation,
                "has_position": active_trade is not None,
                "position_size": active_trade.position_size if active_trade else 0,
            })
        
        return {
            "pairs_monitored": len(self._pairs),
            "active_positions": len(self._active_trades),
            "pairs": status,
        }
