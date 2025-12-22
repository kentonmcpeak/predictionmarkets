"""
Market Maker Strategy for Polymarket.

Provides liquidity by placing orders on both sides of the market,
capturing the bid-ask spread while managing inventory risk.

Example:
- Market midpoint: 0.50
- Place bid at 0.48, ask at 0.52
- Capture 0.04 spread on round-trip trades
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import (
    Market,
    Order,
    OrderBook,
    OrderResponse,
    OrderSide,
    OrderType,
)
from polymarket_trader.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class MarketMakerStrategy(BaseStrategy):
    """
    Market making (spread farming) strategy.
    
    This strategy:
    1. Places limit orders on both bid and ask sides
    2. Captures the spread when both sides fill
    3. Manages inventory to avoid directional exposure
    4. Refreshes quotes as the market moves
    
    Key concepts:
    - Spread: Distance between bid and ask prices
    - Inventory: Net position (positive = long, negative = short)
    - Skew: Adjusting quote prices based on inventory
    
    Configuration:
        settings.market_maker.spread_target: Target spread (default: 0.02)
        settings.market_maker.max_position: Max inventory (default: 500)
    
    Usage:
        strategy = MarketMakerStrategy(settings)
        strategy.add_market_by_slug("bitcoin-100k")
        strategy.start()
    """
    
    name = "market_maker"
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
        dry_run: bool = False,
    ):
        """
        Initialize market maker strategy.
        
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
        self.spread_target = self.settings.market_maker.spread_target
        self.max_position = self.settings.market_maker.max_position
        
        # Markets to make
        self._markets: List[Market] = []
        
        # Track our quotes and inventory
        self._active_orders: Dict[str, Dict[str, str]] = {}  # market_id -> {bid_id, ask_id}
        self._inventory: Dict[str, float] = {}  # token_id -> position
        
        # Order sizes
        self._default_size = 10.0  # Shares per quote
        
        logger.info(
            f"Market maker configured: "
            f"spread_target={self.spread_target}, max_position=${self.max_position}"
        )
    
    # -------------------------------------------------------------------------
    # Market management
    # -------------------------------------------------------------------------
    
    def add_market(self, market: Market) -> None:
        """Add a market to make."""
        self._markets.append(market)
        logger.info(f"Added market for making: '{market.question[:50]}...'")
    
    def add_market_by_slug(self, slug: str) -> bool:
        """Add a market by slug."""
        market = self.gamma.get_market_by_slug(slug)
        if market:
            self.add_market(market)
            return True
        logger.warning(f"Market not found: {slug}")
        return False
    
    def add_market_by_id(self, market_id: str) -> bool:
        """Add a market by ID."""
        market = self.gamma.get_market(market_id)
        if market:
            self.add_market(market)
            return True
        logger.warning(f"Market not found: {market_id}")
        return False
    
    def remove_market(self, market_id: str) -> bool:
        """Remove a market and cancel its quotes."""
        for i, m in enumerate(self._markets):
            if m.id == market_id:
                # Cancel active orders
                self._cancel_quotes(market_id)
                del self._markets[i]
                logger.info(f"Removed market: {market_id}")
                return True
        return False
    
    def clear_markets(self) -> None:
        """Clear all markets and cancel all quotes."""
        for market in self._markets:
            self._cancel_quotes(market.id)
        self._markets.clear()
        logger.info("Cleared all markets")
    
    # -------------------------------------------------------------------------
    # Quote management
    # -------------------------------------------------------------------------
    
    def _calculate_quotes(
        self,
        market: Market,
        orderbook: OrderBook,
    ) -> Optional[Dict[str, float]]:
        """
        Calculate bid and ask prices for a market.
        
        Args:
            market: Market to quote
            orderbook: Current orderbook
            
        Returns:
            Dictionary with bid and ask prices
        """
        # Get current midpoint
        midpoint = orderbook.midpoint
        if midpoint is None:
            # Fall back to market price
            midpoint = market.yes_price or 0.5
        
        # Base spread
        half_spread = self.spread_target / 2
        
        # Calculate inventory skew
        token_id = market.clob_token_ids[0] if market.clob_token_ids else None
        inventory = self._inventory.get(token_id, 0) if token_id else 0
        
        # Skew: If we're long, lower bid and raise ask to reduce inventory
        # If we're short, raise bid and lower ask
        max_skew = 0.02  # Maximum 2% skew
        inventory_ratio = inventory / self.max_position if self.max_position > 0 else 0
        skew = inventory_ratio * max_skew
        
        # Calculate final prices
        bid_price = midpoint - half_spread - skew
        ask_price = midpoint + half_spread - skew
        
        # Ensure valid prices
        bid_price = max(0.01, min(bid_price, 0.98))
        ask_price = max(0.02, min(ask_price, 0.99))
        
        # Ensure bid < ask
        if bid_price >= ask_price:
            bid_price = ask_price - 0.01
        
        return {
            "bid": bid_price,
            "ask": ask_price,
            "midpoint": midpoint,
            "skew": skew,
        }
    
    def _place_quotes(self, market: Market) -> bool:
        """
        Place or update quotes for a market.
        
        Args:
            market: Market to quote
            
        Returns:
            True if quotes were placed successfully
        """
        if not market.clob_token_ids:
            return False
        
        token_id = market.clob_token_ids[0]
        
        try:
            # Get current orderbook
            orderbook = self.clob.get_orderbook(token_id)
            
            # Calculate quote prices
            quotes = self._calculate_quotes(market, orderbook)
            if not quotes:
                return False
            
            bid_price = quotes["bid"]
            ask_price = quotes["ask"]
            
            logger.debug(
                f"Quotes for {market.id[:8]}: "
                f"bid={bid_price:.4f}, ask={ask_price:.4f}"
            )
            
            if self.dry_run:
                logger.info(
                    f"[DRY RUN] Would place quotes: "
                    f"BID {self._default_size}@{bid_price:.4f}, "
                    f"ASK {self._default_size}@{ask_price:.4f}"
                )
                return True
            
            # Cancel existing quotes
            self._cancel_quotes(market.id)
            
            # Place new bid
            bid_response = self.clob.place_limit_order(
                token_id=token_id,
                side="BUY",
                price=bid_price,
                size=self._default_size,
                order_type=OrderType.GTC,
            )
            
            # Place new ask
            ask_response = self.clob.place_limit_order(
                token_id=token_id,
                side="SELL",
                price=ask_price,
                size=self._default_size,
                order_type=OrderType.GTC,
            )
            
            # Track orders
            self._active_orders[market.id] = {
                "bid_id": bid_response.order_id,
                "ask_id": ask_response.order_id,
                "bid_price": bid_price,
                "ask_price": ask_price,
            }
            
            logger.info(
                f"Placed quotes for '{market.question[:30]}...': "
                f"BID {self._default_size}@{bid_price:.4f}, "
                f"ASK {self._default_size}@{ask_price:.4f}"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to place quotes for {market.id}: {e}")
            return False
    
    def _cancel_quotes(self, market_id: str) -> bool:
        """Cancel all quotes for a market."""
        orders = self._active_orders.get(market_id, {})
        
        if not orders:
            return True
        
        if self.dry_run:
            logger.debug(f"[DRY RUN] Would cancel quotes for {market_id}")
            del self._active_orders[market_id]
            return True
        
        success = True
        
        if "bid_id" in orders:
            if not self.clob.cancel_order(orders["bid_id"]):
                success = False
        
        if "ask_id" in orders:
            if not self.clob.cancel_order(orders["ask_id"]):
                success = False
        
        if success:
            del self._active_orders[market_id]
        
        return success
    
    def _check_fills(self, market: Market) -> None:
        """
        Check for filled orders and update inventory.
        
        In a real implementation, this would:
        1. Query order status for active quotes
        2. Update inventory when orders fill
        3. Trigger quote refresh if needed
        """
        orders = self._active_orders.get(market.id, {})
        if not orders:
            return
        
        # This is a placeholder - in production, you'd:
        # 1. Get order status from CLOB
        # 2. Check for partial/full fills
        # 3. Update inventory accordingly
        
        token_id = market.clob_token_ids[0] if market.clob_token_ids else None
        if not token_id:
            return
        
        # For now, we don't have a way to check fill status
        # This would require WebSocket subscriptions or polling
    
    def _should_refresh_quotes(self, market: Market) -> bool:
        """
        Determine if quotes need to be refreshed.
        
        Reasons to refresh:
        1. Market price moved significantly
        2. Our inventory changed
        3. Quotes were filled
        4. Quotes are too old
        """
        orders = self._active_orders.get(market.id, {})
        if not orders:
            return True  # No quotes, need to place
        
        if not market.clob_token_ids:
            return False
        
        try:
            # Get current market state
            token_id = market.clob_token_ids[0]
            orderbook = self.clob.get_orderbook(token_id)
            
            if orderbook.midpoint is None:
                return False
            
            # Check if market moved significantly
            our_midpoint = (orders.get("bid_price", 0) + orders.get("ask_price", 0)) / 2
            market_move = abs(orderbook.midpoint - our_midpoint)
            
            # Refresh if market moved by more than half our spread
            if market_move > self.spread_target / 2:
                logger.debug(f"Market moved {market_move:.4f}, refreshing quotes")
                return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Error checking quote refresh: {e}")
            return False
    
    # -------------------------------------------------------------------------
    # Strategy implementation
    # -------------------------------------------------------------------------
    
    def scan_opportunities(self) -> List[Market]:
        """
        Scan for markets that need quote updates.
        
        Returns:
            List of markets needing quote refresh
        """
        markets_to_update: List[Market] = []
        
        for market in self._markets:
            # Check for fills
            self._check_fills(market)
            
            # Check if refresh needed
            if self._should_refresh_quotes(market):
                markets_to_update.append(market)
        
        if markets_to_update:
            logger.debug(f"Found {len(markets_to_update)} markets needing quote refresh")
        
        return markets_to_update
    
    def execute_trade(
        self,
        opportunity: Market,
    ) -> Optional[OrderResponse]:
        """
        Update quotes for a market.
        
        Args:
            opportunity: Market to update
            
        Returns:
            OrderResponse (mock) if successful
        """
        success = self._place_quotes(opportunity)
        
        if success:
            return OrderResponse(
                order_id=f"mm_{opportunity.id}",
                status="OPEN",
                message="Quotes updated",
            )
        return None
    
    # -------------------------------------------------------------------------
    # Inventory management
    # -------------------------------------------------------------------------
    
    def get_inventory(self) -> Dict[str, float]:
        """Get current inventory across all markets."""
        return dict(self._inventory)
    
    def get_net_exposure(self) -> float:
        """Get net dollar exposure."""
        # Would need current prices to calculate properly
        return sum(abs(v) for v in self._inventory.values())
    
    def is_inventory_exceeded(self) -> bool:
        """Check if any position exceeds max limit."""
        return any(abs(v) > self.max_position for v in self._inventory.values())
    
    # -------------------------------------------------------------------------
    # Lifecycle overrides
    # -------------------------------------------------------------------------
    
    def stop(self) -> None:
        """Stop strategy and cancel all quotes."""
        logger.info("Stopping market maker and cancelling quotes...")
        
        for market in self._markets:
            self._cancel_quotes(market.id)
        
        super().stop()
    
    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive strategy status."""
        base_status = super().get_status()
        
        base_status.update({
            "markets_count": len(self._markets),
            "active_quotes": len(self._active_orders),
            "inventory": self._inventory,
            "net_exposure": self.get_net_exposure(),
            "spread_target": self.spread_target,
            "max_position": self.max_position,
        })
        
        return base_status


class SpreadFarmer(MarketMakerStrategy):
    """
    Alias for MarketMakerStrategy.
    
    'Spread farming' is another term for market making -
    earning the bid-ask spread by providing liquidity.
    """
    
    name = "spread_farmer"
