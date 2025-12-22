"""
Arbitrage Strategy for Polymarket.

Dutch-book arbitrage: Buy a complete set of outcomes (YES + NO)
when the total price is less than $1, guaranteeing a profit
regardless of the market outcome.

Example:
- Market: "Will Bitcoin hit $100k?"
- YES price: $0.48
- NO price: $0.49
- Total: $0.97
- Profit: $0.03 per $1 invested (3%)
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import (
    ArbitrageOpportunity,
    Market,
    Order,
    OrderResponse,
    OrderSide,
    OrderType,
)
from polymarket_trader.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class ArbitrageStrategy(BaseStrategy):
    """
    Dutch-book arbitrage strategy.
    
    Scans markets for opportunities where buying all outcomes
    costs less than $1, guaranteeing a profit when the market resolves.
    
    For binary markets (YES/NO):
    - If YES ask + NO ask < 1.0, buy both
    - Profit = 1.0 - (YES price + NO price)
    
    For multi-outcome markets:
    - Sum all outcome ask prices
    - If sum < 1.0, buy all outcomes
    - Profit = 1.0 - sum
    
    Configuration:
        settings.arbitrage.min_profit: Minimum profit threshold (default: 0.01 = 1%)
        settings.arbitrage.max_position: Max size per opportunity (default: $100)
        settings.arbitrage.poll_interval: Seconds between scans (default: 2)
    
    Usage:
        strategy = ArbitrageStrategy(settings, dry_run=True)
        opportunities = strategy.run_once()
        
        # Or continuous mode
        strategy.start()
    """
    
    name = "arbitrage"
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
        dry_run: bool = False,
        min_liquidity: float = 100.0,
        target_categories: Optional[List[str]] = None,
    ):
        """
        Initialize arbitrage strategy.
        
        Args:
            settings: Configuration settings
            clob_client: CLOB API client
            gamma_client: Gamma API client
            dry_run: If True, log trades without executing
            min_liquidity: Minimum market liquidity to consider
            target_categories: Optional list of categories to focus on
        """
        super().__init__(
            settings=settings,
            clob_client=clob_client,
            gamma_client=gamma_client,
            dry_run=dry_run,
        )
        
        self.min_liquidity = min_liquidity
        self.target_categories = target_categories or []
        
        # Get strategy-specific settings
        self.min_profit = self.settings.arbitrage.min_profit
        self.max_position = self.settings.arbitrage.max_position
        
        logger.info(
            f"Arbitrage strategy configured: "
            f"min_profit={self.min_profit}, max_position=${self.max_position}"
        )
    
    def scan_opportunities(self) -> List[ArbitrageOpportunity]:
        """
        Scan all markets for arbitrage opportunities.
        
        Returns:
            List of ArbitrageOpportunity objects
        """
        opportunities: List[ArbitrageOpportunity] = []
        
        try:
            # Fetch active markets
            markets = self.gamma.get_markets(
                limit=200,
                closed=False,
                active=True,
                liquidity_min=self.min_liquidity,
                order="volume",
                ascending=False,
            )
            
            logger.debug(f"Scanning {len(markets)} markets for arbitrage")
            
            for market in markets:
                # Skip if no token IDs
                if not market.clob_token_ids:
                    continue
                
                # Check for arbitrage opportunity
                opp = self._check_market(market)
                if opp and opp.is_profitable:
                    if opp.profit_per_dollar >= self.min_profit:
                        opportunities.append(opp)
                        logger.info(
                            f"Found arbitrage: {market.question[:50]}... "
                            f"Profit: {opp.profit_percentage:.2f}% "
                            f"(${opp.profit_per_dollar:.4f}/dollar)"
                        )
            
            logger.info(f"Found {len(opportunities)} arbitrage opportunities")
            return opportunities
            
        except Exception as e:
            logger.error(f"Error scanning for arbitrage: {e}")
            return []
    
    def _check_market(self, market: Market) -> Optional[ArbitrageOpportunity]:
        """
        Check a single market for arbitrage opportunity.
        
        Args:
            market: Market to check
            
        Returns:
            ArbitrageOpportunity if found, None otherwise
        """
        try:
            # Get order books for all outcomes
            orderbooks = self.clob.get_orderbooks(market.clob_token_ids)
            
            outcome_prices: Dict[str, float] = {}
            max_sizes: List[float] = []
            
            for i, token_id in enumerate(market.clob_token_ids):
                book = orderbooks.get(token_id)
                if not book:
                    continue
                
                # Get best ask (price to buy)
                if book.best_ask is not None:
                    outcome_name = market.outcomes[i] if i < len(market.outcomes) else f"Outcome {i}"
                    outcome_prices[outcome_name] = book.best_ask
                    
                    # Calculate max size from liquidity at best ask
                    if book.asks:
                        ask_size = sum(a.size for a in book.asks if a.price == book.best_ask)
                        max_sizes.append(ask_size)
                else:
                    # No ask available, can't complete arbitrage
                    return None
            
            # Check if we have prices for all outcomes
            if len(outcome_prices) != len(market.clob_token_ids):
                return None
            
            # Calculate total cost
            total_cost = sum(outcome_prices.values())
            
            # Determine max size (limited by smallest liquidity)
            max_size = min(max_sizes) if max_sizes else 0
            max_size = min(max_size, self.max_position)  # Apply position limit
            
            return ArbitrageOpportunity(
                market=market,
                outcome_prices=outcome_prices,
                total_cost=total_cost,
                guaranteed_payout=1.0,
                max_size=max_size,
                timestamp=datetime.utcnow(),
            )
            
        except Exception as e:
            logger.debug(f"Error checking market {market.id}: {e}")
            return None
    
    def execute_trade(
        self,
        opportunity: ArbitrageOpportunity,
    ) -> Optional[OrderResponse]:
        """
        Execute arbitrage trade by buying all outcomes.
        
        Args:
            opportunity: ArbitrageOpportunity to execute
            
        Returns:
            OrderResponse if successful, None otherwise
        """
        if not opportunity.is_profitable:
            logger.warning("Attempted to execute non-profitable opportunity")
            return None
        
        # Calculate position size
        size = min(opportunity.max_size, self.max_position)
        
        if size < 1.0:
            logger.debug(f"Skipping opportunity: size too small ({size})")
            return None
        
        market = opportunity.market
        
        logger.info(
            f"{'[DRY RUN] ' if self.dry_run else ''}"
            f"Executing arbitrage on '{market.question[:40]}...' "
            f"Size: {size:.2f} shares, Expected profit: ${opportunity.profit_per_dollar * size:.2f}"
        )
        
        if self.dry_run:
            # Simulate successful execution
            return OrderResponse(
                order_id=f"dry_run_{datetime.utcnow().timestamp()}",
                status="FILLED",
                filled_size=size,
                average_price=opportunity.total_cost,
                message="Dry run - no actual trade executed",
            )
        
        # Execute orders for each outcome
        orders_placed = []
        
        try:
            for i, (outcome, price) in enumerate(opportunity.outcome_prices.items()):
                token_id = market.clob_token_ids[i]
                
                # Create order
                order = Order(
                    token_id=token_id,
                    side=OrderSide.BUY,
                    price=price,
                    size=size,
                    order_type=OrderType.GTC,  # Use limit orders at ask price
                )
                
                # Risk check
                if not self.check_risk_limits(order):
                    logger.warning(f"Order failed risk check for {outcome}")
                    # Cancel any orders already placed
                    for placed_order in orders_placed:
                        self.clob.cancel_order(placed_order.order_id)
                    return None
                
                # Place order
                response = self.clob.place_limit_order(
                    token_id=token_id,
                    side="BUY",
                    price=price,
                    size=size,
                    order_type=OrderType.GTC,
                )
                
                orders_placed.append(response)
                logger.info(f"Placed order for {outcome}: {response.order_id}")
            
            # Return the last order response
            # In practice, you'd want to track all orders
            return orders_placed[-1] if orders_placed else None
            
        except Exception as e:
            logger.error(f"Failed to execute arbitrage: {e}")
            
            # Attempt to cancel any placed orders
            for response in orders_placed:
                try:
                    self.clob.cancel_order(response.order_id)
                except Exception:
                    pass
            
            return None
    
    def find_best_opportunities(
        self,
        limit: int = 10,
    ) -> List[ArbitrageOpportunity]:
        """
        Find and rank the best arbitrage opportunities.
        
        Args:
            limit: Maximum opportunities to return
            
        Returns:
            List of opportunities sorted by profit
        """
        opportunities = self.scan_opportunities()
        
        # Sort by profit percentage (descending)
        opportunities.sort(key=lambda x: x.profit_percentage, reverse=True)
        
        return opportunities[:limit]
    
    def estimate_daily_opportunities(
        self,
        scan_count: int = 100,
    ) -> Dict[str, Any]:
        """
        Estimate potential daily opportunities by running multiple scans.
        
        This is useful for backtesting and strategy evaluation.
        
        Args:
            scan_count: Number of scans to run
            
        Returns:
            Summary statistics
        """
        all_opportunities: List[ArbitrageOpportunity] = []
        
        for i in range(scan_count):
            opps = self.scan_opportunities()
            all_opportunities.extend(opps)
            
            if i < scan_count - 1:
                import time
                time.sleep(1)  # Brief pause between scans
        
        if not all_opportunities:
            return {
                "scan_count": scan_count,
                "total_opportunities": 0,
                "unique_markets": 0,
                "avg_profit_pct": 0,
                "max_profit_pct": 0,
                "estimated_daily_profit": 0,
            }
        
        # Calculate statistics
        unique_markets = len(set(o.market.id for o in all_opportunities))
        avg_profit = sum(o.profit_percentage for o in all_opportunities) / len(all_opportunities)
        max_profit = max(o.profit_percentage for o in all_opportunities)
        
        # Estimate daily profit (assuming max position on each opportunity)
        total_profit = sum(min(o.max_profit, self.max_position * o.profit_per_dollar) 
                          for o in all_opportunities)
        
        return {
            "scan_count": scan_count,
            "total_opportunities": len(all_opportunities),
            "unique_markets": unique_markets,
            "avg_profit_pct": avg_profit,
            "max_profit_pct": max_profit,
            "estimated_daily_profit": total_profit,
        }
