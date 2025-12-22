"""
Data API Client for Polymarket.

This module provides access to position and trade history data.
It combines data from the CLOB API and on-chain queries.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from polymarket_trader.api.clob_client import ClobClientWrapper, ClobAPIError
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import Position, Trade, OrderSide

logger = logging.getLogger(__name__)


class DataClient:
    """
    Client for retrieving position and trade data.
    
    Combines data from multiple sources:
    - CLOB API for trade history
    - Gamma API for market metadata
    - On-chain data for positions (future)
    
    Usage:
        client = DataClient(settings)
        positions = client.get_positions()
        trades = client.get_trade_history()
        pnl = client.calculate_pnl()
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
    ):
        """
        Initialize the data client.
        
        Args:
            settings: Configuration settings
            clob_client: Optional existing CLOB client
            gamma_client: Optional existing Gamma client
        """
        self.settings = settings or Settings()
        
        # Use provided clients or create new ones
        self._clob = clob_client or ClobClientWrapper(self.settings)
        self._gamma = gamma_client or GammaClient(self.settings.gamma_host)
        
        # Cache for market lookups
        self._market_cache: Dict[str, Dict[str, Any]] = {}
        
        logger.info("Data client initialized")
    
    def authenticate(self) -> None:
        """Authenticate for accessing private data."""
        self._clob.authenticate()
    
    def _ensure_authenticated(self) -> None:
        """Ensure CLOB client is authenticated."""
        if not self._clob.is_authenticated:
            self._clob.authenticate()
    
    def get_trade_history(
        self,
        limit: int = 100,
        market_id: Optional[str] = None,
    ) -> List[Trade]:
        """
        Get trade history.
        
        Args:
            limit: Maximum trades to return
            market_id: Optional filter by market
            
        Returns:
            List of Trade objects
        """
        self._ensure_authenticated()
        
        try:
            raw_trades = self._clob.get_trades(limit=limit)
            
            trades = []
            for raw in raw_trades:
                # Parse trade data
                trade = Trade(
                    trade_id=str(raw.get("id", raw.get("tradeId", ""))),
                    order_id=str(raw.get("orderId", raw.get("order_id", ""))),
                    token_id=raw.get("asset_id", raw.get("tokenId", "")),
                    market_id=raw.get("market", market_id),
                    side=OrderSide.BUY if raw.get("side", "").upper() == "BUY" else OrderSide.SELL,
                    price=float(raw.get("price", 0)),
                    size=float(raw.get("size", 0)),
                    fee=float(raw.get("fee", 0)),
                    timestamp=self._parse_timestamp(raw.get("timestamp", raw.get("time"))),
                )
                
                # Apply market filter if specified
                if market_id is None or trade.market_id == market_id:
                    trades.append(trade)
            
            return trades
            
        except ClobAPIError:
            raise
        except Exception as e:
            logger.error(f"Failed to get trade history: {e}")
            return []
    
    def get_positions(self) -> List[Position]:
        """
        Get current open positions.
        
        Returns:
            List of Position objects
        
        Note: This is a simplified implementation that tracks
        positions from trade history. A complete implementation
        would query on-chain balance data.
        """
        self._ensure_authenticated()
        
        try:
            # Get all trades and calculate net positions
            trades = self.get_trade_history(limit=500)
            
            # Aggregate by token
            position_map: Dict[str, Dict[str, float]] = {}
            
            for trade in trades:
                token_id = trade.token_id
                
                if token_id not in position_map:
                    position_map[token_id] = {
                        "size": 0.0,
                        "total_cost": 0.0,
                        "market_id": trade.market_id,
                    }
                
                if trade.side == OrderSide.BUY:
                    position_map[token_id]["size"] += trade.size
                    position_map[token_id]["total_cost"] += trade.size * trade.price
                else:
                    position_map[token_id]["size"] -= trade.size
                    position_map[token_id]["total_cost"] -= trade.size * trade.price
            
            # Convert to Position objects
            positions = []
            for token_id, data in position_map.items():
                size = data["size"]
                
                # Skip closed positions
                if abs(size) < 0.01:
                    continue
                
                # Calculate average entry price
                if size != 0:
                    avg_price = abs(data["total_cost"] / size) if size != 0 else 0
                else:
                    avg_price = 0
                
                # Get current price
                try:
                    current_price = self._clob.get_midpoint(token_id)
                except Exception:
                    current_price = avg_price
                
                positions.append(Position(
                    token_id=token_id,
                    market_id=data.get("market_id"),
                    size=size,
                    avg_entry_price=min(avg_price, 1.0),  # Cap at 1.0
                    current_price=current_price,
                ))
            
            return positions
            
        except ClobAPIError:
            raise
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []
    
    def get_position(self, token_id: str) -> Optional[Position]:
        """
        Get position for a specific token.
        
        Args:
            token_id: CLOB token ID
            
        Returns:
            Position or None if no position
        """
        positions = self.get_positions()
        for pos in positions:
            if pos.token_id == token_id:
                return pos
        return None
    
    def calculate_pnl(self) -> Dict[str, float]:
        """
        Calculate overall PnL.
        
        Returns:
            Dictionary with:
            - realized_pnl: Profit from closed positions
            - unrealized_pnl: Profit from open positions
            - total_pnl: Sum of realized and unrealized
            - total_fees: Total fees paid
        """
        self._ensure_authenticated()
        
        try:
            trades = self.get_trade_history(limit=1000)
            positions = self.get_positions()
            
            # Calculate realized PnL from closed trades
            # This is a simplified calculation
            total_fees = sum(t.fee for t in trades)
            
            # Calculate unrealized PnL from open positions
            unrealized_pnl = sum(p.unrealized_pnl for p in positions)
            
            # For realized PnL, we'd need to track closed positions
            # This is a placeholder - full implementation would track
            # position opens and closes
            realized_pnl = 0.0
            
            # Calculate from trade pairs (simplified)
            token_buys: Dict[str, List[Trade]] = {}
            token_sells: Dict[str, List[Trade]] = {}
            
            for trade in trades:
                if trade.side == OrderSide.BUY:
                    if trade.token_id not in token_buys:
                        token_buys[trade.token_id] = []
                    token_buys[trade.token_id].append(trade)
                else:
                    if trade.token_id not in token_sells:
                        token_sells[trade.token_id] = []
                    token_sells[trade.token_id].append(trade)
            
            # Match buys with sells (FIFO)
            for token_id in token_sells:
                if token_id not in token_buys:
                    continue
                
                buys = sorted(token_buys[token_id], key=lambda t: t.timestamp)
                sells = sorted(token_sells[token_id], key=lambda t: t.timestamp)
                
                buy_idx = 0
                remaining_buy_size = buys[buy_idx].size if buys else 0
                buy_price = buys[buy_idx].price if buys else 0
                
                for sell in sells:
                    remaining_sell = sell.size
                    
                    while remaining_sell > 0 and buy_idx < len(buys):
                        matched = min(remaining_sell, remaining_buy_size)
                        
                        # Profit = (sell_price - buy_price) * matched_size
                        realized_pnl += (sell.price - buy_price) * matched
                        
                        remaining_sell -= matched
                        remaining_buy_size -= matched
                        
                        if remaining_buy_size <= 0:
                            buy_idx += 1
                            if buy_idx < len(buys):
                                remaining_buy_size = buys[buy_idx].size
                                buy_price = buys[buy_idx].price
            
            return {
                "realized_pnl": realized_pnl,
                "unrealized_pnl": unrealized_pnl,
                "total_pnl": realized_pnl + unrealized_pnl,
                "total_fees": total_fees,
                "net_pnl": realized_pnl + unrealized_pnl - total_fees,
            }
            
        except Exception as e:
            logger.error(f"Failed to calculate PnL: {e}")
            return {
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "total_pnl": 0.0,
                "total_fees": 0.0,
                "net_pnl": 0.0,
            }
    
    def get_market_info(self, token_id: str) -> Optional[Dict[str, Any]]:
        """
        Get market information for a token.
        
        Args:
            token_id: CLOB token ID
            
        Returns:
            Market info dictionary or None
        """
        # Check cache
        if token_id in self._market_cache:
            return self._market_cache[token_id]
        
        # Fetch from Gamma API
        try:
            markets = self._gamma.get_markets(limit=500)
            
            for market in markets:
                for i, tid in enumerate(market.clob_token_ids):
                    if tid == token_id:
                        info = {
                            "market_id": market.id,
                            "question": market.question,
                            "outcome": market.outcomes[i] if i < len(market.outcomes) else "Unknown",
                            "condition_id": market.condition_id,
                            "slug": market.slug,
                        }
                        self._market_cache[token_id] = info
                        return info
            
            return None
            
        except Exception as e:
            logger.warning(f"Failed to get market info for {token_id}: {e}")
            return None
    
    def _parse_timestamp(self, ts: Any) -> datetime:
        """Parse timestamp from various formats."""
        if ts is None:
            return datetime.utcnow()
        
        if isinstance(ts, datetime):
            return ts
        
        if isinstance(ts, (int, float)):
            # Unix timestamp (seconds or milliseconds)
            if ts > 1e12:  # Milliseconds
                return datetime.utcfromtimestamp(ts / 1000)
            return datetime.utcfromtimestamp(ts)
        
        if isinstance(ts, str):
            try:
                # ISO format
                return datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except ValueError:
                pass
        
        return datetime.utcnow()
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive portfolio summary.
        
        Returns:
            Summary with positions, PnL, and metrics
        """
        positions = self.get_positions()
        pnl = self.calculate_pnl()
        
        total_value = sum(p.current_value for p in positions)
        total_cost = sum(p.cost_basis for p in positions)
        
        return {
            "positions_count": len(positions),
            "total_value": total_value,
            "total_cost": total_cost,
            "pnl": pnl,
            "positions": [
                {
                    "token_id": p.token_id,
                    "size": p.size,
                    "avg_price": p.avg_entry_price,
                    "current_price": p.current_price,
                    "value": p.current_value,
                    "pnl": p.unrealized_pnl,
                    "pnl_pct": p.unrealized_pnl_pct,
                }
                for p in positions
            ],
        }
