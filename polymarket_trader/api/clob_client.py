"""
CLOB API Client Wrapper for Polymarket.

This module wraps the official py-clob-client library with
additional functionality for easier trading operations.

The CLOB (Central Limit Order Book) API handles:
- Order placement and cancellation
- Order book retrieval
- Trade execution
- Authentication
"""

import logging
from typing import Any, Dict, List, Optional

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import (
    BookParams,
    MarketOrderArgs,
    OpenOrderParams,
    OrderArgs,
    OrderType as ClobOrderType,
)
from py_clob_client.order_builder.constants import BUY, SELL

from polymarket_trader.config.settings import Settings
from polymarket_trader.models import (
    Order,
    OrderBook,
    OrderBookLevel,
    OrderResponse,
    OrderSide,
    OrderType,
    Trade,
)

logger = logging.getLogger(__name__)


class ClobAPIError(Exception):
    """Exception raised for CLOB API errors."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ClobClientWrapper:
    """
    Wrapper around py-clob-client with enhanced functionality.
    
    Provides:
    - Simplified authentication setup
    - Type-safe order placement
    - Error handling and validation
    - Conversion between internal models and API types
    
    Usage:
        settings = Settings()
        client = ClobClientWrapper(settings)
        
        # Read-only operations (no auth needed)
        midpoint = client.get_midpoint(token_id)
        book = client.get_orderbook(token_id)
        
        # Trading operations (requires auth)
        client.authenticate()
        order = client.place_market_order(token_id, "BUY", 25.0)
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize the CLOB client wrapper.
        
        Args:
            settings: Configuration settings. If None, loads from environment.
        """
        self.settings = settings or Settings()
        
        # Initialize read-only client first
        self._client = ClobClient(self.settings.clob_host)
        self._authenticated = False
        
        logger.info(f"CLOB client initialized for {self.settings.clob_host}")
    
    def authenticate(self) -> None:
        """
        Set up authentication for trading operations.
        
        This must be called before placing orders.
        """
        if self._authenticated:
            return
        
        try:
            # Create authenticated client
            self._client = ClobClient(
                self.settings.clob_host,
                key=self.settings.get_private_key(),
                chain_id=self.settings.chain_id,
                signature_type=self.settings.signature_type,
                funder=self.settings.funder_address,
            )
            
            # Derive and set API credentials
            creds = self._client.create_or_derive_api_creds()
            self._client.set_api_creds(creds)
            
            self._authenticated = True
            logger.info("CLOB client authenticated successfully")
            
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            raise ClobAPIError(f"Failed to authenticate: {e}")
    
    @property
    def is_authenticated(self) -> bool:
        """Check if client is authenticated for trading."""
        return self._authenticated
    
    def _require_auth(self) -> None:
        """Raise error if not authenticated."""
        if not self._authenticated:
            raise ClobAPIError(
                "Client not authenticated. Call authenticate() first."
            )
    
    # -------------------------------------------------------------------------
    # Read-only operations (no authentication required)
    # -------------------------------------------------------------------------
    
    def check_connection(self) -> bool:
        """
        Check if API is reachable.
        
        Returns:
            True if connected, False otherwise
        """
        try:
            result = self._client.get_ok()
            return result == "OK"
        except Exception as e:
            logger.warning(f"Connection check failed: {e}")
            return False
    
    def get_server_time(self) -> int:
        """
        Get server timestamp.
        
        Returns:
            Server time as Unix timestamp
        """
        try:
            return self._client.get_server_time()
        except Exception as e:
            logger.error(f"Failed to get server time: {e}")
            raise ClobAPIError(f"Failed to get server time: {e}")
    
    def get_midpoint(self, token_id: str) -> float:
        """
        Get midpoint price for a token.
        
        Args:
            token_id: CLOB token ID
            
        Returns:
            Midpoint price (0.0 to 1.0)
        """
        try:
            result = self._client.get_midpoint(token_id)
            return float(result) if result else 0.0
        except Exception as e:
            logger.error(f"Failed to get midpoint for {token_id}: {e}")
            raise ClobAPIError(f"Failed to get midpoint: {e}")
    
    def get_price(self, token_id: str, side: str = "BUY") -> float:
        """
        Get best available price for a side.
        
        Args:
            token_id: CLOB token ID
            side: "BUY" or "SELL"
            
        Returns:
            Best price for the specified side
        """
        try:
            clob_side = BUY if side.upper() == "BUY" else SELL
            result = self._client.get_price(token_id, side=clob_side)
            return float(result) if result else 0.0
        except Exception as e:
            logger.error(f"Failed to get price for {token_id}: {e}")
            raise ClobAPIError(f"Failed to get price: {e}")
    
    def get_orderbook(self, token_id: str) -> OrderBook:
        """
        Get order book for a token.
        
        Args:
            token_id: CLOB token ID
            
        Returns:
            OrderBook with bids and asks
        """
        try:
            book = self._client.get_order_book(token_id)
            
            # Parse bids
            bids = []
            for bid in book.bids if hasattr(book, 'bids') and book.bids else []:
                if isinstance(bid, dict):
                    bids.append(OrderBookLevel(
                        price=float(bid.get("price", 0)),
                        size=float(bid.get("size", 0)),
                    ))
                else:
                    bids.append(OrderBookLevel(
                        price=float(getattr(bid, 'price', 0)),
                        size=float(getattr(bid, 'size', 0)),
                    ))
            
            # Parse asks
            asks = []
            for ask in book.asks if hasattr(book, 'asks') and book.asks else []:
                if isinstance(ask, dict):
                    asks.append(OrderBookLevel(
                        price=float(ask.get("price", 0)),
                        size=float(ask.get("size", 0)),
                    ))
                else:
                    asks.append(OrderBookLevel(
                        price=float(getattr(ask, 'price', 0)),
                        size=float(getattr(ask, 'size', 0)),
                    ))
            
            return OrderBook(
                token_id=token_id,
                bids=bids,
                asks=asks,
            )
            
        except Exception as e:
            logger.error(f"Failed to get orderbook for {token_id}: {e}")
            raise ClobAPIError(f"Failed to get orderbook: {e}")
    
    def get_orderbooks(self, token_ids: List[str]) -> Dict[str, OrderBook]:
        """
        Get order books for multiple tokens in one request.
        
        Args:
            token_ids: List of CLOB token IDs
            
        Returns:
            Dictionary mapping token_id to OrderBook
        """
        try:
            params = [BookParams(token_id=tid) for tid in token_ids]
            books = self._client.get_order_books(params)
            
            result = {}
            for book in books:
                token_id = book.market if hasattr(book, 'market') else book.get('asset_id', '')
                
                # Parse bids and asks
                bids = []
                asks = []
                
                raw_bids = book.bids if hasattr(book, 'bids') else book.get('bids', [])
                raw_asks = book.asks if hasattr(book, 'asks') else book.get('asks', [])
                
                for bid in raw_bids or []:
                    bids.append(OrderBookLevel(
                        price=float(bid.get("price", 0) if isinstance(bid, dict) else getattr(bid, 'price', 0)),
                        size=float(bid.get("size", 0) if isinstance(bid, dict) else getattr(bid, 'size', 0)),
                    ))
                
                for ask in raw_asks or []:
                    asks.append(OrderBookLevel(
                        price=float(ask.get("price", 0) if isinstance(ask, dict) else getattr(ask, 'price', 0)),
                        size=float(ask.get("size", 0) if isinstance(ask, dict) else getattr(ask, 'size', 0)),
                    ))
                
                result[token_id] = OrderBook(
                    token_id=token_id,
                    bids=bids,
                    asks=asks,
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to get orderbooks: {e}")
            raise ClobAPIError(f"Failed to get orderbooks: {e}")
    
    def get_markets(self) -> List[Dict[str, Any]]:
        """
        Get simplified market list from CLOB.
        
        Returns:
            List of market dictionaries
        """
        try:
            result = self._client.get_simplified_markets()
            return result.get("data", []) if isinstance(result, dict) else result
        except Exception as e:
            logger.error(f"Failed to get markets: {e}")
            raise ClobAPIError(f"Failed to get markets: {e}")
    
    # -------------------------------------------------------------------------
    # Trading operations (authentication required)
    # -------------------------------------------------------------------------
    
    def _convert_order_type(self, order_type: OrderType) -> ClobOrderType:
        """Convert internal OrderType to CLOB OrderType."""
        mapping = {
            OrderType.GTC: ClobOrderType.GTC,
            OrderType.FOK: ClobOrderType.FOK,
            OrderType.IOC: ClobOrderType.GTC,  # IOC not directly supported
            OrderType.GTD: ClobOrderType.GTD,
        }
        return mapping.get(order_type, ClobOrderType.GTC)
    
    def place_market_order(
        self,
        token_id: str,
        side: str,
        amount: float,
        order_type: OrderType = OrderType.FOK,
    ) -> OrderResponse:
        """
        Place a market order (buy by dollar amount).
        
        Args:
            token_id: CLOB token ID
            side: "BUY" or "SELL"
            amount: Dollar amount to spend
            order_type: Order type (default: FOK for market orders)
            
        Returns:
            OrderResponse with execution details
        """
        self._require_auth()
        
        try:
            clob_side = BUY if side.upper() == "BUY" else SELL
            clob_order_type = self._convert_order_type(order_type)
            
            args = MarketOrderArgs(
                token_id=token_id,
                amount=amount,
                side=clob_side,
                order_type=clob_order_type,
            )
            
            # Create and sign order
            signed_order = self._client.create_market_order(args)
            
            # Submit order
            response = self._client.post_order(signed_order, clob_order_type)
            
            logger.info(
                f"Market order placed: {side} ${amount} of {token_id[:8]}... "
                f"Response: {response}"
            )
            
            return self._parse_order_response(response)
            
        except Exception as e:
            logger.error(f"Failed to place market order: {e}")
            raise ClobAPIError(f"Failed to place market order: {e}")
    
    def place_limit_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
        order_type: OrderType = OrderType.GTC,
    ) -> OrderResponse:
        """
        Place a limit order (buy shares at specified price).
        
        Args:
            token_id: CLOB token ID
            side: "BUY" or "SELL"
            price: Limit price (0.0 to 1.0)
            size: Number of shares
            order_type: Order type (default: GTC)
            
        Returns:
            OrderResponse with order details
        """
        self._require_auth()
        
        # Validate price
        if not 0 < price < 1:
            raise ClobAPIError(f"Invalid price: {price}. Must be between 0 and 1.")
        
        try:
            clob_side = BUY if side.upper() == "BUY" else SELL
            clob_order_type = self._convert_order_type(order_type)
            
            args = OrderArgs(
                token_id=token_id,
                price=price,
                size=size,
                side=clob_side,
            )
            
            # Create and sign order
            signed_order = self._client.create_order(args)
            
            # Submit order
            response = self._client.post_order(signed_order, clob_order_type)
            
            logger.info(
                f"Limit order placed: {side} {size} shares @ ${price} of {token_id[:8]}... "
                f"Response: {response}"
            )
            
            return self._parse_order_response(response)
            
        except Exception as e:
            logger.error(f"Failed to place limit order: {e}")
            raise ClobAPIError(f"Failed to place limit order: {e}")
    
    def place_order(self, order: Order) -> OrderResponse:
        """
        Place an order using internal Order model.
        
        Args:
            order: Order object with all parameters
            
        Returns:
            OrderResponse with execution details
        """
        if order.order_type in (OrderType.FOK, OrderType.IOC):
            # Market-style order
            return self.place_market_order(
                token_id=order.token_id,
                side=order.side.value,
                amount=order.notional_value,
                order_type=order.order_type,
            )
        else:
            # Limit order
            return self.place_limit_order(
                token_id=order.token_id,
                side=order.side.value,
                price=order.price,
                size=order.size,
                order_type=order.order_type,
            )
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an open order.
        
        Args:
            order_id: Order ID to cancel
            
        Returns:
            True if cancelled successfully
        """
        self._require_auth()
        
        try:
            result = self._client.cancel(order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False
    
    def cancel_all_orders(self) -> int:
        """
        Cancel all open orders.
        
        Returns:
            Number of orders cancelled
        """
        self._require_auth()
        
        try:
            result = self._client.cancel_all()
            count = len(result) if isinstance(result, list) else 1
            logger.info(f"Cancelled {count} orders")
            return count
        except Exception as e:
            logger.error(f"Failed to cancel all orders: {e}")
            raise ClobAPIError(f"Failed to cancel all orders: {e}")
    
    def get_open_orders(
        self,
        market: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get all open orders.
        
        Args:
            market: Optional market filter
            
        Returns:
            List of open order dictionaries
        """
        self._require_auth()
        
        try:
            params = OpenOrderParams(market=market) if market else OpenOrderParams()
            orders = self._client.get_orders(params)
            return orders if isinstance(orders, list) else []
        except Exception as e:
            logger.error(f"Failed to get open orders: {e}")
            raise ClobAPIError(f"Failed to get open orders: {e}")
    
    def get_trades(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get recent trades.
        
        Args:
            limit: Maximum trades to return
            
        Returns:
            List of trade dictionaries
        """
        self._require_auth()
        
        try:
            trades = self._client.get_trades()
            return trades[:limit] if isinstance(trades, list) else []
        except Exception as e:
            logger.error(f"Failed to get trades: {e}")
            raise ClobAPIError(f"Failed to get trades: {e}")
    
    def get_last_trade_price(self, token_id: str) -> Optional[float]:
        """
        Get last trade price for a token.
        
        Args:
            token_id: CLOB token ID
            
        Returns:
            Last trade price or None
        """
        self._require_auth()
        
        try:
            price = self._client.get_last_trade_price(token_id)
            return float(price) if price else None
        except Exception as e:
            logger.error(f"Failed to get last trade price: {e}")
            return None
    
    def _parse_order_response(self, response: Any) -> OrderResponse:
        """Parse API response into OrderResponse model."""
        from datetime import datetime
        
        if isinstance(response, dict):
            return OrderResponse(
                order_id=response.get("orderID", response.get("id", "unknown")),
                status=response.get("status", "OPEN"),
                filled_size=float(response.get("filledSize", 0)),
                average_price=float(response.get("avgPrice", 0)) if response.get("avgPrice") else None,
                message=response.get("message"),
            )
        else:
            # Handle object response
            return OrderResponse(
                order_id=getattr(response, 'orderID', getattr(response, 'id', 'unknown')),
                status=getattr(response, 'status', 'OPEN'),
                filled_size=float(getattr(response, 'filledSize', 0)),
                average_price=float(getattr(response, 'avgPrice', 0)) if getattr(response, 'avgPrice', None) else None,
            )


def create_clob_client(settings: Optional[Settings] = None) -> ClobClientWrapper:
    """
    Factory function to create a CLOB client.
    
    Args:
        settings: Optional configuration. Loads from environment if None.
        
    Returns:
        Configured ClobClientWrapper
    """
    return ClobClientWrapper(settings)
