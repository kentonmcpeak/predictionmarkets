"""
Pydantic data models for Polymarket trading.

These models provide type safety and validation for all data
structures used throughout the trading system.
"""

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, computed_field, field_validator


class OrderSide(str, Enum):
    """Order side enum."""
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Order type enum."""
    GTC = "GTC"  # Good Till Cancelled
    FOK = "FOK"  # Fill Or Kill
    IOC = "IOC"  # Immediate Or Cancel
    GTD = "GTD"  # Good Till Date


class MarketStatus(str, Enum):
    """Market status enum."""
    ACTIVE = "active"
    CLOSED = "closed"
    RESOLVED = "resolved"


class Outcome(BaseModel):
    """Represents a single outcome in a market."""
    
    name: str = Field(description="Outcome name (e.g., 'Yes', 'No', 'Trump')")
    token_id: str = Field(description="CLOB token ID for this outcome")
    price: float = Field(ge=0.0, le=1.0, description="Current price (probability)")
    
    @field_validator("price", mode="before")
    @classmethod
    def parse_price(cls, v: Any) -> float:
        """Parse price from various formats."""
        if isinstance(v, str):
            return float(v)
        return float(v)


class OrderBookLevel(BaseModel):
    """Single level in an order book."""
    
    price: float = Field(ge=0.0, le=1.0)
    size: float = Field(ge=0.0)


class OrderBook(BaseModel):
    """Order book for a market outcome."""
    
    token_id: str
    bids: List[OrderBookLevel] = Field(default_factory=list)
    asks: List[OrderBookLevel] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @computed_field
    @property
    def best_bid(self) -> Optional[float]:
        """Get best bid price."""
        if self.bids:
            return max(b.price for b in self.bids)
        return None
    
    @computed_field
    @property
    def best_ask(self) -> Optional[float]:
        """Get best ask price."""
        if self.asks:
            return min(a.price for a in self.asks)
        return None
    
    @computed_field
    @property
    def midpoint(self) -> Optional[float]:
        """Get midpoint price."""
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None
    
    @computed_field
    @property
    def spread(self) -> Optional[float]:
        """Get bid-ask spread."""
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None


class Market(BaseModel):
    """
    Represents a Polymarket prediction market.
    
    A market is a single binary question with YES/NO outcomes,
    or a multi-outcome market with multiple possible results.
    """
    
    id: str = Field(description="Unique market identifier")
    question: str = Field(description="Market question text")
    description: Optional[str] = Field(default=None)
    condition_id: str = Field(description="Condition ID for the market")
    slug: str = Field(description="URL slug")
    
    outcomes: List[str] = Field(
        default_factory=lambda: ["Yes", "No"],
        description="List of outcome names"
    )
    outcome_prices: List[float] = Field(
        default_factory=list,
        description="Current prices for each outcome"
    )
    
    # Token IDs for trading
    clob_token_ids: List[str] = Field(
        default_factory=list,
        description="CLOB token IDs for each outcome"
    )
    
    # Market metadata
    volume: float = Field(default=0.0, ge=0.0, description="Total trading volume")
    liquidity: float = Field(default=0.0, ge=0.0, description="Current liquidity")
    
    start_date: Optional[datetime] = Field(default=None)
    end_date: Optional[datetime] = Field(default=None)
    
    category: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    
    status: MarketStatus = Field(default=MarketStatus.ACTIVE)
    
    # Resolution
    resolved: bool = Field(default=False)
    winning_outcome: Optional[str] = Field(default=None)
    
    @computed_field
    @property
    def is_binary(self) -> bool:
        """Check if this is a simple YES/NO market."""
        return len(self.outcomes) == 2 and set(self.outcomes) == {"Yes", "No"}
    
    @computed_field
    @property
    def yes_price(self) -> Optional[float]:
        """Get YES outcome price for binary markets."""
        if self.is_binary and len(self.outcome_prices) >= 1:
            # Usually first outcome is YES
            yes_idx = self.outcomes.index("Yes") if "Yes" in self.outcomes else 0
            return self.outcome_prices[yes_idx]
        return None
    
    @computed_field
    @property
    def no_price(self) -> Optional[float]:
        """Get NO outcome price for binary markets."""
        if self.is_binary and len(self.outcome_prices) >= 2:
            no_idx = self.outcomes.index("No") if "No" in self.outcomes else 1
            return self.outcome_prices[no_idx]
        return None
    
    @computed_field
    @property
    def yes_token_id(self) -> Optional[str]:
        """Get YES token ID for binary markets."""
        if self.is_binary and len(self.clob_token_ids) >= 1:
            yes_idx = self.outcomes.index("Yes") if "Yes" in self.outcomes else 0
            return self.clob_token_ids[yes_idx]
        return None
    
    @computed_field
    @property
    def no_token_id(self) -> Optional[str]:
        """Get NO token ID for binary markets."""
        if self.is_binary and len(self.clob_token_ids) >= 2:
            no_idx = self.outcomes.index("No") if "No" in self.outcomes else 1
            return self.clob_token_ids[no_idx]
        return None
    
    @computed_field
    @property
    def total_outcome_price(self) -> float:
        """Sum of all outcome prices (should be ~1.0 in efficient market)."""
        return sum(self.outcome_prices)
    
    def get_outcome_price(self, outcome_name: str) -> Optional[float]:
        """Get price for a specific outcome."""
        if outcome_name in self.outcomes:
            idx = self.outcomes.index(outcome_name)
            if idx < len(self.outcome_prices):
                return self.outcome_prices[idx]
        return None
    
    def get_token_id(self, outcome_name: str) -> Optional[str]:
        """Get token ID for a specific outcome."""
        if outcome_name in self.outcomes:
            idx = self.outcomes.index(outcome_name)
            if idx < len(self.clob_token_ids):
                return self.clob_token_ids[idx]
        return None


class Event(BaseModel):
    """
    Represents a Polymarket event containing one or more markets.
    
    Examples:
    - Single market event: "Will Bitcoin hit $100k by Dec 2024?"
    - Multi-market event: "Who will win the 2024 US Election?"
        - Market 1: Trump wins?
        - Market 2: Biden wins?
        - Market 3: Other wins?
    """
    
    id: str = Field(description="Event identifier")
    title: str = Field(description="Event title/question")
    description: Optional[str] = Field(default=None)
    slug: str = Field(description="URL slug")
    
    markets: List[Market] = Field(default_factory=list)
    
    start_date: Optional[datetime] = Field(default=None)
    end_date: Optional[datetime] = Field(default=None)
    
    category: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    
    total_volume: float = Field(default=0.0)
    total_liquidity: float = Field(default=0.0)
    
    @computed_field
    @property
    def is_single_market(self) -> bool:
        """Check if this event has only one market."""
        return len(self.markets) == 1
    
    @computed_field
    @property
    def is_multi_market(self) -> bool:
        """Check if this event has multiple related markets."""
        return len(self.markets) > 1


class Order(BaseModel):
    """Represents a trading order."""
    
    token_id: str = Field(description="Token ID to trade")
    side: OrderSide = Field(description="BUY or SELL")
    price: float = Field(ge=0.0, le=1.0, description="Limit price")
    size: float = Field(gt=0.0, description="Order size in shares")
    order_type: OrderType = Field(default=OrderType.GTC)
    
    # Optional fields set after order creation
    order_id: Optional[str] = Field(default=None)
    created_at: Optional[datetime] = Field(default=None)
    
    @computed_field
    @property
    def notional_value(self) -> float:
        """Calculate order value in dollars."""
        return self.price * self.size


class OrderResponse(BaseModel):
    """Response from placing an order."""
    
    order_id: str
    status: Literal["OPEN", "FILLED", "PARTIAL", "CANCELLED", "REJECTED"]
    filled_size: float = Field(default=0.0)
    average_price: Optional[float] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    message: Optional[str] = Field(default=None)


class Trade(BaseModel):
    """Represents an executed trade."""
    
    trade_id: str
    order_id: str
    token_id: str
    market_id: Optional[str] = Field(default=None)
    
    side: OrderSide
    price: float = Field(ge=0.0, le=1.0)
    size: float = Field(gt=0.0)
    
    fee: float = Field(default=0.0, ge=0.0)
    timestamp: datetime
    
    @computed_field
    @property
    def notional_value(self) -> float:
        """Trade value in dollars."""
        return self.price * self.size
    
    @computed_field
    @property
    def net_value(self) -> float:
        """Trade value minus fees."""
        return self.notional_value - self.fee


class Position(BaseModel):
    """Represents a current position in a market."""
    
    token_id: str
    market_id: Optional[str] = Field(default=None)
    market_question: Optional[str] = Field(default=None)
    outcome: Optional[str] = Field(default=None)
    
    size: float = Field(description="Position size in shares")
    avg_entry_price: float = Field(ge=0.0, le=1.0)
    current_price: float = Field(ge=0.0, le=1.0)
    
    @computed_field
    @property
    def cost_basis(self) -> float:
        """Total cost to acquire position."""
        return abs(self.size) * self.avg_entry_price
    
    @computed_field
    @property
    def current_value(self) -> float:
        """Current position value."""
        return abs(self.size) * self.current_price
    
    @computed_field
    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss."""
        if self.size >= 0:  # Long position
            return (self.current_price - self.avg_entry_price) * self.size
        else:  # Short position (if applicable)
            return (self.avg_entry_price - self.current_price) * abs(self.size)
    
    @computed_field
    @property
    def unrealized_pnl_pct(self) -> float:
        """Unrealized PnL as percentage."""
        if self.cost_basis == 0:
            return 0.0
        return self.unrealized_pnl / self.cost_basis


class ArbitrageOpportunity(BaseModel):
    """Represents a detected arbitrage opportunity."""
    
    market: Market
    
    # Prices for each outcome
    outcome_prices: Dict[str, float] = Field(
        description="Best ask price for each outcome"
    )
    
    # Calculated values
    total_cost: float = Field(
        description="Total cost to buy all outcomes"
    )
    guaranteed_payout: float = Field(
        default=1.0,
        description="Guaranteed payout (always $1 per complete set)"
    )
    
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Liquidity info
    max_size: float = Field(
        default=0.0,
        description="Maximum size based on liquidity"
    )
    
    @computed_field
    @property
    def profit_per_dollar(self) -> float:
        """Profit per dollar invested."""
        return self.guaranteed_payout - self.total_cost
    
    @computed_field
    @property
    def profit_percentage(self) -> float:
        """Profit as percentage of investment."""
        if self.total_cost == 0:
            return 0.0
        return (self.profit_per_dollar / self.total_cost) * 100
    
    @computed_field
    @property
    def is_profitable(self) -> bool:
        """Check if this opportunity is profitable."""
        return self.total_cost < self.guaranteed_payout
    
    @computed_field
    @property
    def max_profit(self) -> float:
        """Maximum profit based on available liquidity."""
        return self.profit_per_dollar * self.max_size


class PairTrade(BaseModel):
    """Represents a statistical arbitrage pair trade."""
    
    market_a: Market = Field(description="Long market")
    market_b: Market = Field(description="Short market")
    
    spread: float = Field(description="Current spread between markets")
    zscore: float = Field(description="Z-score of current spread")
    
    correlation: float = Field(
        ge=-1.0, le=1.0,
        description="Historical correlation"
    )
    
    entry_zscore: float = Field(description="Z-score at entry")
    entry_timestamp: Optional[datetime] = Field(default=None)
    
    position_size: float = Field(default=0.0)
    
    @computed_field
    @property
    def spread_pct(self) -> float:
        """Spread as percentage."""
        return abs(self.spread) * 100


class TraderProfile(BaseModel):
    """Profile of a trader for copy trading analysis."""
    
    address: str = Field(description="Wallet address")
    
    # Performance metrics
    total_trades: int = Field(default=0)
    win_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    total_pnl: float = Field(default=0.0)
    avg_position_size: float = Field(default=0.0)
    
    # Activity
    active_positions: int = Field(default=0)
    last_trade_date: Optional[datetime] = Field(default=None)
    
    # Risk metrics
    max_drawdown: float = Field(default=0.0)
    sharpe_ratio: Optional[float] = Field(default=None)
    
    # Preferred markets
    preferred_categories: List[str] = Field(default_factory=list)


class StrategySignal(BaseModel):
    """Trading signal generated by a strategy."""
    
    strategy_name: str
    market: Market
    
    action: Literal["BUY", "SELL", "HOLD"]
    outcome: str = Field(description="Which outcome to trade")
    
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Signal confidence"
    )
    
    suggested_size: Optional[float] = Field(default=None)
    suggested_price: Optional[float] = Field(default=None)
    
    reason: str = Field(description="Human-readable reason for signal")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # For AI models
    model_probability: Optional[float] = Field(default=None)
    edge: Optional[float] = Field(default=None)
