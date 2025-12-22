"""Tests for data models."""

import pytest
from datetime import datetime

from polymarket_trader.models import (
    Market,
    Event,
    Order,
    OrderSide,
    OrderType,
    Position,
    Trade,
    ArbitrageOpportunity,
    OrderBook,
    OrderBookLevel,
)


class TestMarket:
    """Tests for Market model."""
    
    def test_binary_market(self):
        """Test binary market detection."""
        market = Market(
            id="test-123",
            question="Will X happen?",
            condition_id="cond-123",
            slug="will-x-happen",
            outcomes=["Yes", "No"],
            outcome_prices=[0.45, 0.55],
            clob_token_ids=["token-yes", "token-no"],
        )
        
        assert market.is_binary is True
        assert market.yes_price == 0.45
        assert market.no_price == 0.55
        assert market.yes_token_id == "token-yes"
        assert market.no_token_id == "token-no"
    
    def test_multi_outcome_market(self):
        """Test multi-outcome market."""
        market = Market(
            id="test-456",
            question="Who wins?",
            condition_id="cond-456",
            slug="who-wins",
            outcomes=["Alice", "Bob", "Charlie"],
            outcome_prices=[0.30, 0.45, 0.25],
            clob_token_ids=["token-a", "token-b", "token-c"],
        )
        
        assert market.is_binary is False
        assert market.total_outcome_price == 1.0
        assert market.get_outcome_price("Alice") == 0.30
        assert market.get_token_id("Bob") == "token-b"
    
    def test_total_outcome_price(self):
        """Test total outcome price calculation."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
            outcome_prices=[0.48, 0.49],
        )
        
        assert market.total_outcome_price == 0.97


class TestOrder:
    """Tests for Order model."""
    
    def test_order_creation(self):
        """Test order creation and computed fields."""
        order = Order(
            token_id="token-123",
            side=OrderSide.BUY,
            price=0.50,
            size=100.0,
            order_type=OrderType.GTC,
        )
        
        assert order.token_id == "token-123"
        assert order.side == OrderSide.BUY
        assert order.notional_value == 50.0  # 0.50 * 100
    
    def test_order_validation(self):
        """Test order price validation."""
        with pytest.raises(ValueError):
            Order(
                token_id="token",
                side=OrderSide.BUY,
                price=1.5,  # Invalid: > 1
                size=10,
            )


class TestPosition:
    """Tests for Position model."""
    
    def test_long_position_profit(self):
        """Test PnL calculation for profitable long."""
        position = Position(
            token_id="token-123",
            size=100.0,
            avg_entry_price=0.40,
            current_price=0.60,
        )
        
        assert position.cost_basis == pytest.approx(40.0)
        assert position.current_value == pytest.approx(60.0)
        assert position.unrealized_pnl == pytest.approx(20.0)
        assert position.unrealized_pnl_pct == pytest.approx(0.5)  # 50%
    
    def test_long_position_loss(self):
        """Test PnL calculation for losing long."""
        position = Position(
            token_id="token-123",
            size=100.0,
            avg_entry_price=0.60,
            current_price=0.40,
        )
        
        assert position.unrealized_pnl == pytest.approx(-20.0)
        assert position.unrealized_pnl_pct == pytest.approx(-0.333, rel=0.01)


class TestOrderBook:
    """Tests for OrderBook model."""
    
    def test_orderbook_calculations(self):
        """Test orderbook computed properties."""
        book = OrderBook(
            token_id="token-123",
            bids=[
                OrderBookLevel(price=0.48, size=100),
                OrderBookLevel(price=0.47, size=200),
            ],
            asks=[
                OrderBookLevel(price=0.52, size=100),
                OrderBookLevel(price=0.53, size=200),
            ],
        )
        
        assert book.best_bid == 0.48
        assert book.best_ask == 0.52
        assert book.midpoint == pytest.approx(0.50)
        assert book.spread == pytest.approx(0.04)
    
    def test_empty_orderbook(self):
        """Test empty orderbook."""
        book = OrderBook(token_id="token-123")
        
        assert book.best_bid is None
        assert book.best_ask is None
        assert book.midpoint is None


class TestArbitrageOpportunity:
    """Tests for ArbitrageOpportunity model."""
    
    def test_profitable_opportunity(self):
        """Test profitable arbitrage detection."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
            outcomes=["Yes", "No"],
            outcome_prices=[0.48, 0.49],
            clob_token_ids=["yes", "no"],
        )
        
        opp = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.48, "No": 0.49},
            total_cost=0.97,
            max_size=100.0,
        )
        
        assert opp.is_profitable is True
        assert opp.profit_per_dollar == pytest.approx(0.03)
        assert opp.profit_percentage == pytest.approx(3.09, rel=0.01)
        assert opp.max_profit == pytest.approx(3.0)
    
    def test_unprofitable_opportunity(self):
        """Test unprofitable arbitrage detection."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
        )
        
        opp = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.52, "No": 0.51},
            total_cost=1.03,
            max_size=100.0,
        )
        
        assert opp.is_profitable is False
        assert opp.profit_per_dollar == pytest.approx(-0.03)


class TestTrade:
    """Tests for Trade model."""
    
    def test_trade_value(self):
        """Test trade value calculations."""
        trade = Trade(
            trade_id="trade-123",
            order_id="order-456",
            token_id="token-789",
            side=OrderSide.BUY,
            price=0.50,
            size=100.0,
            fee=0.50,
            timestamp=datetime.utcnow(),
        )
        
        assert trade.notional_value == 50.0
        assert trade.net_value == 49.5
