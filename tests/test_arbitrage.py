"""Tests for arbitrage strategy."""

import pytest
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

from polymarket_trader.strategies.arbitrage import ArbitrageStrategy
from polymarket_trader.models import (
    Market,
    ArbitrageOpportunity,
    OrderBook,
    OrderBookLevel,
)


class TestArbitrageStrategy:
    """Tests for ArbitrageStrategy."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Mock()
        settings.gamma_host = "https://gamma-api.polymarket.com"
        settings.clob_host = "https://clob.polymarket.com"
        settings.chain_id = 137
        settings.arbitrage.poll_interval = 2.0
        settings.arbitrage.min_profit = 0.01
        settings.arbitrage.max_position = 100.0
        settings.risk.max_position_size = 100.0
        settings.risk.max_portfolio_exposure = 1000.0
        settings.risk.daily_loss_limit = 50.0
        return settings
    
    @pytest.fixture
    def mock_gamma_client(self):
        """Create mock Gamma client."""
        return Mock()
    
    @pytest.fixture
    def mock_clob_client(self):
        """Create mock CLOB client."""
        client = Mock()
        client.is_authenticated = False
        return client
    
    @pytest.fixture
    def strategy(self, mock_settings, mock_gamma_client, mock_clob_client):
        """Create strategy with mocked dependencies."""
        return ArbitrageStrategy(
            settings=mock_settings,
            gamma_client=mock_gamma_client,
            clob_client=mock_clob_client,
            dry_run=True,
        )
    
    def test_initialization(self, strategy, mock_settings):
        """Test strategy initialization."""
        assert strategy.name == "arbitrage"
        assert strategy.dry_run is True
        assert strategy.min_profit == mock_settings.arbitrage.min_profit
        assert strategy.max_position == mock_settings.arbitrage.max_position
    
    def test_check_market_profitable(self, strategy, mock_clob_client):
        """Test detecting profitable arbitrage opportunity."""
        # Create test market
        market = Market(
            id="test-market",
            question="Will X happen?",
            condition_id="cond-123",
            slug="will-x-happen",
            outcomes=["Yes", "No"],
            outcome_prices=[0.48, 0.49],
            clob_token_ids=["token-yes", "token-no"],
            volume=10000,
            liquidity=5000,
        )
        
        # Mock orderbook responses
        mock_clob_client.get_orderbooks.return_value = {
            "token-yes": OrderBook(
                token_id="token-yes",
                asks=[OrderBookLevel(price=0.48, size=100)],
            ),
            "token-no": OrderBook(
                token_id="token-no",
                asks=[OrderBookLevel(price=0.49, size=100)],
            ),
        }
        
        # Check market
        opportunity = strategy._check_market(market)
        
        assert opportunity is not None
        assert opportunity.is_profitable is True
        assert opportunity.total_cost == pytest.approx(0.97)
        assert opportunity.profit_per_dollar == pytest.approx(0.03)
    
    def test_check_market_not_profitable(self, strategy, mock_clob_client):
        """Test market with no arbitrage opportunity."""
        market = Market(
            id="test-market",
            question="Test?",
            condition_id="cond",
            slug="test",
            outcomes=["Yes", "No"],
            clob_token_ids=["token-yes", "token-no"],
        )
        
        # Prices sum to > $1
        mock_clob_client.get_orderbooks.return_value = {
            "token-yes": OrderBook(
                token_id="token-yes",
                asks=[OrderBookLevel(price=0.55, size=100)],
            ),
            "token-no": OrderBook(
                token_id="token-no",
                asks=[OrderBookLevel(price=0.50, size=100)],
            ),
        }
        
        opportunity = strategy._check_market(market)
        
        assert opportunity is not None
        assert opportunity.is_profitable is False
        assert opportunity.total_cost == pytest.approx(1.05)
    
    def test_scan_opportunities(self, strategy, mock_gamma_client, mock_clob_client):
        """Test scanning for opportunities."""
        # Mock market list
        mock_gamma_client.get_markets.return_value = [
            Market(
                id="market-1",
                question="Market 1?",
                condition_id="cond-1",
                slug="market-1",
                outcomes=["Yes", "No"],
                clob_token_ids=["m1-yes", "m1-no"],
                volume=10000,
                liquidity=5000,
            ),
        ]
        
        # Mock profitable orderbook
        mock_clob_client.get_orderbooks.return_value = {
            "m1-yes": OrderBook(
                token_id="m1-yes",
                asks=[OrderBookLevel(price=0.48, size=100)],
            ),
            "m1-no": OrderBook(
                token_id="m1-no",
                asks=[OrderBookLevel(price=0.49, size=100)],
            ),
        }
        
        opportunities = strategy.scan_opportunities()
        
        assert len(opportunities) == 1
        assert opportunities[0].is_profitable
        assert opportunities[0].profit_percentage > 0
    
    def test_execute_trade_dry_run(self, strategy):
        """Test trade execution in dry run mode."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
            outcomes=["Yes", "No"],
            clob_token_ids=["yes", "no"],
        )
        
        opportunity = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.48, "No": 0.49},
            total_cost=0.97,
            max_size=50.0,
        )
        
        response = strategy.execute_trade(opportunity)
        
        assert response is not None
        assert response.status == "FILLED"
        assert "dry_run" in response.order_id.lower()
    
    def test_skip_small_opportunities(self, strategy):
        """Test skipping opportunities that are too small."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
            outcomes=["Yes", "No"],
            clob_token_ids=["yes", "no"],
        )
        
        # Very small max size
        opportunity = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.48, "No": 0.49},
            total_cost=0.97,
            max_size=0.5,  # Less than 1
        )
        
        response = strategy.execute_trade(opportunity)
        
        assert response is None


class TestArbitrageCalculations:
    """Tests for arbitrage profit calculations."""
    
    def test_profit_per_dollar(self):
        """Test profit calculation."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
        )
        
        # Cost 97 cents, payout $1
        opp = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.48, "No": 0.49},
            total_cost=0.97,
            max_size=100,
        )
        
        assert opp.profit_per_dollar == pytest.approx(0.03)
        assert opp.profit_percentage == pytest.approx(3.09, rel=0.01)
    
    def test_max_profit(self):
        """Test max profit calculation."""
        market = Market(
            id="test",
            question="Test?",
            condition_id="cond",
            slug="test",
        )
        
        opp = ArbitrageOpportunity(
            market=market,
            outcome_prices={"Yes": 0.48, "No": 0.49},
            total_cost=0.97,
            max_size=100,
        )
        
        # Max profit = profit_per_dollar * max_size = 0.03 * 100 = $3
        assert opp.max_profit == pytest.approx(3.0)
