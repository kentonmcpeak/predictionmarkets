"""Tests for configuration settings."""

import os
import pytest
from pathlib import Path

from polymarket_trader.config.settings import (
    Settings,
    ArbitrageSettings,
    StatArbSettings,
    RiskSettings,
)


class TestArbitrageSettings:
    """Tests for ArbitrageSettings."""
    
    def test_defaults(self):
        """Test default values."""
        settings = ArbitrageSettings()
        
        assert settings.poll_interval == 2.0
        assert settings.min_profit == 0.01
        assert settings.max_position == 100.0
    
    def test_validation(self):
        """Test validation constraints."""
        # Valid settings
        settings = ArbitrageSettings(
            poll_interval=1.0,
            min_profit=0.05,
            max_position=500.0,
        )
        assert settings.poll_interval == 1.0
        
        # Invalid poll_interval (too low)
        with pytest.raises(ValueError):
            ArbitrageSettings(poll_interval=0.1)


class TestStatArbSettings:
    """Tests for StatArbSettings."""
    
    def test_defaults(self):
        """Test default values."""
        settings = StatArbSettings()
        
        assert settings.zscore_entry == 2.0
        assert settings.zscore_exit == 0.5
        assert settings.lookback_days == 30


class TestRiskSettings:
    """Tests for RiskSettings."""
    
    def test_defaults(self):
        """Test default risk limits."""
        settings = RiskSettings()
        
        assert settings.max_position_size == 100.0
        assert settings.max_portfolio_exposure == 1000.0
        assert settings.daily_loss_limit == 50.0
        assert settings.stop_loss_pct == 0.20


class TestSettings:
    """Tests for main Settings class."""
    
    def test_private_key_validation(self):
        """Test private key format validation."""
        # With 0x prefix
        os.environ["PRIVATE_KEY"] = "0x1234567890abcdef"
        settings = Settings()
        assert settings.get_private_key() == "1234567890abcdef"
        
        # Clean up
        del os.environ["PRIVATE_KEY"]
    
    def test_funder_address_validation(self):
        """Test funder address validation."""
        os.environ["PRIVATE_KEY"] = "testkey"
        
        # Valid address
        os.environ["FUNDER_ADDRESS"] = "0x" + "a" * 40
        settings = Settings()
        assert settings.funder_address == "0x" + "a" * 40
        
        # Empty address should be None
        os.environ["FUNDER_ADDRESS"] = ""
        settings = Settings()
        assert settings.funder_address is None
        
        # Clean up
        del os.environ["PRIVATE_KEY"]
        if "FUNDER_ADDRESS" in os.environ:
            del os.environ["FUNDER_ADDRESS"]
    
    def test_is_testnet(self):
        """Test testnet detection."""
        os.environ["PRIVATE_KEY"] = "testkey"
        
        # Mainnet (default)
        settings = Settings()
        assert settings.is_testnet is False
        
        # Testnet
        os.environ["CHAIN_ID"] = "80001"
        settings = Settings()
        assert settings.is_testnet is True
        
        # Clean up
        del os.environ["PRIVATE_KEY"]
        del os.environ["CHAIN_ID"]
    
    def test_nested_settings(self):
        """Test nested settings are properly initialized."""
        os.environ["PRIVATE_KEY"] = "testkey"
        
        settings = Settings()
        
        # Check nested settings exist
        assert isinstance(settings.arbitrage, ArbitrageSettings)
        assert isinstance(settings.stat_arb, StatArbSettings)
        assert isinstance(settings.risk, RiskSettings)
        
        # Clean up
        del os.environ["PRIVATE_KEY"]
