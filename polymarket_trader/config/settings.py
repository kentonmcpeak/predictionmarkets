"""
Configuration management for Polymarket Trader.

Loads settings from environment variables and .env file with validation.
"""

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ArbitrageSettings(BaseSettings):
    """Settings for the arbitrage strategy."""
    
    model_config = SettingsConfigDict(env_prefix="ARBITRAGE_")
    
    poll_interval: float = Field(
        default=2.0,
        ge=0.5,
        le=60.0,
        description="Seconds between market scans"
    )
    min_profit: float = Field(
        default=0.01,
        ge=0.001,
        le=0.1,
        description="Minimum profit per dollar to execute (e.g., 0.01 = 1%)"
    )
    max_position: float = Field(
        default=100.0,
        ge=1.0,
        description="Maximum position size per arbitrage opportunity"
    )


class StatArbSettings(BaseSettings):
    """Settings for the statistical arbitrage strategy."""
    
    model_config = SettingsConfigDict(env_prefix="STAT_ARB_")
    
    zscore_entry: float = Field(
        default=2.0,
        ge=1.0,
        le=5.0,
        description="Z-score threshold to enter a trade"
    )
    zscore_exit: float = Field(
        default=0.5,
        ge=0.0,
        le=2.0,
        description="Z-score threshold to exit a trade"
    )
    lookback_days: int = Field(
        default=30,
        ge=7,
        le=365,
        description="Days of historical data for analysis"
    )


class AIModelSettings(BaseSettings):
    """Settings for the AI model strategy."""
    
    model_config = SettingsConfigDict(env_prefix="AI_MODEL_")
    
    min_edge: float = Field(
        default=0.10,
        ge=0.01,
        le=0.5,
        description="Minimum edge (model_prob - market_price) to trade"
    )
    retrain_days: int = Field(
        default=7,
        ge=1,
        le=30,
        description="Days between model retraining"
    )


class MarketMakerSettings(BaseSettings):
    """Settings for the market maker strategy."""
    
    model_config = SettingsConfigDict(env_prefix="MM_")
    
    spread_target: float = Field(
        default=0.02,
        ge=0.005,
        le=0.1,
        description="Target bid-ask spread (e.g., 0.02 = 2%)"
    )
    max_position: float = Field(
        default=500.0,
        ge=10.0,
        description="Maximum position size per market"
    )


class CopyTradingSettings(BaseSettings):
    """Settings for the copy trading strategy."""
    
    model_config = SettingsConfigDict(env_prefix="COPY_TRADE_")
    
    multiplier: float = Field(
        default=1.0,
        ge=0.1,
        le=10.0,
        description="Position size multiplier relative to copied trader"
    )
    max_position: float = Field(
        default=100.0,
        ge=1.0,
        description="Maximum position size per copied trade"
    )


class RiskSettings(BaseSettings):
    """Risk management settings."""
    
    max_position_size: float = Field(
        default=100.0,
        ge=1.0,
        description="Maximum position size per market in dollars"
    )
    max_portfolio_exposure: float = Field(
        default=1000.0,
        ge=10.0,
        description="Maximum total portfolio exposure in dollars"
    )
    daily_loss_limit: float = Field(
        default=50.0,
        ge=0.0,
        description="Daily loss limit - halt trading if exceeded"
    )
    stop_loss_pct: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Stop loss percentage (0.0 to 1.0)"
    )


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        alias="LOG_LEVEL"
    )
    log_file: Optional[Path] = Field(
        default=None,
        alias="LOG_FILE"
    )
    enable_trade_log: bool = Field(
        default=True,
        alias="ENABLE_TRADE_LOG"
    )
    trade_log_file: Path = Field(
        default=Path("logs/trades.csv"),
        alias="TRADE_LOG_FILE"
    )
    
    model_config = SettingsConfigDict(populate_by_name=True)


class Settings(BaseSettings):
    """
    Main configuration for Polymarket Trader.
    
    Loads from environment variables and .env file.
    
    Usage:
        settings = Settings()
        print(settings.clob_host)
        print(settings.arbitrage.poll_interval)
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Wallet configuration
    private_key: SecretStr = Field(
        description="Polygon wallet private key (without 0x prefix)"
    )
    funder_address: Optional[str] = Field(
        default=None,
        description="Funder/proxy wallet address"
    )
    signature_type: Literal[0, 1, 2] = Field(
        default=0,
        description="0=EOA, 1=Email/Magic, 2=Browser proxy"
    )
    
    # API configuration
    clob_host: str = Field(
        default="https://clob.polymarket.com",
        description="CLOB API endpoint"
    )
    gamma_host: str = Field(
        default="https://gamma-api.polymarket.com",
        description="Gamma API endpoint"
    )
    chain_id: int = Field(
        default=137,
        description="Polygon chain ID (137=mainnet, 80001=testnet)"
    )
    
    # Strategy settings (loaded from nested env vars)
    arbitrage: ArbitrageSettings = Field(default_factory=ArbitrageSettings)
    stat_arb: StatArbSettings = Field(default_factory=StatArbSettings)
    ai_model: AIModelSettings = Field(default_factory=AIModelSettings)
    market_maker: MarketMakerSettings = Field(default_factory=MarketMakerSettings)
    copy_trading: CopyTradingSettings = Field(default_factory=CopyTradingSettings)
    
    # Risk and logging
    risk: RiskSettings = Field(default_factory=RiskSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    
    # Optional: External data sources
    twitter_bearer_token: Optional[SecretStr] = Field(default=None)
    news_api_key: Optional[SecretStr] = Field(default=None)
    openai_api_key: Optional[SecretStr] = Field(default=None)
    
    @field_validator("private_key", mode="before")
    @classmethod
    def validate_private_key(cls, v: str) -> str:
        """Remove 0x prefix if present."""
        if isinstance(v, str) and v.startswith("0x"):
            return v[2:]
        return v
    
    @field_validator("funder_address", mode="before")
    @classmethod
    def validate_funder_address(cls, v: Optional[str]) -> Optional[str]:
        """Validate Ethereum address format."""
        if v is None or v == "":
            return None
        if not v.startswith("0x") or len(v) != 42:
            raise ValueError("Invalid Ethereum address format")
        return v
    
    def get_private_key(self) -> str:
        """Get the private key as a string (use carefully)."""
        return self.private_key.get_secret_value()
    
    @property
    def is_testnet(self) -> bool:
        """Check if configured for testnet."""
        return self.chain_id != 137


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """
    Load settings from environment and optional .env file.
    
    Args:
        env_file: Optional path to .env file
        
    Returns:
        Configured Settings instance
    """
    if env_file:
        return Settings(_env_file=env_file)
    return Settings()
