"""
Base strategy class for Polymarket trading.

All trading strategies inherit from BaseStrategy, which provides:
- Common initialization and lifecycle management
- Risk checks before execution
- Logging and metrics
- Dry-run mode for testing
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.api.data_client import DataClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import Order, OrderResponse, Trade

logger = logging.getLogger(__name__)


class StrategyStatus(str, Enum):
    """Strategy lifecycle status."""
    INITIALIZED = "initialized"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class StrategyMetrics:
    """Metrics for strategy performance tracking."""
    
    start_time: Optional[datetime] = None
    total_scans: int = 0
    opportunities_found: int = 0
    trades_executed: int = 0
    trades_failed: int = 0
    total_pnl: float = 0.0
    total_fees: float = 0.0
    last_scan_time: Optional[datetime] = None
    last_trade_time: Optional[datetime] = None
    errors: List[str] = field(default_factory=list)
    
    def record_scan(self) -> None:
        """Record a market scan."""
        self.total_scans += 1
        self.last_scan_time = datetime.utcnow()
    
    def record_opportunity(self) -> None:
        """Record an opportunity found."""
        self.opportunities_found += 1
    
    def record_trade(self, pnl: float = 0.0, fee: float = 0.0) -> None:
        """Record a successful trade."""
        self.trades_executed += 1
        self.total_pnl += pnl
        self.total_fees += fee
        self.last_trade_time = datetime.utcnow()
    
    def record_failure(self, error: str) -> None:
        """Record a failed trade."""
        self.trades_failed += 1
        self.errors.append(f"{datetime.utcnow().isoformat()}: {error}")
        # Keep only last 100 errors
        if len(self.errors) > 100:
            self.errors = self.errors[-100:]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "runtime_seconds": (datetime.utcnow() - self.start_time).total_seconds() if self.start_time else 0,
            "total_scans": self.total_scans,
            "opportunities_found": self.opportunities_found,
            "trades_executed": self.trades_executed,
            "trades_failed": self.trades_failed,
            "success_rate": self.trades_executed / (self.trades_executed + self.trades_failed) if (self.trades_executed + self.trades_failed) > 0 else 0,
            "total_pnl": self.total_pnl,
            "total_fees": self.total_fees,
            "net_pnl": self.total_pnl - self.total_fees,
            "last_scan_time": self.last_scan_time.isoformat() if self.last_scan_time else None,
            "last_trade_time": self.last_trade_time.isoformat() if self.last_trade_time else None,
            "recent_errors": self.errors[-10:],
        }


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Provides common functionality:
    - API client management
    - Risk checks
    - Lifecycle management (start/stop)
    - Metrics tracking
    - Dry-run mode
    
    Subclasses must implement:
    - scan_opportunities(): Find trading opportunities
    - execute_trade(): Execute a single trade
    
    Usage:
        class MyStrategy(BaseStrategy):
            def scan_opportunities(self):
                # Return list of opportunities
                pass
            
            def execute_trade(self, opportunity):
                # Execute the trade
                pass
        
        strategy = MyStrategy(settings)
        strategy.start()  # Runs until stopped
    """
    
    # Strategy name (override in subclass)
    name: str = "base"
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
        data_client: Optional[DataClient] = None,
        dry_run: bool = False,
    ):
        """
        Initialize the strategy.
        
        Args:
            settings: Configuration settings
            clob_client: CLOB API client (optional, will create if not provided)
            gamma_client: Gamma API client (optional)
            data_client: Data client (optional)
            dry_run: If True, log trades without executing
        """
        self.settings = settings or Settings()
        self.dry_run = dry_run
        
        # Initialize API clients
        self.clob = clob_client or ClobClientWrapper(self.settings)
        self.gamma = gamma_client or GammaClient(self.settings.gamma_host)
        self.data = data_client or DataClient(
            self.settings,
            clob_client=self.clob,
            gamma_client=self.gamma,
        )
        
        # State
        self._status = StrategyStatus.INITIALIZED
        self._should_stop = False
        self._metrics = StrategyMetrics()
        
        logger.info(f"Strategy '{self.name}' initialized (dry_run={dry_run})")
    
    @property
    def status(self) -> StrategyStatus:
        """Get current strategy status."""
        return self._status
    
    @property
    def metrics(self) -> StrategyMetrics:
        """Get strategy metrics."""
        return self._metrics
    
    @property
    def is_running(self) -> bool:
        """Check if strategy is currently running."""
        return self._status == StrategyStatus.RUNNING
    
    # -------------------------------------------------------------------------
    # Abstract methods (must be implemented by subclasses)
    # -------------------------------------------------------------------------
    
    @abstractmethod
    def scan_opportunities(self) -> List[Any]:
        """
        Scan markets for trading opportunities.
        
        Returns:
            List of opportunity objects (type depends on strategy)
        """
        pass
    
    @abstractmethod
    def execute_trade(self, opportunity: Any) -> Optional[OrderResponse]:
        """
        Execute a trade for the given opportunity.
        
        Args:
            opportunity: Opportunity object from scan_opportunities()
            
        Returns:
            OrderResponse if trade was executed, None otherwise
        """
        pass
    
    # -------------------------------------------------------------------------
    # Risk management
    # -------------------------------------------------------------------------
    
    def check_risk_limits(self, order: Order) -> bool:
        """
        Check if an order passes risk limits.
        
        Args:
            order: Order to check
            
        Returns:
            True if order is within risk limits
        """
        risk = self.settings.risk
        
        # Check position size
        if order.notional_value > risk.max_position_size:
            logger.warning(
                f"Order exceeds max position size: "
                f"${order.notional_value:.2f} > ${risk.max_position_size:.2f}"
            )
            return False
        
        # Check portfolio exposure
        try:
            positions = self.data.get_positions()
            total_exposure = sum(p.current_value for p in positions)
            
            if total_exposure + order.notional_value > risk.max_portfolio_exposure:
                logger.warning(
                    f"Order would exceed max portfolio exposure: "
                    f"${total_exposure + order.notional_value:.2f} > ${risk.max_portfolio_exposure:.2f}"
                )
                return False
        except Exception as e:
            logger.warning(f"Could not check portfolio exposure: {e}")
            # Continue with trade if we can't check
        
        # Check daily loss limit
        try:
            pnl = self.data.calculate_pnl()
            if pnl.get("net_pnl", 0) < -risk.daily_loss_limit:
                logger.warning(
                    f"Daily loss limit exceeded: "
                    f"${pnl.get('net_pnl', 0):.2f} < -${risk.daily_loss_limit:.2f}"
                )
                return False
        except Exception as e:
            logger.warning(f"Could not check daily loss limit: {e}")
        
        return True
    
    def check_daily_loss_limit(self) -> bool:
        """
        Check if daily loss limit has been hit.
        
        Returns:
            True if we can continue trading
        """
        try:
            pnl = self.data.calculate_pnl()
            net_pnl = pnl.get("net_pnl", 0)
            limit = self.settings.risk.daily_loss_limit
            
            if net_pnl < -limit:
                logger.warning(f"Daily loss limit reached: ${net_pnl:.2f}")
                return False
            
            return True
        except Exception:
            return True  # Continue if we can't check
    
    # -------------------------------------------------------------------------
    # Lifecycle management
    # -------------------------------------------------------------------------
    
    def start(self, poll_interval: Optional[float] = None) -> None:
        """
        Start the trading strategy.
        
        This runs in a loop, scanning for opportunities and executing trades
        until stop() is called.
        
        Args:
            poll_interval: Seconds between scans (default: from settings)
        """
        if self._status == StrategyStatus.RUNNING:
            logger.warning(f"Strategy '{self.name}' is already running")
            return
        
        # Authenticate if not in dry run mode
        if not self.dry_run:
            try:
                self.clob.authenticate()
            except Exception as e:
                logger.error(f"Authentication failed: {e}")
                self._status = StrategyStatus.ERROR
                raise
        
        self._status = StrategyStatus.RUNNING
        self._should_stop = False
        self._metrics.start_time = datetime.utcnow()
        
        # Get poll interval
        if poll_interval is None:
            poll_interval = self.settings.arbitrage.poll_interval
        
        logger.info(
            f"Starting strategy '{self.name}' "
            f"(poll_interval={poll_interval}s, dry_run={self.dry_run})"
        )
        
        try:
            self._run_loop(poll_interval)
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
        except Exception as e:
            logger.error(f"Strategy error: {e}")
            self._status = StrategyStatus.ERROR
            raise
        finally:
            self._status = StrategyStatus.STOPPED
            logger.info(f"Strategy '{self.name}' stopped")
    
    def _run_loop(self, poll_interval: float) -> None:
        """
        Main strategy loop.
        
        Args:
            poll_interval: Seconds between iterations
        """
        while not self._should_stop:
            try:
                # Check daily loss limit
                if not self.check_daily_loss_limit():
                    logger.warning("Daily loss limit reached, pausing strategy")
                    self._status = StrategyStatus.PAUSED
                    time.sleep(60)  # Wait a minute before checking again
                    continue
                
                # Scan for opportunities
                self._metrics.record_scan()
                opportunities = self.scan_opportunities()
                
                # Execute trades for each opportunity
                for opp in opportunities:
                    if self._should_stop:
                        break
                    
                    self._metrics.record_opportunity()
                    
                    try:
                        result = self.execute_trade(opp)
                        if result:
                            self._metrics.record_trade()
                    except Exception as e:
                        logger.error(f"Trade execution failed: {e}")
                        self._metrics.record_failure(str(e))
                
                # Wait before next scan
                time.sleep(poll_interval)
                
            except Exception as e:
                logger.error(f"Error in strategy loop: {e}")
                self._metrics.record_failure(str(e))
                time.sleep(poll_interval)
    
    def stop(self) -> None:
        """Stop the strategy gracefully."""
        logger.info(f"Stopping strategy '{self.name}'...")
        self._should_stop = True
    
    def pause(self) -> None:
        """Pause the strategy."""
        if self._status == StrategyStatus.RUNNING:
            self._status = StrategyStatus.PAUSED
            logger.info(f"Strategy '{self.name}' paused")
    
    def resume(self) -> None:
        """Resume a paused strategy."""
        if self._status == StrategyStatus.PAUSED:
            self._status = StrategyStatus.RUNNING
            logger.info(f"Strategy '{self.name}' resumed")
    
    # -------------------------------------------------------------------------
    # Single iteration (for testing)
    # -------------------------------------------------------------------------
    
    def run_once(self) -> List[Any]:
        """
        Run a single iteration of the strategy.
        
        Useful for testing and debugging.
        
        Returns:
            List of opportunities found
        """
        if not self.dry_run and not self.clob.is_authenticated:
            self.clob.authenticate()
        
        self._metrics.record_scan()
        opportunities = self.scan_opportunities()
        
        for opp in opportunities:
            self._metrics.record_opportunity()
            
            try:
                result = self.execute_trade(opp)
                if result:
                    self._metrics.record_trade()
            except Exception as e:
                logger.error(f"Trade execution failed: {e}")
                self._metrics.record_failure(str(e))
        
        return opportunities
    
    # -------------------------------------------------------------------------
    # Status and metrics
    # -------------------------------------------------------------------------
    
    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive strategy status."""
        return {
            "name": self.name,
            "status": self._status.value,
            "dry_run": self.dry_run,
            "metrics": self._metrics.to_dict(),
        }
    
    def reset_metrics(self) -> None:
        """Reset strategy metrics."""
        self._metrics = StrategyMetrics()
        logger.info(f"Metrics reset for strategy '{self.name}'")
