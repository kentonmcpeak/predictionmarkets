"""
Logging utilities for Polymarket Trader.

Provides structured logging and trade logging for monitoring
and analysis.
"""

import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    json_format: bool = False,
) -> None:
    """
    Configure logging for the application.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for log output
        json_format: If True, use JSON format for logs
    """
    # Get numeric level
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    
    if json_format:
        formatter = logging.Formatter(
            '{"time": "%(asctime)s", "level": "%(levelname)s", '
            '"logger": "%(name)s", "message": "%(message)s"}'
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Quiet noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    
    logging.info(f"Logging configured: level={level}, file={log_file}")


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name."""
    return logging.getLogger(name)


class TradeLogger:
    """
    Logger for tracking trades and opportunities.
    
    Writes trade data to CSV file for later analysis.
    
    Usage:
        logger = TradeLogger("logs/trades.csv")
        logger.log_trade(trade)
        logger.log_opportunity(opportunity)
    """
    
    def __init__(
        self,
        filepath: Path,
        max_records: int = 10000,
    ):
        """
        Initialize trade logger.
        
        Args:
            filepath: Path to CSV file
            max_records: Maximum records to keep in memory
        """
        self.filepath = Path(filepath)
        self.max_records = max_records
        
        self._trades: List[Dict[str, Any]] = []
        self._opportunities: List[Dict[str, Any]] = []
        
        # Ensure directory exists
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Write headers if file doesn't exist
        if not self.filepath.exists():
            self._write_headers()
    
    def _write_headers(self) -> None:
        """Write CSV headers."""
        headers = [
            "timestamp",
            "type",
            "strategy",
            "market_id",
            "market_question",
            "action",
            "side",
            "price",
            "size",
            "notional",
            "profit",
            "status",
            "message",
        ]
        
        with open(self.filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    def log_trade(
        self,
        strategy: str,
        market_id: str,
        market_question: str,
        side: str,
        price: float,
        size: float,
        status: str = "EXECUTED",
        profit: Optional[float] = None,
        message: Optional[str] = None,
    ) -> None:
        """
        Log an executed trade.
        
        Args:
            strategy: Strategy name
            market_id: Market identifier
            market_question: Market question text
            side: BUY or SELL
            price: Execution price
            size: Trade size
            status: Trade status
            profit: Realized profit (if applicable)
            message: Additional message
        """
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "TRADE",
            "strategy": strategy,
            "market_id": market_id,
            "market_question": market_question[:100],
            "action": "EXECUTE",
            "side": side,
            "price": price,
            "size": size,
            "notional": price * size,
            "profit": profit or 0,
            "status": status,
            "message": message or "",
        }
        
        self._trades.append(record)
        self._append_to_file(record)
        
        # Trim if needed
        if len(self._trades) > self.max_records:
            self._trades = self._trades[-self.max_records:]
    
    def log_opportunity(
        self,
        strategy: str,
        market_id: str,
        market_question: str,
        expected_profit: float,
        executed: bool = False,
        message: Optional[str] = None,
    ) -> None:
        """
        Log a detected opportunity.
        
        Args:
            strategy: Strategy name
            market_id: Market identifier
            market_question: Market question text
            expected_profit: Expected profit amount
            executed: Whether trade was executed
            message: Additional message
        """
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "OPPORTUNITY",
            "strategy": strategy,
            "market_id": market_id,
            "market_question": market_question[:100],
            "action": "EXECUTED" if executed else "DETECTED",
            "side": "",
            "price": 0,
            "size": 0,
            "notional": 0,
            "profit": expected_profit,
            "status": "EXECUTED" if executed else "DETECTED",
            "message": message or "",
        }
        
        self._opportunities.append(record)
        self._append_to_file(record)
        
        # Trim if needed
        if len(self._opportunities) > self.max_records:
            self._opportunities = self._opportunities[-self.max_records:]
    
    def _append_to_file(self, record: Dict[str, Any]) -> None:
        """Append a record to the CSV file."""
        try:
            with open(self.filepath, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    record.get("timestamp", ""),
                    record.get("type", ""),
                    record.get("strategy", ""),
                    record.get("market_id", ""),
                    record.get("market_question", ""),
                    record.get("action", ""),
                    record.get("side", ""),
                    record.get("price", 0),
                    record.get("size", 0),
                    record.get("notional", 0),
                    record.get("profit", 0),
                    record.get("status", ""),
                    record.get("message", ""),
                ])
        except Exception as e:
            logging.warning(f"Failed to write to trade log: {e}")
    
    def get_trades(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent trades."""
        return self._trades[-limit:]
    
    def get_opportunities(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent opportunities."""
        return self._opportunities[-limit:]
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self._trades:
            return {
                "total_trades": 0,
                "total_profit": 0,
                "avg_profit": 0,
                "win_rate": 0,
            }
        
        profits = [t.get("profit", 0) for t in self._trades]
        wins = sum(1 for p in profits if p > 0)
        
        return {
            "total_trades": len(self._trades),
            "total_opportunities": len(self._opportunities),
            "total_profit": sum(profits),
            "avg_profit": sum(profits) / len(profits),
            "win_rate": wins / len(self._trades),
            "log_file": str(self.filepath),
        }
    
    def export_to_json(self, filepath: Path) -> None:
        """Export logs to JSON file."""
        data = {
            "trades": self._trades,
            "opportunities": self._opportunities,
            "summary": self.get_summary(),
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
