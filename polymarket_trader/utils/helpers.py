"""
Helper utilities for Polymarket Trader.
"""

import functools
import logging
import time
from datetime import datetime
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)


def format_currency(value: float, decimals: int = 2) -> str:
    """
    Format a value as currency.
    
    Args:
        value: Numeric value
        decimals: Decimal places
        
    Returns:
        Formatted string (e.g., "$1,234.56")
    """
    return f"${value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a value as percentage.
    
    Args:
        value: Numeric value (0.1 = 10%)
        decimals: Decimal places
        
    Returns:
        Formatted string (e.g., "10.00%")
    """
    return f"{value * 100:.{decimals}f}%"


def format_timestamp(dt: datetime, include_time: bool = True) -> str:
    """
    Format a datetime for display.
    
    Args:
        dt: Datetime object
        include_time: Include time component
        
    Returns:
        Formatted string
    """
    if include_time:
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    return dt.strftime("%Y-%m-%d")


T = TypeVar("T")


def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay between retries (seconds)
        backoff_factor: Multiplier for delay after each retry
        exceptions: Tuple of exception types to catch
        
    Returns:
        Decorated function
    
    Usage:
        @retry_with_backoff(max_retries=3, exceptions=(ConnectionError,))
        def fetch_data():
            ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt < max_retries:
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        logger.error(
                            f"All {max_retries + 1} attempts failed for {func.__name__}"
                        )
            
            raise last_exception  # type: ignore
        
        return wrapper
    return decorator


def truncate_string(s: str, max_length: int = 50, suffix: str = "...") -> str:
    """
    Truncate a string to max length.
    
    Args:
        s: String to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated string
    """
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default on division by zero.
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if denominator is zero
        
    Returns:
        Division result or default
    """
    if denominator == 0:
        return default
    return numerator / denominator


def clamp(value: float, min_val: float, max_val: float) -> float:
    """
    Clamp a value to a range.
    
    Args:
        value: Value to clamp
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        Clamped value
    """
    return max(min_val, min(value, max_val))


def parse_address(address: str) -> str:
    """
    Parse and normalize an Ethereum address.
    
    Args:
        address: Address string
        
    Returns:
        Normalized address (lowercase with 0x prefix)
        
    Raises:
        ValueError: If address is invalid
    """
    address = address.strip().lower()
    
    if not address.startswith("0x"):
        address = "0x" + address
    
    if len(address) != 42:
        raise ValueError(f"Invalid address length: {len(address)}")
    
    # Validate hex characters
    try:
        int(address, 16)
    except ValueError:
        raise ValueError(f"Invalid address characters: {address}")
    
    return address


def is_valid_price(price: float) -> bool:
    """Check if a price is valid (0 < price < 1)."""
    return 0 < price < 1


def calculate_implied_probability(price: float) -> float:
    """
    Calculate implied probability from price.
    
    For Polymarket, price roughly equals probability.
    
    Args:
        price: Market price
        
    Returns:
        Implied probability
    """
    return clamp(price, 0.0, 1.0)
