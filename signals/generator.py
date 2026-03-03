"""Signal generator — the core of the weather arbitrage system.

Compares NOAA-implied probabilities against live Polymarket contract
prices.  When the gap exceeds the configured edge threshold, a trading
signal is emitted with quarter-Kelly position sizing.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel
from scipy import stats

from config import CITY_GRID_POINTS
from ingestion.noaa import ForecastValue, GridpointRaw
from ingestion.polymarket import Market, OrderBook
from signals.calibration import CalibrationTable
from signals.parser import Comparison, WeatherMetric, WeatherQuery, parse_weather_contract

logger = logging.getLogger("weather_arb.generator")


# ---------------------------------------------------------------------------
# Signal model
# ---------------------------------------------------------------------------
class Signal(BaseModel):
    """A trading signal with all context needed for execution."""

    condition_id: str
    question: str
    token_id: str
    side: str  # "BUY" or "SELL"

    noaa_prob: float  # raw NOAA-implied probability
    calibrated_prob: float  # after calibration adjustment
    market_price: float  # current market price for the YES token
    edge: float  # calibrated_prob - market_price (signed)
    abs_edge: float

    kelly_fraction: float  # quarter-Kelly fraction of bankroll
    suggested_size_usd: float

    location: str
    metric: str
    threshold: float
    target_date: date | None
    lead_hours: float

    timestamp: datetime


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class SignalGenerator:
    """Compare NOAA probabilities against market prices and emit signals."""

    def __init__(
        self,
        calibration: CalibrationTable,
        edge_threshold: float = 0.08,
        min_liquidity: float = 500.0,
        min_hours_to_expiry: float = 6.0,
        skip_prob_low: float = 0.40,
        skip_prob_high: float = 0.60,
        kelly_mult: float = 0.25,
    ) -> None:
        self._cal = calibration
        self._edge_threshold = edge_threshold
        self._min_liquidity = min_liquidity
        self._min_hours_to_expiry = min_hours_to_expiry
        self._skip_prob_low = skip_prob_low
        self._skip_prob_high = skip_prob_high
        self._kelly_mult = kelly_mult

    # -- public API ----------------------------------------------------------

    def scan(
        self,
        markets: list[Market],
        order_books: dict[str, OrderBook],
        forecasts: dict[str, GridpointRaw],
        bankroll: float,
    ) -> list[Signal]:
        """Evaluate every market and return signals sorted by edge (desc)."""
        signals: list[Signal] = []
        for market in markets:
            sig = self._evaluate_market(market, order_books, forecasts, bankroll)
            if sig is not None:
                signals.append(sig)
        signals.sort(key=lambda s: s.abs_edge, reverse=True)
        logger.info("Generated %d signals from %d markets", len(signals), len(markets))
        return signals

    # -- per-market evaluation -----------------------------------------------

    def _evaluate_market(
        self,
        market: Market,
        order_books: dict[str, OrderBook],
        forecasts: dict[str, GridpointRaw],
        bankroll: float,
    ) -> Signal | None:
        # 1. Parse the contract question
        query = parse_weather_contract(market.question, market.description)
        if query is None or query.grid_point is None:
            return None

        # 2. Look up the matching forecast
        gp = query.grid_point
        forecast_key = f"{gp.office}/{gp.grid_x},{gp.grid_y}"
        forecast = forecasts.get(forecast_key)
        if forecast is None:
            return None

        # 3. Determine YES token and its price
        yes_token = None
        for t in market.tokens:
            if t.outcome.lower() == "yes":
                yes_token = t
                break
        if yes_token is None or yes_token.price <= 0:
            return None

        market_price = yes_token.price

        # 4. Check filters
        lead_hours = _hours_until(query.target_date)
        if lead_hours is not None and lead_hours < self._min_hours_to_expiry:
            return None

        book = order_books.get(yes_token.token_id)
        if book and book.total_liquidity < self._min_liquidity:
            return None

        # 5. Convert NOAA data to implied probability
        noaa_prob = self._noaa_to_probability(query, forecast)
        if noaa_prob is None:
            return None

        # 6. Skip if probability is in the dead zone
        if self._skip_prob_low <= noaa_prob <= self._skip_prob_high:
            return None

        # 7. Calibrate
        calibrated_prob = self._cal.adjust_probability(
            noaa_prob,
            query.metric.value,
            int(lead_hours) if lead_hours else 72,
        )

        # 8. Calculate edge
        edge = calibrated_prob - market_price
        abs_edge = abs(edge)
        if abs_edge < self._edge_threshold:
            return None

        # 9. Determine side
        if edge > 0:
            side = "BUY"  # YES is underpriced
        else:
            side = "SELL"  # YES is overpriced

        # 10. Kelly sizing
        kelly_f = kelly_fraction(abs_edge, market_price, self._kelly_mult)
        size_usd = kelly_f * bankroll

        return Signal(
            condition_id=market.condition_id,
            question=market.question,
            token_id=yes_token.token_id,
            side=side,
            noaa_prob=round(noaa_prob, 4),
            calibrated_prob=round(calibrated_prob, 4),
            market_price=round(market_price, 4),
            edge=round(edge, 4),
            abs_edge=round(abs_edge, 4),
            kelly_fraction=round(kelly_f, 6),
            suggested_size_usd=round(size_usd, 2),
            location=query.location,
            metric=query.metric.value,
            threshold=query.threshold,
            target_date=query.target_date,
            lead_hours=lead_hours if lead_hours is not None else 0,
            timestamp=datetime.now(timezone.utc),
        )

    # -- probability conversion ----------------------------------------------

    def _noaa_to_probability(
        self,
        query: WeatherQuery,
        forecast: GridpointRaw,
    ) -> float | None:
        """Convert NOAA forecast data to an implied probability for the contract."""
        if query.metric in (WeatherMetric.HIGH_TEMP, WeatherMetric.LOW_TEMP, WeatherMetric.TEMPERATURE):
            return self._temperature_probability(query, forecast)
        elif query.metric in (WeatherMetric.PRECIPITATION_PROB, WeatherMetric.PRECIPITATION_AMOUNT, WeatherMetric.RAIN):
            return self._precipitation_probability(query, forecast)
        elif query.metric == WeatherMetric.SNOWFALL:
            return self._snowfall_probability(query, forecast)
        return None

    def _temperature_probability(
        self,
        query: WeatherQuery,
        forecast: GridpointRaw,
    ) -> float | None:
        """Calculate P(temp exceeds/falls-below threshold) using normal dist."""
        # Pick the right forecast series
        if query.metric == WeatherMetric.HIGH_TEMP:
            values = forecast.max_temperature
        elif query.metric == WeatherMetric.LOW_TEMP:
            values = forecast.min_temperature
        else:
            values = forecast.temperature

        forecast_c = _extract_value_for_date(values, query.target_date)
        if forecast_c is None:
            return None

        # Convert threshold to Celsius if needed
        threshold_c = query.threshold
        if query.threshold_unit == "F":
            threshold_c = (query.threshold - 32) * 5 / 9

        # NOAA temperature uncertainty: ~2°C base, increases with lead time
        lead_hours = _hours_until(query.target_date) or 72
        base_uncertainty_c = 2.0
        uncertainty_c = base_uncertainty_c + (lead_hours / 24) * 0.3

        # Apply calibration bias to forecast
        bias = self._cal.get_bias(query.metric.value, int(lead_hours))
        adjusted_forecast_c = forecast_c + bias.mean_bias * (5 / 9)  # bias is in °F
        adjusted_uncertainty = uncertainty_c * bias.std_dev_multiplier

        if query.comparison == Comparison.ABOVE:
            # P(T > threshold)
            prob = 1.0 - float(stats.norm.cdf(threshold_c, loc=adjusted_forecast_c, scale=adjusted_uncertainty))
        else:
            # P(T < threshold)
            prob = float(stats.norm.cdf(threshold_c, loc=adjusted_forecast_c, scale=adjusted_uncertainty))

        return prob

    def _precipitation_probability(
        self,
        query: WeatherQuery,
        forecast: GridpointRaw,
    ) -> float | None:
        """Calculate probability for precipitation contracts."""
        if query.metric == WeatherMetric.PRECIPITATION_PROB:
            # Direct probability from NOAA
            pop = _extract_value_for_date(forecast.probability_of_precipitation, query.target_date)
            if pop is None:
                return None
            return pop / 100.0  # NOAA uses 0-100 scale

        # Amount-based: use quantitative precipitation
        amount_mm = _extract_value_for_date(forecast.quantitative_precipitation, query.target_date)
        if amount_mm is None:
            return None

        # Convert threshold to mm
        threshold_mm = query.threshold
        if query.threshold_unit == "inches":
            threshold_mm = query.threshold * 25.4
        elif query.threshold_unit == "cm":
            threshold_mm = query.threshold * 10.0

        # Precipitation amounts follow a gamma-like distribution; approximate with lognormal
        if amount_mm <= 0:
            return 0.0 if query.comparison == Comparison.ABOVE else 1.0

        sigma = 0.5 + (_hours_until(query.target_date) or 72) / 240  # increases with lead time
        if query.comparison == Comparison.ABOVE:
            prob = 1.0 - float(stats.lognorm.cdf(threshold_mm, s=sigma, scale=amount_mm))
        else:
            prob = float(stats.lognorm.cdf(threshold_mm, s=sigma, scale=amount_mm))

        return prob

    def _snowfall_probability(
        self,
        query: WeatherQuery,
        forecast: GridpointRaw,
    ) -> float | None:
        """Calculate probability for snowfall contracts."""
        snow_mm = _extract_value_for_date(forecast.snowfall_amount, query.target_date)
        if snow_mm is None:
            return None

        # Convert threshold to mm
        threshold_mm = query.threshold
        if query.threshold_unit == "inches":
            threshold_mm = query.threshold * 25.4
        elif query.threshold_unit == "cm":
            threshold_mm = query.threshold * 10.0

        if snow_mm <= 0:
            return 0.0 if query.comparison == Comparison.ABOVE else 1.0

        # Snowfall has high uncertainty — use wider sigma
        sigma = 0.8 + (_hours_until(query.target_date) or 72) / 200
        if query.comparison == Comparison.ABOVE:
            prob = 1.0 - float(stats.lognorm.cdf(threshold_mm, s=sigma, scale=snow_mm))
        else:
            prob = float(stats.lognorm.cdf(threshold_mm, s=sigma, scale=snow_mm))

        return prob


# ---------------------------------------------------------------------------
# Kelly criterion
# ---------------------------------------------------------------------------
def kelly_fraction(edge: float, market_price: float, multiplier: float = 0.25) -> float:
    """Quarter-Kelly position sizing.

    Parameters
    ----------
    edge : float
        Absolute edge (|calibrated_prob - market_price|).
    market_price : float
        Current market price for the contract.
    multiplier : float
        Fraction of full Kelly to use (default 0.25 = quarter-Kelly).

    Returns
    -------
    float
        Fraction of bankroll to wager (0 if negative).
    """
    if market_price <= 0 or market_price >= 1:
        return 0.0
    p = market_price + edge  # estimated true probability
    q = 1 - p
    b = (1 / market_price) - 1  # decimal odds
    if b <= 0:
        return 0.0
    f = (b * p - q) / b
    return max(0.0, f * multiplier)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _extract_value_for_date(
    values: list[ForecastValue],
    target_date: date | None,
) -> float | None:
    """Extract the forecast value closest to *target_date* from a time series."""
    if not values:
        return None

    if target_date is None:
        # If no target date, return the first non-None value
        for v in values:
            if v.value is not None:
                return v.value
        return None

    target_str = target_date.isoformat()
    # NOAA valid_time looks like "2024-03-10T08:00:00+00:00/PT6H"
    best: float | None = None
    best_dist = float("inf")
    for v in values:
        if v.value is None:
            continue
        vt = v.valid_time.split("/")[0][:10]  # extract date portion
        if vt == target_str:
            return v.value  # exact match
        try:
            vd = date.fromisoformat(vt)
            dist = abs((vd - target_date).days)
            if dist < best_dist:
                best_dist = dist
                best = v.value
        except ValueError:
            continue

    # Only use nearby values (within 2 days)
    if best_dist <= 2:
        return best
    return None


def _hours_until(target_date: date | None) -> float | None:
    """Hours from now until the start of *target_date*."""
    if target_date is None:
        return None
    now = datetime.now(timezone.utc)
    target_dt = datetime(target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc)
    delta = target_dt - now
    return max(0, delta.total_seconds() / 3600)
