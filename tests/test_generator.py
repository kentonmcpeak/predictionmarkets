"""Tests for signal/generator.py — probability conversion, signal generation, Kelly sizing."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from ingestion.noaa import ForecastValue, GridpointRaw
from ingestion.polymarket import Market, MarketToken, OrderBook, OrderBookLevel
from signals.calibration import CalibrationTable
from signals.generator import (
    Signal,
    SignalGenerator,
    _extract_value_for_date,
    _hours_until,
    kelly_fraction,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _make_forecast(
    max_temp_c: float = 25.0,
    pop: float = 30.0,
    snow_mm: float = 0.0,
    target_date: str = "2026-03-10",
) -> GridpointRaw:
    return GridpointRaw(
        office="OKX",
        grid_x=33,
        grid_y=37,
        fetched_at=datetime.now(timezone.utc),
        response_hash="test",
        max_temperature=[ForecastValue(valid_time=f"{target_date}T08:00:00+00:00/PT12H", value=max_temp_c)],
        min_temperature=[ForecastValue(valid_time=f"{target_date}T08:00:00+00:00/PT12H", value=10.0)],
        temperature=[ForecastValue(valid_time=f"{target_date}T12:00:00+00:00/PT6H", value=20.0)],
        probability_of_precipitation=[ForecastValue(valid_time=f"{target_date}T08:00:00+00:00/PT6H", value=pop)],
        quantitative_precipitation=[ForecastValue(valid_time=f"{target_date}T08:00:00+00:00/PT6H", value=5.0)],
        snowfall_amount=[ForecastValue(valid_time=f"{target_date}T08:00:00+00:00/PT6H", value=snow_mm)],
    )


def _make_market(
    question: str = "Will NYC high temp exceed 75°F on March 10?",
    yes_price: float = 0.60,
    liquidity: float = 1000.0,
) -> Market:
    return Market(
        condition_id="test-condition-123",
        question=question,
        tokens=[
            MarketToken(token_id="yes-token-1", outcome="Yes", price=yes_price),
            MarketToken(token_id="no-token-1", outcome="No", price=1.0 - yes_price),
        ],
        liquidity=liquidity,
    )


def _make_order_book(price: float = 0.60) -> OrderBook:
    return OrderBook(
        token_id="yes-token-1",
        bids=[OrderBookLevel(price=price - 0.01, size=100)],
        asks=[OrderBookLevel(price=price + 0.01, size=100)],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestKellyFraction:
    def test_positive_edge(self):
        f = kelly_fraction(edge=0.10, market_price=0.50, multiplier=0.25)
        assert f > 0
        assert f < 1

    def test_zero_edge(self):
        f = kelly_fraction(edge=0.0, market_price=0.50)
        assert f == 0.0

    def test_quarter_kelly_smaller_than_full(self):
        full = kelly_fraction(edge=0.10, market_price=0.50, multiplier=1.0)
        quarter = kelly_fraction(edge=0.10, market_price=0.50, multiplier=0.25)
        assert quarter < full
        assert abs(quarter - full * 0.25) < 1e-6

    def test_invalid_price(self):
        assert kelly_fraction(edge=0.10, market_price=0.0) == 0.0
        assert kelly_fraction(edge=0.10, market_price=1.0) == 0.0

    def test_larger_edge_larger_fraction(self):
        f1 = kelly_fraction(edge=0.05, market_price=0.50)
        f2 = kelly_fraction(edge=0.15, market_price=0.50)
        assert f2 > f1


class TestExtractValueForDate:
    def test_exact_match(self):
        values = [
            ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=25.0),
            ForecastValue(valid_time="2026-03-11T08:00:00+00:00/PT6H", value=22.0),
        ]
        result = _extract_value_for_date(values, date(2026, 3, 10))
        assert result == 25.0

    def test_no_match_returns_none(self):
        values = [
            ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=25.0),
        ]
        result = _extract_value_for_date(values, date(2026, 6, 15))
        assert result is None

    def test_empty_list(self):
        result = _extract_value_for_date([], date(2026, 3, 10))
        assert result is None

    def test_no_target_date(self):
        values = [ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=25.0)]
        result = _extract_value_for_date(values, None)
        assert result == 25.0

    def test_nearby_date(self):
        values = [
            ForecastValue(valid_time="2026-03-09T08:00:00+00:00/PT6H", value=22.0),
        ]
        result = _extract_value_for_date(values, date(2026, 3, 10))
        assert result == 22.0  # within 2 days


class TestHoursUntil:
    def test_none_date(self):
        assert _hours_until(None) is None

    def test_future_date(self):
        future = date(2030, 1, 1)
        hours = _hours_until(future)
        assert hours is not None
        assert hours > 0

    def test_past_date(self):
        past = date(2020, 1, 1)
        hours = _hours_until(past)
        assert hours == 0


class TestSignalGenerator:
    def _make_generator(self) -> SignalGenerator:
        cal = CalibrationTable()
        cal.load()  # uses defaults
        return SignalGenerator(
            calibration=cal,
            edge_threshold=0.08,
            min_liquidity=500.0,
            min_hours_to_expiry=6.0,
        )

    def test_no_markets_no_signals(self):
        gen = self._make_generator()
        signals = gen.scan([], {}, {}, 500.0)
        assert signals == []

    def test_unparseable_market_skipped(self):
        gen = self._make_generator()
        market = _make_market(question="Will aliens land on Earth?")
        signals = gen.scan([market], {}, {}, 500.0)
        assert signals == []

    def test_low_liquidity_filtered(self):
        gen = self._make_generator()
        market = _make_market(liquidity=100.0)
        book = _make_order_book()
        # Even with a matching forecast, low-liquidity order book should filter
        forecast = _make_forecast(max_temp_c=30.0)  # ~86°F, well above 75°F threshold
        order_books = {"yes-token-1": OrderBook(
            token_id="yes-token-1",
            bids=[OrderBookLevel(price=0.50, size=10)],  # tiny liquidity
            asks=[OrderBookLevel(price=0.52, size=10)],
        )}
        forecasts = {"OKX/33,37": forecast}
        signals = gen.scan([market], order_books, forecasts, 500.0)
        # Should be filtered by liquidity
        assert len(signals) == 0
