"""Tests for config.py — settings loading, grid point lookup, constants."""

from __future__ import annotations

import os

import pytest

from config import (
    CITY_GRID_POINTS,
    MAX_DAILY_LOSS,
    MAX_DRAWDOWN_TOTAL,
    MAX_POSITION_SINGLE_MARKET,
    MAX_TOTAL_EXPOSURE,
    MIN_BANKROLL,
    UNIQUE_GRID_POINTS,
    WEATHER_KEYWORDS,
    GridPoint,
    Settings,
)


class TestRiskConstants:
    def test_position_limit(self):
        assert MAX_POSITION_SINGLE_MARKET == 0.10

    def test_total_exposure(self):
        assert MAX_TOTAL_EXPOSURE == 0.50

    def test_daily_loss(self):
        assert MAX_DAILY_LOSS == 0.05

    def test_drawdown(self):
        assert MAX_DRAWDOWN_TOTAL == 0.15

    def test_min_bankroll(self):
        assert MIN_BANKROLL == 50.0


class TestCityGridPoints:
    def test_has_major_cities(self):
        expected = ["new york", "nyc", "los angeles", "chicago", "miami", "boston"]
        for city in expected:
            assert city in CITY_GRID_POINTS, f"Missing city: {city}"

    def test_grid_point_structure(self):
        gp = CITY_GRID_POINTS["nyc"]
        assert isinstance(gp, GridPoint)
        assert gp.office == "OKX"
        assert isinstance(gp.grid_x, int)
        assert isinstance(gp.grid_y, int)
        assert len(gp.station_id) == 4

    def test_aliases_match(self):
        """NYC and 'new york' should point to the same grid point."""
        assert CITY_GRID_POINTS["nyc"].office == CITY_GRID_POINTS["new york"].office
        assert CITY_GRID_POINTS["nyc"].grid_x == CITY_GRID_POINTS["new york"].grid_x

    def test_unique_grid_points_deduplicated(self):
        """UNIQUE_GRID_POINTS should have fewer entries than CITY_GRID_POINTS."""
        assert len(UNIQUE_GRID_POINTS) < len(CITY_GRID_POINTS)
        assert len(UNIQUE_GRID_POINTS) > 0

    def test_at_least_20_unique_cities(self):
        # Counting by unique (office, gridX, gridY) combos
        assert len(UNIQUE_GRID_POINTS) >= 20


class TestWeatherKeywords:
    def test_has_basic_keywords(self):
        for kw in ["temperature", "snow", "rain", "precipitation", "hurricane"]:
            assert kw in WEATHER_KEYWORDS

    def test_all_lowercase(self):
        for kw in WEATHER_KEYWORDS:
            assert kw == kw.lower()


class TestSettings:
    def test_defaults(self):
        """Settings should load with sensible defaults (no .env needed)."""
        s = Settings(
            polymarket_api_key="test",
            polymarket_secret="test",
            private_key="abcdef1234567890",
        )
        assert s.dry_run is True
        assert s.bankroll == 500.0
        assert s.edge_threshold == 0.08
        assert s.clob_host == "https://clob.polymarket.com"
        assert s.chain_id == 137

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("BANKROLL", "1000")
        monkeypatch.setenv("EDGE_THRESHOLD", "0.10")
        monkeypatch.setenv("DRY_RUN", "false")
        monkeypatch.setenv("PRIVATE_KEY", "abc123")
        s = Settings()
        assert s.bankroll == 1000.0
        assert s.edge_threshold == 0.10
        assert s.dry_run is False
