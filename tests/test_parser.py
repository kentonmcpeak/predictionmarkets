"""Tests for signal/parser.py — contract question parsing.

This is the most critical test file — parsing accuracy drives signal
quality.  Each test exercises a different phrasing pattern.
"""

from __future__ import annotations

from datetime import date

import pytest

from signals.parser import (
    Comparison,
    WeatherMetric,
    WeatherQuery,
    parse_weather_contract,
)


class TestLocationExtraction:
    def test_nyc(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "nyc"

    def test_new_york(self):
        q = "Will New York see temperatures above 80°F on March 15?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "new york"

    def test_chicago(self):
        q = "Will Chicago get more than 3 inches of snow on February 20?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "chicago"

    def test_los_angeles(self):
        q = "Will Los Angeles high temp exceed 90°F this week?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "los angeles"

    def test_miami(self):
        q = "Will Miami temperatures drop below 50°F on January 15?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "miami"

    def test_unknown_city_returns_none(self):
        q = "Will Timbuktu high temp exceed 110°F?"
        r = parse_weather_contract(q)
        assert r is None


class TestMetricExtraction:
    def test_high_temp(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.HIGH_TEMP

    def test_low_temp(self):
        q = "Will Boston low temp drop below 20°F on January 5?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.LOW_TEMP

    def test_snow(self):
        q = "Will Chicago get more than 6 inches of snow?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.SNOWFALL

    def test_rain(self):
        q = "Will Seattle see more than 2 inches of rain on March 5?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.RAIN

    def test_precipitation(self):
        q = "Will Denver precipitation exceed 1 inches on March 12?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.PRECIPITATION_AMOUNT

    def test_temperature_generic(self):
        q = "Will Atlanta temperature exceed 85°F on July 4?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.TEMPERATURE

    def test_degrees_keyword(self):
        q = "Will Phoenix reach 100 degrees F on June 15?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.metric == WeatherMetric.TEMPERATURE


class TestThresholdExtraction:
    def test_fahrenheit_symbol(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.threshold == 75.0
        assert r.threshold_unit == "F"

    def test_fahrenheit_word(self):
        q = "Will Boston temperature exceed 80 Fahrenheit?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.threshold == 80.0
        assert r.threshold_unit == "F"

    def test_inches(self):
        q = "Will Chicago get more than 6 inches of snow?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.threshold == 6.0
        assert r.threshold_unit == "inches"

    def test_decimal(self):
        q = "Will Seattle see more than 2.5 inches of rain?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.threshold == 2.5

    def test_mm(self):
        q = "Will Denver precipitation exceed 50mm on March 12?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.threshold == 50.0
        assert r.threshold_unit == "mm"


class TestComparisonExtraction:
    def test_exceed(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.ABOVE

    def test_above(self):
        q = "Will temperatures be above 80°F in Miami?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.ABOVE

    def test_below(self):
        q = "Will Boston low temp drop below 20°F on January 5?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.BELOW

    def test_more_than(self):
        q = "Will Chicago get more than 6 inches of snow?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.ABOVE

    def test_less_than(self):
        q = "Will Denver get less than 1 inches of rain?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.BELOW

    def test_default_above(self):
        q = "Will NYC temperature hit 90°F?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.comparison == Comparison.ABOVE  # default


class TestDateExtraction:
    def test_full_date(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.target_date is not None
        assert r.target_date.month == 3
        assert r.target_date.day == 10

    def test_date_with_year(self):
        q = "Will Boston low temp drop below 20°F on January 5, 2027?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.target_date == date(2027, 1, 5)

    def test_slash_date(self):
        q = "Will Miami temperature exceed 85°F on 7/4?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.target_date is not None
        assert r.target_date.month == 7
        assert r.target_date.day == 4

    def test_no_date(self):
        q = "Will Chicago get more than 6 inches of snow?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.target_date is None


class TestGridPointMapping:
    def test_known_city_has_grid_point(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.grid_point is not None
        assert r.grid_point.office == "OKX"

    def test_known_city_has_station(self):
        q = "Will Boston temperature exceed 80°F?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.grid_point is not None
        assert r.grid_point.station_id == "KBOS"


class TestEndToEnd:
    def test_full_parse(self):
        q = "Will NYC high temp exceed 75°F on March 10?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "nyc"
        assert r.metric == WeatherMetric.HIGH_TEMP
        assert r.threshold == 75.0
        assert r.threshold_unit == "F"
        assert r.comparison == Comparison.ABOVE
        assert r.target_date is not None
        assert r.target_date.month == 3
        assert r.target_date.day == 10
        assert r.grid_point is not None
        assert r.grid_point.office == "OKX"

    def test_snow_contract(self):
        q = "Will it snow more than 3 inches in Chicago on Feb 15?"
        r = parse_weather_contract(q)
        assert r is not None
        assert r.location == "chicago"
        assert r.metric == WeatherMetric.SNOWFALL
        assert r.threshold == 3.0
        assert r.comparison == Comparison.ABOVE
        assert r.target_date is not None
        assert r.target_date.month == 2

    def test_unparseable_returns_none(self):
        q = "Will the stock market crash tomorrow?"
        r = parse_weather_contract(q)
        assert r is None

    def test_no_threshold_returns_none(self):
        q = "Will it rain in NYC on March 10?"
        r = parse_weather_contract(q)
        # No numeric threshold — should still return None
        assert r is None
