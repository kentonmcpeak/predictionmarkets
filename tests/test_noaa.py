"""Tests for ingestion/noaa.py — NOAA response parsing and change detection."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from ingestion.noaa import ForecastValue, GridpointRaw, NOAAClient, Observation, _response_hash


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
SAMPLE_GRIDPOINT_RESPONSE = {
    "properties": {
        "temperature": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT6H", "value": 15.0},
                {"validTime": "2026-03-10T14:00:00+00:00/PT6H", "value": 22.0},
            ]
        },
        "maxTemperature": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT12H", "value": 25.5},
            ]
        },
        "minTemperature": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT12H", "value": 10.2},
            ]
        },
        "probabilityOfPrecipitation": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT6H", "value": 30},
                {"validTime": "2026-03-10T14:00:00+00:00/PT6H", "value": 60},
            ]
        },
        "quantitativePrecipitation": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT6H", "value": 2.5},
            ]
        },
        "snowfallAmount": {
            "values": [
                {"validTime": "2026-03-10T08:00:00+00:00/PT6H", "value": 0.0},
            ]
        },
    }
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestForecastValue:
    def test_creation(self):
        fv = ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=15.0)
        assert fv.value == 15.0

    def test_none_value(self):
        fv = ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=None)
        assert fv.value is None


class TestResponseHash:
    def test_deterministic(self):
        h1 = _response_hash({"a": 1, "b": 2})
        h2 = _response_hash({"b": 2, "a": 1})
        assert h1 == h2  # sorted keys

    def test_different_data_different_hash(self):
        h1 = _response_hash({"a": 1})
        h2 = _response_hash({"a": 2})
        assert h1 != h2


class TestChangeDetection:
    def _make_forecast(self, temp_value: float) -> GridpointRaw:
        return GridpointRaw(
            office="OKX",
            grid_x=33,
            grid_y=37,
            fetched_at=datetime.now(timezone.utc),
            response_hash="test",
            temperature=[ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=temp_value)],
        )

    def test_no_changes(self):
        client = NOAAClient("test-agent")
        old = self._make_forecast(15.0)
        new = self._make_forecast(15.0)
        changes = client.detect_changes(old, new)
        assert len(changes) == 0

    def test_temperature_change(self):
        client = NOAAClient("test-agent")
        old = self._make_forecast(15.0)
        new = self._make_forecast(18.0)
        changes = client.detect_changes(old, new)
        assert len(changes) == 1
        assert changes[0].field_name == "temperature"
        assert changes[0].old_value == 15.0
        assert changes[0].new_value == 18.0

    def test_new_value_added(self):
        client = NOAAClient("test-agent")
        old = GridpointRaw(
            office="OKX", grid_x=33, grid_y=37,
            fetched_at=datetime.now(timezone.utc), response_hash="a",
            temperature=[],
        )
        new = GridpointRaw(
            office="OKX", grid_x=33, grid_y=37,
            fetched_at=datetime.now(timezone.utc), response_hash="b",
            temperature=[ForecastValue(valid_time="2026-03-10T08:00:00+00:00/PT6H", value=20.0)],
        )
        changes = client.detect_changes(old, new)
        assert len(changes) == 1
        assert changes[0].old_value is None
        assert changes[0].new_value == 20.0


class TestObservation:
    def test_creation(self):
        obs = Observation(
            station_id="KNYC",
            timestamp="2026-03-10T12:00:00Z",
            temperature_c=18.5,
            description="Partly Cloudy",
        )
        assert obs.station_id == "KNYC"
        assert obs.temperature_c == 18.5
