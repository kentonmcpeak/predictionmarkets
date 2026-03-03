"""Tests for signal/calibration.py — calibration load/save, bias adjustment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from signals.calibration import CalibrationTable


@pytest.fixture
def cal_table(tmp_path: Path) -> CalibrationTable:
    ct = CalibrationTable(tmp_path / "calibration.json")
    ct.load()  # loads defaults
    return ct


class TestCalibrationLoad:
    def test_default_load(self, cal_table: CalibrationTable):
        """Should load default calibration data when file doesn't exist."""
        bias = cal_table.get_bias("high_temp", 24)
        assert bias.sample_size > 0

    def test_load_from_file(self, tmp_path: Path):
        path = tmp_path / "cal.json"
        data = {
            "high_temp": {
                "24": {
                    "mean_bias": -1.0,
                    "std_dev_multiplier": 1.1,
                    "probability_offset": 0.05,
                    "sample_size": 200,
                }
            }
        }
        path.write_text(json.dumps(data))
        ct = CalibrationTable(path)
        ct.load()
        bias = ct.get_bias("high_temp", 24)
        assert bias.mean_bias == -1.0
        assert bias.probability_offset == 0.05
        assert bias.sample_size == 200


class TestCalibrationSave:
    def test_save_and_reload(self, tmp_path: Path):
        path = tmp_path / "cal.json"
        ct = CalibrationTable(path)
        ct.load()
        ct.save()
        assert path.exists()

        ct2 = CalibrationTable(path)
        ct2.load()
        bias = ct2.get_bias("high_temp", 24)
        assert bias.sample_size > 0


class TestBiasLookup:
    def test_exact_lead_time(self, cal_table: CalibrationTable):
        bias = cal_table.get_bias("high_temp", 24)
        assert bias.mean_bias == -0.5

    def test_nearest_lead_time(self, cal_table: CalibrationTable):
        """Should find nearest bucket when exact match doesn't exist."""
        bias = cal_table.get_bias("high_temp", 30)  # no exact 30h bucket
        # Should match 24h (nearest)
        assert bias.sample_size > 0

    def test_unknown_metric(self, cal_table: CalibrationTable):
        bias = cal_table.get_bias("unknown_metric", 24)
        assert bias.mean_bias == 0.0
        assert bias.std_dev_multiplier == 1.0
        assert bias.sample_size == 0


class TestProbabilityAdjustment:
    def test_adjust_upward(self, cal_table: CalibrationTable):
        """High temp has positive offset at 24h → probability increases."""
        raw = 0.50
        adjusted = cal_table.adjust_probability(raw, "high_temp", 24)
        assert adjusted > raw

    def test_adjust_downward(self, cal_table: CalibrationTable):
        """Low temp has negative offset at 24h → probability decreases."""
        raw = 0.50
        adjusted = cal_table.adjust_probability(raw, "low_temp", 24)
        assert adjusted < raw

    def test_clamp_to_0_1(self, cal_table: CalibrationTable):
        assert cal_table.adjust_probability(0.99, "high_temp", 120) <= 1.0
        assert cal_table.adjust_probability(0.01, "low_temp", 120) >= 0.0

    def test_no_calibration_returns_raw(self, cal_table: CalibrationTable):
        raw = 0.65
        adjusted = cal_table.adjust_probability(raw, "unknown_metric", 24)
        assert adjusted == raw


class TestLiveUpdate:
    def test_update_creates_entry(self, cal_table: CalibrationTable):
        cal_table.update("new_metric", 24, forecast_value=25.0, actual_value=27.0)
        bias = cal_table.get_bias("new_metric", 24)
        assert bias.mean_bias == 2.0  # actual - forecast
        assert bias.sample_size == 1

    def test_update_running_average(self, cal_table: CalibrationTable):
        cal_table.update("test", 24, 20.0, 22.0)  # error = +2
        cal_table.update("test", 24, 20.0, 21.0)  # error = +1
        bias = cal_table.get_bias("test", 24)
        assert bias.sample_size == 2
        # EMA should be between 1 and 2
        assert 1.0 <= bias.mean_bias <= 2.0
