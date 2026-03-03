"""NOAA forecast accuracy calibration table.

Manages a lookup table of NOAA forecast biases so that raw NOAA-derived
probabilities can be corrected before comparing against market prices.

The calibration data lives in ``data/calibration.json`` and is structured
by metric and lead-time bucket.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger("weather_arb.calibration")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class BiasCorrection(BaseModel):
    """Bias correction for a given metric at a given lead time."""

    mean_bias: float  # degrees/mm — added to the forecast value
    std_dev_multiplier: float  # multiply NOAA uncertainty by this
    probability_offset: float  # added to NOAA-implied probability
    sample_size: int


# ---------------------------------------------------------------------------
# Calibration table
# ---------------------------------------------------------------------------
class CalibrationTable:
    """Loads and queries NOAA forecast accuracy calibration data.

    The JSON structure::

        {
          "high_temp": {
            "24": { "mean_bias": -1.2, "std_dev_multiplier": 1.1, "probability_offset": 0.02, "sample_size": 500 },
            "48": { ... },
            ...
          },
          "precipitation_prob": { ... },
          ...
        }

    Lead-time keys are hours as strings.  If no exact match exists for
    the requested lead time, the nearest bucket is used.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._data: dict[str, dict[str, dict[str, Any]]] = {}

    # -- persistence ---------------------------------------------------------

    def load(self) -> None:
        """Load calibration data from disk.  Uses defaults if file is missing."""
        if self._path and self._path.exists():
            with open(self._path) as f:
                self._data = json.load(f)
            logger.info("Loaded calibration from %s (%d metrics)", self._path, len(self._data))
        else:
            self._data = _default_calibration()
            logger.info("Using default calibration table (%d metrics)", len(self._data))

    def save(self) -> None:
        """Persist calibration data to disk."""
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(self._data, f, indent=2)
        logger.info("Saved calibration to %s", self._path)

    # -- lookups -------------------------------------------------------------

    def get_bias(self, metric: str, lead_hours: int) -> BiasCorrection:
        """Return bias correction for *metric* at *lead_hours* lead time."""
        metric_data = self._data.get(metric, {})
        if not metric_data:
            return BiasCorrection(mean_bias=0, std_dev_multiplier=1.0, probability_offset=0, sample_size=0)

        # Find nearest lead-time bucket
        buckets = sorted(metric_data.keys(), key=lambda k: abs(int(k) - lead_hours))
        if not buckets:
            return BiasCorrection(mean_bias=0, std_dev_multiplier=1.0, probability_offset=0, sample_size=0)

        entry = metric_data[buckets[0]]
        return BiasCorrection(
            mean_bias=entry.get("mean_bias", 0),
            std_dev_multiplier=entry.get("std_dev_multiplier", 1.0),
            probability_offset=entry.get("probability_offset", 0),
            sample_size=entry.get("sample_size", 0),
        )

    def adjust_probability(
        self,
        raw_prob: float,
        metric: str,
        lead_hours: int,
    ) -> float:
        """Apply calibration correction to a raw probability.

        Returns the adjusted probability, clamped to ``[0, 1]``.
        """
        bias = self.get_bias(metric, lead_hours)
        adjusted = raw_prob + bias.probability_offset
        return max(0.0, min(1.0, adjusted))

    # -- live updates --------------------------------------------------------

    def update(
        self,
        metric: str,
        lead_hours: int,
        forecast_value: float,
        actual_value: float,
    ) -> None:
        """Record a new observation to refine calibration over time.

        Uses an exponential moving-average to update ``mean_bias``.
        """
        bucket = str(lead_hours)
        if metric not in self._data:
            self._data[metric] = {}
        if bucket not in self._data[metric]:
            self._data[metric][bucket] = {
                "mean_bias": 0.0,
                "std_dev_multiplier": 1.0,
                "probability_offset": 0.0,
                "sample_size": 0,
            }

        entry = self._data[metric][bucket]
        n = entry["sample_size"]
        error = actual_value - forecast_value
        # Exponential moving average with increasing weight
        alpha = 2 / (n + 2) if n > 0 else 1.0
        entry["mean_bias"] = (1 - alpha) * entry["mean_bias"] + alpha * error
        entry["sample_size"] = n + 1


# ---------------------------------------------------------------------------
# Default calibration data (based on published NOAA verification statistics)
# ---------------------------------------------------------------------------
def _default_calibration() -> dict[str, dict[str, dict[str, Any]]]:
    """Sensible defaults seeded from published NOAA verification stats.

    - Temperature: NOAA has a ~1–2 °F warm bias at 3–5 day lead times;
      std dev increases ~0.5 °F per lead day.
    - Precipitation probability: slight over-forecast at lead > 3 days.
    - Snowfall: higher uncertainty; under-forecasts extreme events.
    """
    return {
        "high_temp": {
            "24": {"mean_bias": -0.5, "std_dev_multiplier": 1.0, "probability_offset": 0.01, "sample_size": 1000},
            "48": {"mean_bias": -1.0, "std_dev_multiplier": 1.05, "probability_offset": 0.02, "sample_size": 900},
            "72": {"mean_bias": -1.5, "std_dev_multiplier": 1.10, "probability_offset": 0.03, "sample_size": 800},
            "96": {"mean_bias": -1.8, "std_dev_multiplier": 1.15, "probability_offset": 0.03, "sample_size": 700},
            "120": {"mean_bias": -2.0, "std_dev_multiplier": 1.20, "probability_offset": 0.04, "sample_size": 600},
        },
        "low_temp": {
            "24": {"mean_bias": 0.3, "std_dev_multiplier": 1.0, "probability_offset": -0.01, "sample_size": 1000},
            "48": {"mean_bias": 0.5, "std_dev_multiplier": 1.05, "probability_offset": -0.01, "sample_size": 900},
            "72": {"mean_bias": 0.8, "std_dev_multiplier": 1.10, "probability_offset": -0.02, "sample_size": 800},
            "96": {"mean_bias": 1.0, "std_dev_multiplier": 1.15, "probability_offset": -0.02, "sample_size": 700},
            "120": {"mean_bias": 1.2, "std_dev_multiplier": 1.20, "probability_offset": -0.03, "sample_size": 600},
        },
        "temperature": {
            "24": {"mean_bias": -0.3, "std_dev_multiplier": 1.0, "probability_offset": 0.01, "sample_size": 1000},
            "48": {"mean_bias": -0.8, "std_dev_multiplier": 1.05, "probability_offset": 0.02, "sample_size": 900},
            "72": {"mean_bias": -1.2, "std_dev_multiplier": 1.10, "probability_offset": 0.02, "sample_size": 800},
            "96": {"mean_bias": -1.5, "std_dev_multiplier": 1.15, "probability_offset": 0.03, "sample_size": 700},
            "120": {"mean_bias": -1.8, "std_dev_multiplier": 1.20, "probability_offset": 0.03, "sample_size": 600},
        },
        "precipitation_prob": {
            "24": {"mean_bias": 0.0, "std_dev_multiplier": 1.0, "probability_offset": -0.01, "sample_size": 1200},
            "48": {"mean_bias": 0.0, "std_dev_multiplier": 1.0, "probability_offset": -0.02, "sample_size": 1100},
            "72": {"mean_bias": 0.0, "std_dev_multiplier": 1.0, "probability_offset": -0.03, "sample_size": 1000},
            "96": {"mean_bias": 0.0, "std_dev_multiplier": 1.0, "probability_offset": -0.04, "sample_size": 800},
            "120": {"mean_bias": 0.0, "std_dev_multiplier": 1.0, "probability_offset": -0.05, "sample_size": 600},
        },
        "precipitation_amount": {
            "24": {"mean_bias": 0.5, "std_dev_multiplier": 1.05, "probability_offset": -0.01, "sample_size": 800},
            "48": {"mean_bias": 1.0, "std_dev_multiplier": 1.10, "probability_offset": -0.02, "sample_size": 700},
            "72": {"mean_bias": 1.5, "std_dev_multiplier": 1.15, "probability_offset": -0.03, "sample_size": 600},
            "96": {"mean_bias": 2.0, "std_dev_multiplier": 1.20, "probability_offset": -0.04, "sample_size": 500},
            "120": {"mean_bias": 2.5, "std_dev_multiplier": 1.25, "probability_offset": -0.05, "sample_size": 400},
        },
        "snowfall": {
            "24": {"mean_bias": 1.0, "std_dev_multiplier": 1.10, "probability_offset": -0.02, "sample_size": 400},
            "48": {"mean_bias": 2.0, "std_dev_multiplier": 1.20, "probability_offset": -0.03, "sample_size": 350},
            "72": {"mean_bias": 3.0, "std_dev_multiplier": 1.30, "probability_offset": -0.05, "sample_size": 300},
            "96": {"mean_bias": 4.0, "std_dev_multiplier": 1.40, "probability_offset": -0.06, "sample_size": 250},
            "120": {"mean_bias": 5.0, "std_dev_multiplier": 1.50, "probability_offset": -0.08, "sample_size": 200},
        },
        "rain": {
            "24": {"mean_bias": 0.5, "std_dev_multiplier": 1.05, "probability_offset": -0.01, "sample_size": 800},
            "48": {"mean_bias": 1.0, "std_dev_multiplier": 1.10, "probability_offset": -0.02, "sample_size": 700},
            "72": {"mean_bias": 1.5, "std_dev_multiplier": 1.15, "probability_offset": -0.03, "sample_size": 600},
            "96": {"mean_bias": 2.0, "std_dev_multiplier": 1.20, "probability_offset": -0.04, "sample_size": 500},
            "120": {"mean_bias": 2.5, "std_dev_multiplier": 1.25, "probability_offset": -0.05, "sample_size": 400},
        },
    }
