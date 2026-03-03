"""Parse Polymarket contract questions into structured weather queries.

Extracts location, weather metric, threshold, comparison operator, and
target date from free-text contract questions so they can be mapped to
NOAA forecast data.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel

from config import CITY_GRID_POINTS, GridPoint

logger = logging.getLogger("weather_arb.parser")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class WeatherMetric(str, Enum):
    HIGH_TEMP = "high_temp"
    LOW_TEMP = "low_temp"
    TEMPERATURE = "temperature"
    PRECIPITATION_PROB = "precipitation_prob"
    PRECIPITATION_AMOUNT = "precipitation_amount"
    SNOWFALL = "snowfall"
    RAIN = "rain"


class Comparison(str, Enum):
    ABOVE = "above"
    BELOW = "below"
    AT_LEAST = "at_least"


# ---------------------------------------------------------------------------
# Parsed result
# ---------------------------------------------------------------------------
class WeatherQuery(BaseModel):
    """Structured weather query extracted from a contract question."""

    original_question: str
    location: str  # normalised key into CITY_GRID_POINTS
    metric: WeatherMetric
    threshold: float
    threshold_unit: str  # "F", "C", "inches", "mm", "%"
    comparison: Comparison
    target_date: date | None = None
    grid_point: GridPoint | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_weather_contract(
    question: str,
    description: str = "",
) -> WeatherQuery | None:
    """Parse a contract question into a :class:`WeatherQuery`.

    Returns ``None`` if the question cannot be unambiguously parsed.

    Examples
    --------
    >>> q = "Will NYC high temp exceed 75°F on March 10?"
    >>> r = parse_weather_contract(q)
    >>> r.location
    'nyc'
    >>> r.metric
    <WeatherMetric.HIGH_TEMP: 'high_temp'>
    >>> r.threshold
    75.0
    """
    text = f"{question} {description}"
    location = _extract_location(text)
    if location is None:
        logger.debug("Could not extract location from: %s", question)
        return None

    metric = _extract_metric(text)
    if metric is None:
        logger.debug("Could not extract metric from: %s", question)
        return None

    threshold_result = _extract_threshold(text)
    if threshold_result is None:
        logger.debug("Could not extract threshold from: %s", question)
        return None
    threshold, unit = threshold_result

    comparison = _extract_comparison(text)
    target_date = _extract_date(text)
    grid_point = CITY_GRID_POINTS.get(location)

    return WeatherQuery(
        original_question=question,
        location=location,
        metric=metric,
        threshold=threshold,
        threshold_unit=unit,
        comparison=comparison,
        target_date=target_date,
        grid_point=grid_point,
    )


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

# Build a regex that matches any known city name (longest-first to avoid
# partial matches like "la" matching inside "Atlanta").
_CITY_NAMES = sorted(CITY_GRID_POINTS.keys(), key=len, reverse=True)
_CITY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in _CITY_NAMES) + r")\b",
    re.IGNORECASE,
)


def _extract_location(text: str) -> str | None:
    """Extract and normalise a city name from *text*."""
    m = _CITY_PATTERN.search(text)
    if m:
        return m.group(1).lower()
    return None


# Metric patterns (order matters – more specific first)
_METRIC_PATTERNS: list[tuple[re.Pattern[str], WeatherMetric]] = [
    (re.compile(r"\bhigh\s+temp", re.I), WeatherMetric.HIGH_TEMP),
    (re.compile(r"\blow\s+temp", re.I), WeatherMetric.LOW_TEMP),
    (re.compile(r"\bmax(?:imum)?\s+temp", re.I), WeatherMetric.HIGH_TEMP),
    (re.compile(r"\bmin(?:imum)?\s+temp", re.I), WeatherMetric.LOW_TEMP),
    (re.compile(r"\bsnow(?:fall)?", re.I), WeatherMetric.SNOWFALL),
    (re.compile(r"\brain(?:fall)?", re.I), WeatherMetric.RAIN),
    (re.compile(r"\bprecipitation\b", re.I), WeatherMetric.PRECIPITATION_AMOUNT),
    (re.compile(r"\btemp(?:erature)?\b", re.I), WeatherMetric.TEMPERATURE),
    (re.compile(r"\bdegrees\b", re.I), WeatherMetric.TEMPERATURE),
    (re.compile(r"°[FC]", re.I), WeatherMetric.TEMPERATURE),
]


def _extract_metric(text: str) -> WeatherMetric | None:
    for pat, metric in _METRIC_PATTERNS:
        if pat.search(text):
            return metric
    return None


# Threshold: number followed by unit (handles "75°F", "100 degrees F", "6 inches")
_THRESHOLD_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(°?\s*[FfCc](?:ahrenheit|elsius)?|degrees\s+[FfCc](?:ahrenheit|elsius)?|inch(?:es)?|in\b|mm|cm|%)",
    re.IGNORECASE,
)


def _extract_threshold(text: str) -> tuple[float, str] | None:
    m = _THRESHOLD_PATTERN.search(text)
    if not m:
        return None
    value = float(m.group(1))
    raw_unit = m.group(2).strip().lower()
    # Normalise units
    if raw_unit.startswith("°"):
        raw_unit = raw_unit.lstrip("°").strip()
    if raw_unit.startswith("degrees"):
        raw_unit = raw_unit.replace("degrees", "").strip()
    if raw_unit in ("f", "fahrenheit"):
        unit = "F"
    elif raw_unit in ("c", "celsius"):
        unit = "C"
    elif raw_unit in ("inch", "inches", "in"):
        unit = "inches"
    elif raw_unit == "mm":
        unit = "mm"
    elif raw_unit == "cm":
        unit = "cm"
    elif raw_unit == "%":
        unit = "%"
    else:
        unit = raw_unit.upper()
    return value, unit


_ABOVE_WORDS = re.compile(
    r"\b(exceed|exceeds|above|over|higher\s+than|more\s+than|greater\s+than|surpass|top|at\s+least)\b",
    re.IGNORECASE,
)
_BELOW_WORDS = re.compile(
    r"\b(below|under|lower\s+than|less\s+than|fewer\s+than|drop\s+below|fall\s+below)\b",
    re.IGNORECASE,
)


def _extract_comparison(text: str) -> Comparison:
    if _BELOW_WORDS.search(text):
        return Comparison.BELOW
    if _ABOVE_WORDS.search(text):
        return Comparison.ABOVE
    # Default to ABOVE (most contracts ask "will X exceed Y?")
    return Comparison.ABOVE


# Date patterns
_MONTH_NAMES = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_PATTERN = re.compile(
    r"\b(" + "|".join(_MONTH_NAMES.keys()) + r")\w*\.?\s+(\d{1,2})(?:\s*,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_SLASH_DATE_PATTERN = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")


def _extract_date(text: str) -> date | None:
    # "March 10" / "March 10, 2026"
    m = _MONTH_PATTERN.search(text)
    if m:
        month_str = m.group(1).lower()[:3]
        month = _MONTH_NAMES.get(month_str)
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else datetime.now().year
        if month:
            try:
                return date(year, month, day)
            except ValueError:
                pass

    # "3/10" or "3/10/2026"
    m = _SLASH_DATE_PATTERN.search(text)
    if m:
        month = int(m.group(1))
        day = int(m.group(2))
        year_str = m.group(3)
        if year_str:
            year = int(year_str)
            if year < 100:
                year += 2000
        else:
            year = datetime.now().year
        try:
            return date(year, month, day)
        except ValueError:
            pass

    return None
