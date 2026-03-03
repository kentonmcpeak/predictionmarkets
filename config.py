"""Configuration and constants for the weather latency arbitrage system."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

# ---------------------------------------------------------------------------
# Risk constants — hardcoded, non-negotiable
# ---------------------------------------------------------------------------
MAX_POSITION_SINGLE_MARKET: float = 0.10  # Never >10% of bankroll in one contract
MAX_TOTAL_EXPOSURE: float = 0.50  # Never >50% of bankroll deployed
MAX_DAILY_LOSS: float = 0.05  # Stop trading after 5% daily drawdown
MAX_DRAWDOWN_TOTAL: float = 0.15  # Kill switch at 15% total drawdown
MIN_BANKROLL: float = 50.0  # Stop trading below $50

# ---------------------------------------------------------------------------
# NOAA update schedule (UTC hours)
# ---------------------------------------------------------------------------
NOAA_UPDATE_HOURS: list[int] = [0, 6, 12, 18]

# ---------------------------------------------------------------------------
# Weather keywords for Polymarket market filtering
# ---------------------------------------------------------------------------
WEATHER_KEYWORDS: list[str] = [
    "temperature",
    "snow",
    "rain",
    "precipitation",
    "hurricane",
    "heat wave",
    "heatwave",
    "freeze",
    "frost",
    "wind",
    "storm",
    "tornado",
    "flood",
    "weather",
    "degrees",
    "°f",
    "°c",
    "fahrenheit",
    "celsius",
    "blizzard",
    "drought",
    "cold front",
    "warm front",
    "ice storm",
    "thunderstorm",
    "rainfall",
    "snowfall",
    "high temp",
    "low temp",
]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "trades.db"
CALIBRATION_PATH = DATA_DIR / "calibration.json"
LOG_DIR = BASE_DIR / "logs"


# ---------------------------------------------------------------------------
# City → NOAA grid point mapping
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GridPoint:
    """NOAA Weather Forecast Office grid point coordinates."""

    office: str
    grid_x: int
    grid_y: int
    station_id: str
    display_name: str


CITY_GRID_POINTS: dict[str, GridPoint] = {
    "new york": GridPoint("OKX", 33, 37, "KNYC", "New York, NY"),
    "nyc": GridPoint("OKX", 33, 37, "KNYC", "New York, NY"),
    "los angeles": GridPoint("LOX", 154, 44, "KLAX", "Los Angeles, CA"),
    "la": GridPoint("LOX", 154, 44, "KLAX", "Los Angeles, CA"),
    "chicago": GridPoint("LOT", 65, 76, "KORD", "Chicago, IL"),
    "houston": GridPoint("HGX", 65, 97, "KIAH", "Houston, TX"),
    "phoenix": GridPoint("PSR", 159, 57, "KPHX", "Phoenix, AZ"),
    "philadelphia": GridPoint("PHI", 49, 75, "KPHL", "Philadelphia, PA"),
    "san antonio": GridPoint("EWX", 38, 98, "KSAT", "San Antonio, TX"),
    "san diego": GridPoint("SGX", 55, 17, "KSAN", "San Diego, CA"),
    "dallas": GridPoint("FWD", 84, 108, "KDFW", "Dallas, TX"),
    "miami": GridPoint("MFL", 110, 50, "KMIA", "Miami, FL"),
    "atlanta": GridPoint("FFC", 50, 86, "KATL", "Atlanta, GA"),
    "boston": GridPoint("BOX", 71, 90, "KBOS", "Boston, MA"),
    "seattle": GridPoint("SEW", 124, 67, "KSEA", "Seattle, WA"),
    "denver": GridPoint("BOU", 62, 60, "KDEN", "Denver, CO"),
    "nashville": GridPoint("OHX", 54, 33, "KBNA", "Nashville, TN"),
    "portland": GridPoint("PQR", 112, 103, "KPDX", "Portland, OR"),
    "las vegas": GridPoint("VEF", 126, 97, "KLAS", "Las Vegas, NV"),
    "detroit": GridPoint("DTX", 65, 33, "KDTW", "Detroit, MI"),
    "minneapolis": GridPoint("MPX", 107, 71, "KMSP", "Minneapolis, MN"),
    "st. louis": GridPoint("LSX", 83, 74, "KSTL", "St. Louis, MO"),
    "st louis": GridPoint("LSX", 83, 74, "KSTL", "St. Louis, MO"),
    "washington": GridPoint("LWX", 97, 71, "KDCA", "Washington, DC"),
    "dc": GridPoint("LWX", 97, 71, "KDCA", "Washington, DC"),
    "washington dc": GridPoint("LWX", 97, 71, "KDCA", "Washington, DC"),
}

# Deduplicated set of unique grid points for polling
UNIQUE_GRID_POINTS: list[GridPoint] = list(
    {(gp.office, gp.grid_x, gp.grid_y): gp for gp in CITY_GRID_POINTS.values()}.values()
)


# ---------------------------------------------------------------------------
# Settings (loaded from environment / .env)
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Polymarket
    polymarket_api_key: str = ""
    polymarket_secret: str = ""
    private_key: str = ""
    clob_host: str = "https://clob.polymarket.com"
    chain_id: int = 137

    # NOAA
    noaa_user_agent: str = "weather-arb (contact@example.com)"

    # Trading
    bankroll: float = 500.0
    edge_threshold: float = 0.08
    dry_run: bool = True
    poll_interval_seconds: int = 300

    # Logging
    log_level: str = "INFO"
    log_file: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def setup_logging(settings: Settings) -> logging.Logger:
    """Configure logging for the application."""
    logger = logging.getLogger("weather_arb")
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if settings.log_file:
        log_path = Path(settings.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
