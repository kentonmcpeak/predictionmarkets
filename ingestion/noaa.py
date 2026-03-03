"""NOAA Weather API client for forecast data ingestion.

Fetches raw quantitative forecast data from api.weather.gov the moment it
publishes.  NOAA updates forecast grids roughly every 6 hours (00Z, 06Z,
12Z, 18Z).  This client polls multiple grid points concurrently, caches
the previous state for diffing, and logs every pull with a response hash
for auditability.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel

logger = logging.getLogger("weather_arb.noaa")

NOAA_BASE_URL = "https://api.weather.gov"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
class ForecastValue(BaseModel):
    """A single time-series value from NOAA gridpoint data."""

    valid_time: str  # ISO 8601 with duration e.g. "2024-03-10T08:00:00+00:00/PT6H"
    value: float | None = None


class GridpointRaw(BaseModel):
    """Parsed quantitative gridpoint forecast data."""

    office: str
    grid_x: int
    grid_y: int
    fetched_at: datetime
    response_hash: str

    temperature: list[ForecastValue] = []
    max_temperature: list[ForecastValue] = []
    min_temperature: list[ForecastValue] = []
    probability_of_precipitation: list[ForecastValue] = []
    quantitative_precipitation: list[ForecastValue] = []
    snowfall_amount: list[ForecastValue] = []


class Observation(BaseModel):
    """Latest station observation (current conditions)."""

    station_id: str
    timestamp: str
    temperature_c: float | None = None
    wind_speed_kmh: float | None = None
    humidity_pct: float | None = None
    description: str = ""


@dataclass
class ForecastChange:
    """Describes a change detected between two forecast snapshots."""

    field_name: str
    valid_time: str
    old_value: float | None
    new_value: float | None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class NOAAClient:
    """Async client for the NOAA Weather API (api.weather.gov)."""

    def __init__(self, user_agent: str, *, base_url: str = NOAA_BASE_URL) -> None:
        self._base_url = base_url
        self._user_agent = user_agent
        self._client: httpx.AsyncClient | None = None
        # Cache: "OFFICE/gridX,gridY" → last GridpointRaw
        self._cache: dict[str, GridpointRaw] = {}

    # -- lifecycle -----------------------------------------------------------

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "User-Agent": f"({self._user_agent})",
                    "Accept": "application/geo+json",
                },
                timeout=30.0,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # -- low-level -----------------------------------------------------------

    async def _get(self, path: str, *, retries: int = 3) -> dict[str, Any]:
        """GET with exponential back-off retry."""
        client = await self._ensure_client()
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                resp = await client.get(path)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning("NOAA GET %s attempt %d failed: %s – retrying in %ds", path, attempt + 1, exc, wait)
                await asyncio.sleep(wait)
        raise RuntimeError(f"NOAA request failed after {retries} attempts: {last_exc}")

    # -- public API ----------------------------------------------------------

    async def get_gridpoint_raw(
        self, office: str, grid_x: int, grid_y: int
    ) -> GridpointRaw:
        """Fetch raw quantitative gridpoint data.

        ``GET /gridpoints/{office}/{gridX},{gridY}``
        """
        path = f"/gridpoints/{office}/{grid_x},{grid_y}"
        data = await self._get(path)
        props = data.get("properties", {})

        def _parse_values(key: str) -> list[ForecastValue]:
            layer = props.get(key, {})
            return [
                ForecastValue(valid_time=v.get("validTime", ""), value=v.get("value"))
                for v in layer.get("values", [])
            ]

        raw = GridpointRaw(
            office=office,
            grid_x=grid_x,
            grid_y=grid_y,
            fetched_at=datetime.now(timezone.utc),
            response_hash=_response_hash(props),
            temperature=_parse_values("temperature"),
            max_temperature=_parse_values("maxTemperature"),
            min_temperature=_parse_values("minTemperature"),
            probability_of_precipitation=_parse_values("probabilityOfPrecipitation"),
            quantitative_precipitation=_parse_values("quantitativePrecipitation"),
            snowfall_amount=_parse_values("snowfallAmount"),
        )

        cache_key = f"{office}/{grid_x},{grid_y}"
        logger.info(
            "NOAA pull | %s | hash=%s | ts=%s",
            cache_key,
            raw.response_hash[:12],
            raw.fetched_at.isoformat(),
        )
        self._cache[cache_key] = raw
        return raw

    async def get_gridpoint_forecast(
        self, office: str, grid_x: int, grid_y: int
    ) -> list[dict[str, Any]]:
        """Fetch 12-hour forecast periods.

        ``GET /gridpoints/{office}/{gridX},{gridY}/forecast``

        Returns the raw ``periods`` list.
        """
        path = f"/gridpoints/{office}/{grid_x},{grid_y}/forecast"
        data = await self._get(path)
        return data.get("properties", {}).get("periods", [])

    async def get_latest_observation(self, station_id: str) -> Observation:
        """Fetch latest observation from a weather station.

        ``GET /stations/{stationId}/observations/latest``
        """
        path = f"/stations/{station_id}/observations/latest"
        data = await self._get(path)
        props = data.get("properties", {})

        def _val(key: str) -> float | None:
            v = props.get(key, {})
            if isinstance(v, dict):
                return v.get("value")
            return None

        return Observation(
            station_id=station_id,
            timestamp=props.get("timestamp", ""),
            temperature_c=_val("temperature"),
            wind_speed_kmh=_val("windSpeed"),
            humidity_pct=_val("relativeHumidity"),
            description=props.get("textDescription", ""),
        )

    async def poll_all_cities(
        self,
        grid_points: list[Any],
    ) -> dict[str, GridpointRaw]:
        """Concurrently fetch gridpoint data for a list of *GridPoint* objects.

        ``grid_points`` should each have ``office``, ``grid_x``, ``grid_y`` attrs.

        Returns mapping ``"OFFICE/gridX,gridY"`` → ``GridpointRaw``.
        """
        results: dict[str, GridpointRaw] = {}

        async def _fetch(gp: Any) -> None:
            try:
                raw = await self.get_gridpoint_raw(gp.office, gp.grid_x, gp.grid_y)
                key = f"{gp.office}/{gp.grid_x},{gp.grid_y}"
                results[key] = raw
            except Exception:
                logger.exception("Failed to fetch grid point %s/%s,%s", gp.office, gp.grid_x, gp.grid_y)

        await asyncio.gather(*[_fetch(gp) for gp in grid_points])
        return results

    # -- diffing -------------------------------------------------------------

    def detect_changes(
        self, old: GridpointRaw, new: GridpointRaw
    ) -> list[ForecastChange]:
        """Compare two forecast snapshots and return a list of changes."""
        changes: list[ForecastChange] = []
        for field_name in (
            "temperature",
            "max_temperature",
            "min_temperature",
            "probability_of_precipitation",
            "quantitative_precipitation",
            "snowfall_amount",
        ):
            old_vals = {v.valid_time: v.value for v in getattr(old, field_name)}
            new_vals = {v.valid_time: v.value for v in getattr(new, field_name)}
            all_times = set(old_vals) | set(new_vals)
            for t in all_times:
                ov = old_vals.get(t)
                nv = new_vals.get(t)
                if ov != nv:
                    changes.append(ForecastChange(field_name=field_name, valid_time=t, old_value=ov, new_value=nv))
        return changes

    def get_cached(self, office: str, grid_x: int, grid_y: int) -> GridpointRaw | None:
        """Return cached forecast if available."""
        return self._cache.get(f"{office}/{grid_x},{grid_y}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _response_hash(props: dict[str, Any]) -> str:
    """SHA-256 hash of the properties dict for audit logging."""
    raw = json.dumps(props, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()
