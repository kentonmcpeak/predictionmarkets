"""Pull historical NOAA and Polymarket data for backtesting.

NOAA does not archive gridpoint forecasts directly.  This module uses
the observations endpoint for ground-truth and can load cached forecast
snapshots when available.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from config import CITY_GRID_POINTS, GridPoint

logger = logging.getLogger("weather_arb.backtest.historical")


class HistoricalDataPuller:
    """Fetches historical weather data from NOAA observations API."""

    def __init__(self, user_agent: str) -> None:
        self._client = httpx.AsyncClient(
            base_url="https://api.weather.gov",
            headers={
                "User-Agent": f"({user_agent})",
                "Accept": "application/geo+json",
            },
            timeout=30.0,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_observations(
        self,
        station_id: str,
        start: datetime,
        end: datetime,
    ) -> list[dict[str, Any]]:
        """Fetch historical observations from a weather station.

        ``GET /stations/{stationId}/observations``
        with query params ``start`` and ``end`` (ISO 8601).
        """
        observations: list[dict[str, Any]] = []
        params: dict[str, str] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
        }

        try:
            resp = await self._client.get(
                f"/stations/{station_id}/observations",
                params=params,
            )
            resp.raise_for_status()
            data = resp.json()
            features = data.get("features", [])
            for feat in features:
                props = feat.get("properties", {})
                observations.append(
                    {
                        "station": station_id,
                        "timestamp": props.get("timestamp", ""),
                        "temperature_c": _safe_value(props, "temperature"),
                        "max_temp_c": _safe_value(props, "maxTemperatureLast24Hours"),
                        "min_temp_c": _safe_value(props, "minTemperatureLast24Hours"),
                        "precipitation_mm": _safe_value(props, "precipitationLastHour"),
                        "wind_speed_kmh": _safe_value(props, "windSpeed"),
                        "humidity_pct": _safe_value(props, "relativeHumidity"),
                        "description": props.get("textDescription", ""),
                    }
                )
        except httpx.HTTPStatusError as exc:
            logger.warning("Failed to fetch observations for %s: %s", station_id, exc)
        except Exception:
            logger.exception("Error fetching observations for %s", station_id)

        logger.info(
            "Fetched %d observations for %s (%s to %s)",
            len(observations),
            station_id,
            start.date(),
            end.date(),
        )
        return observations

    async def fetch_all_city_observations(
        self,
        start: datetime,
        end: datetime,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch observations for all cities in the lookup table.

        Returns ``{city_name: [observations]}``.
        """
        import asyncio

        results: dict[str, list[dict[str, Any]]] = {}

        # Deduplicate by station_id
        seen_stations: set[str] = set()
        tasks: list[tuple[str, str]] = []
        for city, gp in CITY_GRID_POINTS.items():
            if gp.station_id not in seen_stations:
                seen_stations.add(gp.station_id)
                tasks.append((city, gp.station_id))

        async def _fetch(city: str, station: str) -> None:
            obs = await self.fetch_observations(station, start, end)
            results[city] = obs

        await asyncio.gather(*[_fetch(c, s) for c, s in tasks])
        return results


def _safe_value(props: dict[str, Any], key: str) -> float | None:
    """Safely extract a numeric value from NOAA properties."""
    v = props.get(key, {})
    if isinstance(v, dict):
        return v.get("value")
    return None
