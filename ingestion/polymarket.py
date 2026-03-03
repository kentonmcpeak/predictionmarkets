"""Polymarket CLOB API client for weather market discovery and price fetching.

Wraps the ``py-clob-client`` SDK and the REST API to discover weather-related
markets, fetch order books, and get current prices.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from pydantic import BaseModel

from config import WEATHER_KEYWORDS

logger = logging.getLogger("weather_arb.polymarket")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
class MarketToken(BaseModel):
    """A single outcome token within a market."""

    token_id: str
    outcome: str  # "Yes" or "No"
    price: float = 0.0


class Market(BaseModel):
    """A Polymarket market (condition)."""

    condition_id: str
    question: str
    description: str = ""
    tokens: list[MarketToken] = []
    active: bool = True
    closed: bool = False
    end_date_iso: str = ""
    slug: str = ""
    liquidity: float = 0.0
    volume: float = 0.0


class OrderBookLevel(BaseModel):
    price: float
    size: float


class OrderBook(BaseModel):
    """Order book snapshot for a single token."""

    token_id: str
    bids: list[OrderBookLevel] = []
    asks: list[OrderBookLevel] = []

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def spread(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return round(self.best_ask - self.best_bid, 4)
        return None

    @property
    def midpoint(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return round((self.best_bid + self.best_ask) / 2, 4)
        return None

    @property
    def total_liquidity(self) -> float:
        bid_liq = sum(l.price * l.size for l in self.bids)
        ask_liq = sum(l.price * l.size for l in self.asks)
        return round(bid_liq + ask_liq, 2)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class PolymarketClient:
    """Client for discovering weather markets on Polymarket."""

    def __init__(self, clob_host: str = "https://clob.polymarket.com") -> None:
        self._host = clob_host.rstrip("/")
        self._client = httpx.Client(
            base_url=self._host,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )

    def close(self) -> None:
        self._client.close()

    # -- market discovery ----------------------------------------------------

    def get_markets(self, next_cursor: str = "") -> tuple[list[Market], str]:
        """Fetch a page of markets from the CLOB API.

        Returns ``(markets, next_cursor)``.  Pass ``next_cursor`` to paginate.
        """
        params: dict[str, Any] = {}
        if next_cursor:
            params["next_cursor"] = next_cursor

        resp = self._client.get("/markets", params=params)
        resp.raise_for_status()
        body = resp.json()

        markets: list[Market] = []
        raw_data = body if isinstance(body, list) else body.get("data", body.get("markets", []))
        if isinstance(raw_data, list):
            for m in raw_data:
                markets.append(_parse_market(m))

        cursor = ""
        if isinstance(body, dict):
            cursor = body.get("next_cursor", "")

        return markets, cursor

    def get_all_markets(self, max_pages: int = 20) -> list[Market]:
        """Paginate through all markets (up to *max_pages* pages)."""
        all_markets: list[Market] = []
        cursor = ""
        for _ in range(max_pages):
            page, cursor = self.get_markets(cursor)
            all_markets.extend(page)
            if not cursor or cursor == "LTE=":
                break
        logger.info("Fetched %d total markets from Polymarket", len(all_markets))
        return all_markets

    def get_weather_markets(self, max_pages: int = 20) -> list[Market]:
        """Return only markets whose question or description match weather keywords."""
        all_mkts = self.get_all_markets(max_pages)
        weather = [m for m in all_mkts if _is_weather_market(m.question, m.description)]
        logger.info("Found %d weather-related markets", len(weather))
        return weather

    # -- order book & prices -------------------------------------------------

    def get_order_book(self, token_id: str) -> OrderBook:
        """Fetch order book for a single token."""
        resp = self._client.get("/book", params={"token_id": token_id})
        resp.raise_for_status()
        data = resp.json()
        return _parse_order_book(token_id, data)

    def get_price(self, token_id: str, side: str = "BUY") -> float | None:
        """Fetch current best price for a token/side."""
        resp = self._client.get("/price", params={"token_id": token_id, "side": side})
        resp.raise_for_status()
        data = resp.json()
        price = data.get("price")
        return float(price) if price is not None else None

    def check_connection(self) -> bool:
        """Verify the CLOB API is reachable."""
        try:
            resp = self._client.get("/time")
            return resp.status_code == 200
        except httpx.RequestError:
            return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_weather_market(question: str, description: str) -> bool:
    """Check if a market's question or description matches weather keywords."""
    text = f"{question} {description}".lower()
    return any(kw in text for kw in WEATHER_KEYWORDS)


def _parse_market(raw: dict[str, Any]) -> Market:
    """Parse raw JSON market object into a Market model."""
    tokens: list[MarketToken] = []
    for t in raw.get("tokens", []):
        tokens.append(
            MarketToken(
                token_id=t.get("token_id", ""),
                outcome=t.get("outcome", ""),
                price=float(t.get("price", 0)),
            )
        )

    return Market(
        condition_id=raw.get("condition_id", ""),
        question=raw.get("question", ""),
        description=raw.get("description", ""),
        tokens=tokens,
        active=raw.get("active", True),
        closed=raw.get("closed", False),
        end_date_iso=raw.get("end_date_iso", ""),
        slug=raw.get("market_slug", raw.get("slug", "")),
        liquidity=float(raw.get("liquidity", 0)),
        volume=float(raw.get("volume", 0)),
    )


def _parse_order_book(token_id: str, data: dict[str, Any]) -> OrderBook:
    """Parse raw order book JSON into an OrderBook model."""
    bids = [
        OrderBookLevel(price=float(b.get("price", 0)), size=float(b.get("size", 0)))
        for b in data.get("bids", [])
    ]
    asks = [
        OrderBookLevel(price=float(a.get("price", 0)), size=float(a.get("size", 0)))
        for a in data.get("asks", [])
    ]
    # Sort bids descending, asks ascending
    bids.sort(key=lambda l: l.price, reverse=True)
    asks.sort(key=lambda l: l.price)
    return OrderBook(token_id=token_id, bids=bids, asks=asks)
