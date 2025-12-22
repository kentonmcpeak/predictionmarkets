"""
Gamma API Client for Polymarket.

The Gamma API provides read-only access to market data, events,
and metadata. This client wraps the REST API with proper error
handling and data parsing.

Endpoints:
- https://gamma-api.polymarket.com/markets
- https://gamma-api.polymarket.com/events
"""

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from polymarket_trader.models import Event, Market

logger = logging.getLogger(__name__)


class GammaAPIError(Exception):
    """Exception raised for Gamma API errors."""
    
    def __init__(self, message: str, status_code: Optional[int] = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class GammaClient:
    """
    Client for Polymarket Gamma API (market data).
    
    The Gamma API is read-only and does not require authentication.
    It provides market discovery, metadata, and current prices.
    
    Usage:
        client = GammaClient()
        markets = client.get_markets(limit=100)
        events = client.get_events()
    """
    
    DEFAULT_HOST = "https://gamma-api.polymarket.com"
    DEFAULT_TIMEOUT = 30
    MAX_RETRIES = 3
    
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        """
        Initialize the Gamma API client.
        
        Args:
            host: API base URL
            timeout: Request timeout in seconds
        """
        self.host = host.rstrip("/")
        self.timeout = timeout
        
        # Set up session with retry logic
        self.session = requests.Session()
        retry_strategy = Retry(
            total=self.MAX_RETRIES,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        
        # Rate limiting
        self._last_request_time = 0.0
        self._min_request_interval = 0.1  # 100ms between requests
    
    def _rate_limit(self) -> None:
        """Implement basic rate limiting."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()
    
    def _request(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Make a GET request to the API.
        
        Args:
            endpoint: API endpoint path
            params: Query parameters
            
        Returns:
            Parsed JSON response
            
        Raises:
            GammaAPIError: On API error
        """
        self._rate_limit()
        
        url = f"{self.host}/{endpoint.lstrip('/')}"
        
        try:
            response = self.session.get(
                url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error: {e}")
            raise GammaAPIError(
                f"API request failed: {e}",
                status_code=e.response.status_code if e.response else None
            )
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {e}")
            raise GammaAPIError(f"Request failed: {e}")
        except ValueError as e:
            logger.error(f"JSON parse error: {e}")
            raise GammaAPIError(f"Invalid JSON response: {e}")
    
    def _parse_market(self, data: Dict[str, Any]) -> Market:
        """Parse API response into Market model."""
        # Extract outcomes and prices
        outcomes = []
        outcome_prices = []
        clob_token_ids = []
        
        # Handle different response formats
        if "tokens" in data:
            # Format with tokens array
            for token in data.get("tokens", []):
                outcomes.append(token.get("outcome", "Unknown"))
                outcome_prices.append(float(token.get("price", 0)))
                clob_token_ids.append(token.get("token_id", ""))
        elif "outcomePrices" in data:
            # Format with outcomePrices string
            price_str = data.get("outcomePrices", "")
            if price_str:
                try:
                    # Parse JSON array string like "[0.48, 0.52]"
                    import json
                    outcome_prices = json.loads(price_str)
                except (json.JSONDecodeError, TypeError):
                    outcome_prices = []
            
            outcomes = data.get("outcomes", ["Yes", "No"])
            
            # Get token IDs
            token_ids_str = data.get("clobTokenIds", "")
            if token_ids_str:
                try:
                    import json
                    clob_token_ids = json.loads(token_ids_str)
                except (json.JSONDecodeError, TypeError):
                    clob_token_ids = []
        else:
            # Default binary market
            outcomes = ["Yes", "No"]
            outcome_prices = []
        
        # Parse dates
        end_date = None
        if data.get("endDate"):
            try:
                end_date = datetime.fromisoformat(
                    data["endDate"].replace("Z", "+00:00")
                )
            except (ValueError, TypeError):
                pass
        
        start_date = None
        if data.get("startDate"):
            try:
                start_date = datetime.fromisoformat(
                    data["startDate"].replace("Z", "+00:00")
                )
            except (ValueError, TypeError):
                pass
        
        return Market(
            id=str(data.get("id", "")),
            question=data.get("question", ""),
            description=data.get("description"),
            condition_id=data.get("conditionId", ""),
            slug=data.get("slug", ""),
            outcomes=outcomes,
            outcome_prices=outcome_prices,
            clob_token_ids=clob_token_ids,
            volume=float(data.get("volume", 0) or 0),
            liquidity=float(data.get("liquidity", 0) or 0),
            start_date=start_date,
            end_date=end_date,
            category=data.get("category"),
            tags=data.get("tags", []) or [],
            resolved=data.get("closed", False) or data.get("resolved", False),
            winning_outcome=data.get("winningOutcome"),
        )
    
    def _parse_event(self, data: Dict[str, Any]) -> Event:
        """Parse API response into Event model."""
        markets = [
            self._parse_market(m) for m in data.get("markets", [])
        ]
        
        end_date = None
        if data.get("endDate"):
            try:
                end_date = datetime.fromisoformat(
                    data["endDate"].replace("Z", "+00:00")
                )
            except (ValueError, TypeError):
                pass
        
        return Event(
            id=str(data.get("id", "")),
            title=data.get("title", ""),
            description=data.get("description"),
            slug=data.get("slug", ""),
            markets=markets,
            end_date=end_date,
            category=data.get("category"),
            tags=data.get("tags", []) or [],
            total_volume=float(data.get("volume", 0) or 0),
            total_liquidity=float(data.get("liquidity", 0) or 0),
        )
    
    def get_markets(
        self,
        limit: int = 100,
        offset: int = 0,
        order: str = "volume",
        ascending: bool = False,
        closed: bool = False,
        active: bool = True,
        liquidity_min: Optional[float] = None,
        volume_min: Optional[float] = None,
        category: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[Market]:
        """
        Get list of markets from Gamma API.
        
        Args:
            limit: Maximum number of markets to return
            offset: Pagination offset
            order: Field to order by (volume, liquidity, etc.)
            ascending: Sort ascending if True
            closed: Include closed markets
            active: Only active (tradeable) markets
            liquidity_min: Minimum liquidity filter
            volume_min: Minimum volume filter
            category: Filter by category
            tag: Filter by tag
            
        Returns:
            List of Market objects
        """
        params: Dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "order": order,
            "ascending": str(ascending).lower(),
            "closed": str(closed).lower(),
        }
        
        if active:
            params["active"] = "true"
        
        if liquidity_min is not None:
            params["liquidity_num_min"] = liquidity_min
        
        if volume_min is not None:
            params["volume_num_min"] = volume_min
        
        if category:
            params["tag_id"] = category
        
        if tag:
            params["related_tags"] = tag
        
        try:
            data = self._request("markets", params)
            
            if isinstance(data, list):
                return [self._parse_market(m) for m in data]
            elif isinstance(data, dict) and "data" in data:
                return [self._parse_market(m) for m in data["data"]]
            else:
                logger.warning(f"Unexpected response format: {type(data)}")
                return []
                
        except GammaAPIError:
            raise
        except Exception as e:
            logger.error(f"Error fetching markets: {e}")
            raise GammaAPIError(f"Failed to fetch markets: {e}")
    
    def get_market(self, market_id: str) -> Optional[Market]:
        """
        Get a single market by ID.
        
        Args:
            market_id: Market identifier
            
        Returns:
            Market object or None if not found
        """
        try:
            data = self._request(f"markets/{market_id}")
            return self._parse_market(data)
        except GammaAPIError as e:
            if e.status_code == 404:
                return None
            raise
    
    def get_market_by_slug(self, slug: str) -> Optional[Market]:
        """
        Get a market by its URL slug.
        
        Args:
            slug: Market slug (e.g., "will-bitcoin-hit-100k")
            
        Returns:
            Market object or None if not found
        """
        try:
            params = {"slug": slug}
            data = self._request("markets", params)
            
            if isinstance(data, list) and data:
                return self._parse_market(data[0])
            elif isinstance(data, dict) and data:
                return self._parse_market(data)
            return None
            
        except GammaAPIError as e:
            if e.status_code == 404:
                return None
            raise
    
    def get_market_by_condition_id(self, condition_id: str) -> Optional[Market]:
        """
        Get a market by its condition ID.
        
        Args:
            condition_id: Market condition ID
            
        Returns:
            Market object or None if not found
        """
        try:
            params = {"condition_ids": condition_id}
            data = self._request("markets", params)
            
            if isinstance(data, list) and data:
                return self._parse_market(data[0])
            return None
            
        except GammaAPIError as e:
            if e.status_code == 404:
                return None
            raise
    
    def get_events(
        self,
        limit: int = 100,
        offset: int = 0,
        order: str = "volume",
        ascending: bool = False,
        active: bool = True,
    ) -> List[Event]:
        """
        Get list of events from Gamma API.
        
        Args:
            limit: Maximum number of events
            offset: Pagination offset
            order: Field to order by
            ascending: Sort ascending if True
            active: Only active events
            
        Returns:
            List of Event objects
        """
        params = {
            "limit": limit,
            "offset": offset,
            "order": order,
            "ascending": str(ascending).lower(),
        }
        
        if active:
            params["active"] = "true"
        
        try:
            data = self._request("events", params)
            
            if isinstance(data, list):
                return [self._parse_event(e) for e in data]
            elif isinstance(data, dict) and "data" in data:
                return [self._parse_event(e) for e in data["data"]]
            else:
                return []
                
        except GammaAPIError:
            raise
        except Exception as e:
            logger.error(f"Error fetching events: {e}")
            raise GammaAPIError(f"Failed to fetch events: {e}")
    
    def get_event(self, event_id: str) -> Optional[Event]:
        """
        Get a single event by ID.
        
        Args:
            event_id: Event identifier
            
        Returns:
            Event object or None if not found
        """
        try:
            data = self._request(f"events/{event_id}")
            return self._parse_event(data)
        except GammaAPIError as e:
            if e.status_code == 404:
                return None
            raise
    
    def get_all_active_markets(
        self,
        min_liquidity: float = 100.0,
        batch_size: int = 100,
    ) -> List[Market]:
        """
        Fetch all active markets with pagination.
        
        Args:
            min_liquidity: Minimum liquidity threshold
            batch_size: Markets per request
            
        Returns:
            List of all active markets
        """
        all_markets: List[Market] = []
        offset = 0
        
        while True:
            markets = self.get_markets(
                limit=batch_size,
                offset=offset,
                liquidity_min=min_liquidity,
                closed=False,
                active=True,
            )
            
            if not markets:
                break
            
            all_markets.extend(markets)
            
            if len(markets) < batch_size:
                break
            
            offset += batch_size
            
            # Safety limit
            if offset > 10000:
                logger.warning("Reached safety limit of 10000 markets")
                break
        
        logger.info(f"Fetched {len(all_markets)} active markets")
        return all_markets
    
    def search_markets(
        self,
        query: str,
        limit: int = 20,
    ) -> List[Market]:
        """
        Search markets by question text.
        
        Note: Gamma API doesn't have a search endpoint,
        so this fetches markets and filters client-side.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            Matching markets
        """
        # Fetch a large batch and filter
        markets = self.get_markets(limit=500, closed=False)
        
        query_lower = query.lower()
        matching = [
            m for m in markets
            if query_lower in m.question.lower()
            or (m.description and query_lower in m.description.lower())
        ]
        
        return matching[:limit]
