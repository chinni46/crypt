import os
import logging
from typing import Dict, Any, List, Optional

import requests

logger = logging.getLogger(__name__)


class CryptoPanicClient:
    """Minimal client for the CryptoPanic API.

    Notes:
        - You must set CRYPTOPANIC_API_KEY in your environment for authenticated requests.
        - This is intentionally minimal and focuses on news relevant to crypto assets.
    """

    BASE_URL = "https://cryptopanic.com/api/v1"

    def __init__(self, api_key: Optional[str] = None, session: Optional[requests.Session] = None) -> None:
        self.api_key = api_key or os.getenv("CRYPTOPANIC_API_KEY")
        self.session = session or requests.Session()

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.BASE_URL}{endpoint}"
        params = params or {}
        if self.api_key:
            params.setdefault("auth_token", self.api_key)

        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def fetch_news(
        self,
        currencies: Optional[List[str]] = None,
        kind: str = "news",
        public: bool = True,
        filter_positive: bool = False,
        filter_negative: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch recent news from CryptoPanic.

        Args:
            currencies: List of symbols, e.g. ["BTC", "ETH"]. If None, global news.
            kind: 'news', 'media' or 'all'.
            public: Whether to use the public endpoint.
            filter_positive: If True, request only positive scores (CryptoPanic bias).
            filter_negative: If True, request only negative scores.
            limit: Max items to fetch (CryptoPanic paginates; we just cap client-side).
        """
        endpoint = "/posts/" if public else "/posts/"
        params: Dict[str, Any] = {
            "kind": kind,
        }
        if currencies:
            params["currencies"] = ",".join(currencies)
        if filter_positive:
            params["filter"] = "positive"
        if filter_negative:
            params["filter"] = "negative"

        data = self._get(endpoint, params)
        results = data.get("results", [])
        if limit and len(results) > limit:
            results = results[:limit]
        return results
