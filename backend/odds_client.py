"""
odds_client.py — The Odds API wrapper
======================================
All HTTP communication with api.the-odds-api.com lives here.
The rest of the codebase never calls requests directly — it
goes through this module so:
  - Rate limit logic is in one place
  - Retry / error handling is consistent
  - Easy to mock in tests (just mock OddsClient)
  - Easy to swap data source later

API docs: https://the-odds-api.com/liveapi/guides/v4/
"""

import time
import logging
import requests
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# These map to The Odds API's sport key strings.
# Keep this as the single source of truth for supported sports.
# ─────────────────────────────────────────────────────────────

SUPPORTED_SPORTS: dict[str, str] = {
    "americanfootball_nfl": "NFL",
    "basketball_nba":       "NBA",
    "baseball_mlb":         "MLB",
    "icehockey_nhl":        "NHL",
    "soccer_epl":           "EPL (Premier League)",
}

MARKETS = ["h2h", "spreads", "totals"]

BASE_URL = "https://api.the-odds-api.com/v4"


# ─────────────────────────────────────────────────────────────
# DATACLASS — wraps an API response alongside quota info
# ─────────────────────────────────────────────────────────────

@dataclass
class OddsResponse:
    data: list | dict            # parsed JSON body
    requests_used: int = 0
    requests_remaining: int = 0


@dataclass
class QuotaState:
    """Tracks rolling API credit usage so we don't blow the quota."""
    used: int = 0
    remaining: int = 9999        # pessimistic default until first real response
    stop_threshold: int = 25     # stop all calls if remaining drops below this


# ─────────────────────────────────────────────────────────────
# CLIENT CLASS
# ─────────────────────────────────────────────────────────────

class OddsClient:
    """
    Thin wrapper around The Odds API v4.

    Usage:
        client = OddsClient(api_key="...", target_book="fanduel")
        events = client.get_odds("americanfootball_nfl", market="h2h")
    """

    def __init__(
        self,
        api_key: str,
        target_book: str = "fanduel",
        regions: str = "us,uk,eu,au",
        odds_format: str = "decimal",
        sleep_between_calls: float = 0.35,
        max_events_per_sport: Optional[int] = None,
    ):
        self.api_key = api_key
        self.target_book = target_book.lower()
        self.regions = regions
        self.odds_format = odds_format
        self.sleep_between_calls = sleep_between_calls
        self.max_events_per_sport = max_events_per_sport
        self.quota = QuotaState()

    # ── Internal HTTP helper ───────────────────────────────

    def _get(self, path: str, extra_params: dict = None) -> OddsResponse:
        """
        Make a GET request to the API.
        Raises requests.HTTPError on 4xx/5xx.
        Sleeps after each call to respect rate limits.
        """
        params = {"apiKey": self.api_key, **(extra_params or {})}
        url = f"{BASE_URL}/{path}"

        resp = requests.get(url, params=params, timeout=25)
        resp.raise_for_status()

        # Parse quota headers sent back by the API
        used      = int(resp.headers.get("x-requests-used",      0))
        remaining = int(resp.headers.get("x-requests-remaining", self.quota.remaining))
        self.quota.used      = used
        self.quota.remaining = remaining

        logger.info(f"[OddsAPI] {path} | used={used} remaining={remaining}")
        time.sleep(self.sleep_between_calls)

        return OddsResponse(data=resp.json(), requests_used=used, requests_remaining=remaining)

    # ── Public methods ─────────────────────────────────────

    def is_quota_ok(self) -> bool:
        """Returns False when we're too close to the credit limit."""
        return self.quota.remaining > self.quota.stop_threshold

    def get_active_sports(self) -> list[dict]:
        """
        Fetch all currently active sports from the API and filter
        to only the ones we support (NFL, NBA, MLB, NHL, EPL).
        """
        resp = self._get("sports")
        active = [
            s for s in resp.data
            if s.get("active") and s["key"] in SUPPORTED_SPORTS
        ]
        # Stable order by group then title
        active.sort(key=lambda x: (x.get("group", ""), x.get("title", "")))
        return active

    def get_odds(self, sport_key: str, market: str) -> list[dict]:
        """
        Fetch event odds for a sport + market combination.
        Returns a list of event dicts, each with a 'bookmakers' list.

        The target book (e.g. FanDuel) is always included in the regions
        even if it's US-only — the 'us' region covers it.
        """
        if not self.is_quota_ok():
            logger.warning("Quota low — skipping fetch to preserve credits.")
            return []

        try:
            resp = self._get(
                f"sports/{sport_key}/odds",
                extra_params={
                    "regions":    self.regions,
                    "markets":    market,
                    "oddsFormat": self.odds_format,
                }
            )
        except requests.HTTPError as e:
            # Log and skip rather than crashing the whole run
            logger.error(f"[OddsAPI] HTTP error for {sport_key}/{market}: {e}")
            return []

        events = resp.data
        if self.max_events_per_sport:
            events = events[:self.max_events_per_sport]

        return events