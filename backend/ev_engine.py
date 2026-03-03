"""
ev_engine.py — Expected Value calculation engine
==================================================
This is the brain of the app. It takes raw event data from
OddsClient and outputs a DataFrame of picks with EV, Kelly,
win probability, and consensus metadata.

Previously this logic was duplicated across:
  any_sports_ev.py, all_sports_ev.py, mlb_fanduel_ev.py, etc.

Now it's one clean class: EVEngine.

Key design decisions:
  - Stateless compute: all methods take data in, return data out.
  - OddsClient is injected (dependency injection) so it's testable.
  - Returns a list of Pick dataclasses → serializable to JSON for the API.
"""

import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Optional

import pandas as pd

from odds_client import OddsClient, SUPPORTED_SPORTS, MARKETS
from utils import (
    implied_from_decimal,
    devig_proportional,
    ev_per_dollar,
    kelly_fraction,
    build_consensus,
    decimal_to_american,
)

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")  # All times shown in Eastern


# ─────────────────────────────────────────────────────────────
# PICK DATACLASS — single output unit
# ─────────────────────────────────────────────────────────────

@dataclass
class Pick:
    """
    Represents one +EV betting opportunity.
    Mirrors the shape expected by the React frontend.
    """
    sport:        str          # "americanfootball_nfl"
    sport_label:  str          # "NFL"
    game:         str          # "Chiefs @ Bills"
    start_et:     str          # "Sun Jan 12 · 8:15 PM"
    market:       str          # "h2h" | "spreads" | "totals"
    selection:    str          # "Kansas City Chiefs" | "Chiefs -3.5"
    consensus_p:  float        # 0.5621
    win_prob:     float        # 56.2
    fair_odds:    float        # 1.779 decimal / "+113" american
    fair_odds_us: str          # "+113"
    book_dec:     float        # 1.92 (FanDuel decimal)
    book_us:      str          # "+92" (FanDuel American)
    ev:           float        # 0.0812 → +8.12%
    kelly:        float        # 0.0542 → 5.42% of bankroll
    books_used:   list[str] = field(default_factory=list)
    ev_rank_game: int = 0      # rank within this game (1 = best)


# ─────────────────────────────────────────────────────────────
# EV ENGINE
# ─────────────────────────────────────────────────────────────

class EVEngine:
    """
    Orchestrates fetching odds → computing EV → returning ranked picks.

    Usage:
        client  = OddsClient(api_key="...", target_book="fanduel")
        engine  = EVEngine(client, min_ev=0.02)
        picks   = engine.run()          # returns list[Pick]
        df      = engine.to_dataframe(picks)
    """

    def __init__(
        self,
        client: OddsClient,
        min_ev_primary:  float = 0.02,   # show picks with EV >= 2%
        min_ev_fallback: float = 0.01,   # fallback to 1% if nothing at 2%
        sport_keys: Optional[list[str]] = None,  # None = all supported sports
    ):
        self.client   = client
        self.min_ev_p = min_ev_primary
        self.min_ev_f = min_ev_fallback
        # Default to all 5 supported sports; caller can restrict
        self.sport_keys = sport_keys or list(SUPPORTED_SPORTS.keys())

    # ── Main entry point ──────────────────────────────────

    def run(self) -> list[Pick]:
        """
        Fetch odds for all configured sports and markets,
        compute EV vs target book, return sorted Pick list.
        """
        all_picks: list[Pick] = []

        # Only fetch sports that are currently active in the API
        active_sports = self.client.get_active_sports()
        active_keys   = {s["key"] for s in active_sports}
        to_run        = [k for k in self.sport_keys if k in active_keys]

        for sport_key in to_run:
            sport_label = SUPPORTED_SPORTS.get(sport_key, sport_key)

            for market in MARKETS:
                if not self.client.is_quota_ok():
                    logger.warning("Stopping early to preserve API credits.")
                    return self._finalize(all_picks)

                events = self.client.get_odds(sport_key, market)
                logger.info(f"[Engine] {sport_label} · {market} → {len(events)} events")

                for event in events:
                    picks = self._process_event(event, sport_key, sport_label, market)
                    all_picks.extend(picks)

        return self._finalize(all_picks)

    # ── Event processing ──────────────────────────────────

    def _process_event(
        self,
        event:       dict,
        sport_key:   str,
        sport_label: str,
        market:      str,
    ) -> list[Pick]:
        """
        Given a raw event dict from The Odds API, compute EV picks
        for a single market. Returns a (possibly empty) list of Picks.
        """
        game_label = f"{event['away_team']} @ {event['home_team']}"

        # Parse start time and skip events that have already started
        start_et = self._parse_time(event["commence_time"])
        if start_et <= datetime.now(tz=ET):
            return []   # game is live or past — skip

        # Find the target book's market (e.g. FanDuel h2h)
        target_book = self.client.target_book
        fd = next(
            (b for b in event.get("bookmakers", []) if b["key"].lower() == target_book),
            None
        )
        if not fd:
            return []   # FanDuel not offering this game

        fd_market = self._get_market(fd, market)
        if not fd_market or not fd_market.get("outcomes"):
            return []

        start_str = start_et.strftime("%a %b %-d · %-I:%M %p")

        # Route to the appropriate market handler
        if market == "h2h":
            return self._h2h_picks(event, sport_key, sport_label, game_label, start_str, fd_market)
        else:
            return self._line_picks(event, sport_key, sport_label, game_label, start_str, fd_market, market)

    def _h2h_picks(
        self, event, sport_key, sport_label, game_label, start_str, fd_market
    ) -> list[Pick]:
        """
        Head-to-head (moneyline) picks.
        Supports 2-way and 3-way (soccer draw) markets automatically
        based on how many outcomes FanDuel lists.
        """
        # FanDuel's outcome order fixes our selection ordering
        selections = [o["name"] for o in fd_market["outcomes"]]
        if len(selections) < 2:
            return []

        # Build price table: {selection: {book_key: decimal_price}}
        price_table: dict[str, dict[str, float]] = {s: {} for s in selections}
        for bk in event.get("bookmakers", []):
            bk_key  = bk["key"].lower()
            bk_mkt  = self._get_market(bk, "h2h")
            if not bk_mkt:
                continue
            prices = {o["name"]: float(o["price"]) for o in bk_mkt.get("outcomes", [])}
            # Only include books that quote ALL selections (avoids partial data)
            if any(s not in prices for s in selections):
                continue
            for s in selections:
                price_table[s][bk_key] = prices[s]

        # Build consensus from all books except the target
        consensus, books_used = build_consensus(price_table, selections, self.client.target_book)
        if not consensus:
            return []

        picks = []
        for i, sel in enumerate(selections):
            fd_dec = price_table[sel].get(self.client.target_book)
            if not fd_dec:
                continue
            p   = consensus[i]
            ev  = ev_per_dollar(p, fd_dec)
            kel = kelly_fraction(p, fd_dec)
            picks.append(Pick(
                sport=sport_key, sport_label=sport_label,
                game=game_label, start_et=start_str, market="h2h",
                selection=sel,
                consensus_p=round(p, 4),
                win_prob=round(p * 100, 1),
                fair_odds=round(1.0 / p, 3),
                fair_odds_us=decimal_to_american(1.0 / p),
                book_dec=round(fd_dec, 3),
                book_us=decimal_to_american(fd_dec),
                ev=round(ev, 4),
                kelly=round(kel, 4),
                books_used=books_used,
            ))
        return picks

    def _line_picks(
        self, event, sport_key, sport_label, game_label, start_str, fd_market, market
    ) -> list[Pick]:
        """
        Spread and totals picks.
        Only matches lines where both sides are at the EXACT same point
        (e.g. both at -3.5) to ensure a fair 2-way devig.
        """
        picks = []

        # Build list of (side_name, point, fd_decimal) from FanDuel
        fd_outcomes = [
            (o["name"], o["point"], float(o["price"]))
            for o in fd_market.get("outcomes", [])
            if o.get("point") is not None
        ]

        for side, point, fd_dec in fd_outcomes:
            # Find the other side at the same line
            partner = next(
                (o for o in fd_market["outcomes"]
                 if o.get("point") == point and o["name"] != side),
                None
            )
            if not partner:
                continue
            other = partner["name"]

            # Build de-vigged pairs from non-target books at the same point
            fair_pairs = []
            books_used = []
            for bk in event.get("bookmakers", []):
                bk_key = bk["key"].lower()
                if bk_key == self.client.target_book:
                    continue
                bk_mkt = self._get_market(bk, market)
                if not bk_mkt:
                    continue

                # Only use quotes where BOTH sides are at the same point
                prices_at_point = {
                    o["name"]: float(o["price"])
                    for o in bk_mkt.get("outcomes", [])
                    if o.get("point") == point
                }
                if side not in prices_at_point or other not in prices_at_point:
                    continue

                imp_side  = implied_from_decimal(prices_at_point[side])
                imp_other = implied_from_decimal(prices_at_point[other])
                total = imp_side + imp_other
                if total <= 0:
                    continue

                fair_pairs.append([imp_side / total, imp_other / total])
                books_used.append(bk_key)

            if not fair_pairs:
                continue

            import numpy as np
            p = float(np.array(fair_pairs)[:, 0].mean())
            ev  = ev_per_dollar(p, fd_dec)
            kel = kelly_fraction(p, fd_dec)
            label = f"{side} {point:+g}"

            picks.append(Pick(
                sport=sport_key, sport_label=sport_label,
                game=game_label, start_et=start_str, market=market,
                selection=label,
                consensus_p=round(p, 4),
                win_prob=round(p * 100, 1),
                fair_odds=round(1.0 / p, 3),
                fair_odds_us=decimal_to_american(1.0 / p),
                book_dec=round(fd_dec, 3),
                book_us=decimal_to_american(fd_dec),
                ev=round(ev, 4),
                kelly=round(kel, 4),
                books_used=sorted(set(books_used)),
            ))
        return picks

    # ── Post-processing ───────────────────────────────────

    def _finalize(self, picks: list[Pick]) -> list[Pick]:
        """
        Sort picks by EV, add intra-game ranking, apply EV threshold.
        """
        if not picks:
            return picks

        # Sort descending by EV
        picks.sort(key=lambda p: p.ev, reverse=True)

        # Rank picks within each game (1 = best edge for that game)
        game_rank: dict[str, int] = {}
        for p in picks:
            key = f"{p.sport}:{p.game}"
            game_rank[key] = game_rank.get(key, 0) + 1
            p.ev_rank_game = game_rank[key]

        # Apply EV threshold (fallback to lower threshold if nothing qualifies)
        qualified = [p for p in picks if p.ev >= self.min_ev_p]
        if not qualified:
            qualified = [p for p in picks if p.ev >= self.min_ev_f]

        return qualified

    # ── Helpers ───────────────────────────────────────────

    @staticmethod
    def _parse_time(iso_str: str) -> datetime:
        """Parse ISO-8601 UTC string to timezone-aware Eastern datetime."""
        dt_utc = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt_utc.astimezone(ET)

    @staticmethod
    def _get_market(bookmaker: dict, market_key: str) -> Optional[dict]:
        """Find a market dict by key inside a bookmaker's markets list."""
        for m in bookmaker.get("markets", []):
            if m.get("key") == market_key:
                return m
        return None

    # ── DataFrame / CSV export ────────────────────────────

    @staticmethod
    def to_dataframe(picks: list[Pick]) -> pd.DataFrame:
        """Convert picks to a pandas DataFrame for CSV export or analysis."""
        if not picks:
            return pd.DataFrame()
        rows = [asdict(p) for p in picks]
        df = pd.DataFrame(rows)
        # Human-readable column names for CSV outputs
        df.columns = [c.replace("_", " ").title() for c in df.columns]
        return df