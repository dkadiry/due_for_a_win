"""
utils.py — Shared math utilities for the EV engine
====================================================
Previously these functions were copy-pasted into every sport file.
They now live here once. Import from anywhere in the backend.

All functions are pure (no side effects, no I/O) so they're trivial to unit test.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────
# PROBABILITY HELPERS
# ─────────────────────────────────────────────────────────────

def implied_from_decimal(dec: float) -> float:
    """
    Convert decimal odds to implied probability.
    e.g. 2.00 (even money) → 0.50
    """
    return 1.0 / float(dec)


def devig_proportional(implied_probs: list[float]) -> list[float]:
    """
    Remove the vig from a set of implied probabilities using
    the proportional method (simplest + most common approach).

    The raw implied probs from a book sum to > 1.0 (that's the vig).
    Dividing each by the total gives "fair" probabilities that sum to 1.0.

    Example (2-way market):
        raw: [0.526, 0.526]  (both sides at 1.90 decimal = -111)
        sum:  1.052
        fair: [0.5, 0.5]  → even money, as expected

    Works for 2-way AND 3-way (soccer draw) markets automatically.
    """
    total = float(sum(implied_probs))
    if total <= 0:
        return implied_probs  # guard against bad data
    return [p / total for p in implied_probs]


# ─────────────────────────────────────────────────────────────
# EV & SIZING FORMULAS
# ─────────────────────────────────────────────────────────────

def ev_per_dollar(p_true: float, dec_odds: float) -> float:
    """
    Expected value per $1 wagered.

    Formula:  EV = P(win) × profit_per_dollar − P(lose) × $1
              EV = P × (dec_odds − 1) − (1 − P)

    Positive EV = book is offering better odds than your true probability.
    e.g. p_true=0.55, dec_odds=2.10 → EV = 0.55×1.10 − 0.45 = +0.155 (+15.5%)
    """
    return p_true * (dec_odds - 1.0) - (1.0 - p_true)


def kelly_fraction(p_true: float, dec_odds: float) -> float:
    """
    Full Kelly Criterion: optimal fraction of bankroll to bet.

    Formula:  f* = (P × b − (1−P)) / b   where b = dec_odds − 1

    Returns 0.0 for negative-EV bets (never bet against the math).
    In practice, use 25–50% of full Kelly to reduce variance.

    e.g. p_true=0.55, dec_odds=2.10 → f* = (0.605 − 0.45) / 1.10 = 0.141 (14.1%)
    """
    b = dec_odds - 1.0
    if b <= 0:
        return 0.0
    numerator = p_true * b - (1.0 - p_true)
    return max(0.0, numerator / b)


# ─────────────────────────────────────────────────────────────
# CONSENSUS BUILDER
# ─────────────────────────────────────────────────────────────

def build_consensus(
    price_table: dict[str, dict[str, float]],
    selections: list[str],
    exclude_book: str,
) -> tuple[list[float], list[str]]:
    """
    Build a consensus probability vector from multiple books.

    Args:
        price_table:  {selection_name: {book_key: decimal_price}}
        selections:   ordered list of outcome names (fixes vector order)
        exclude_book: the book we're betting AT (excluded from consensus)

    Returns:
        (consensus_probs, books_used)
        consensus_probs: list of fair probabilities in selection order
        books_used: which books contributed to the average

    Method:
        1. For each non-target book that quotes ALL selections,
           de-vig its implied probs proportionally.
        2. Average the fair-prob vectors across all valid books.
        This "wisdom of crowd" approach is more robust than any single book.
    """
    # Collect books that have quotes for every selection
    candidate_books = sorted({
        bk for prices in price_table.values()
        for bk in prices if bk != exclude_book
    })

    fair_per_book = []
    used_books = []

    for bk in candidate_books:
        # Skip this book if it's missing any selection
        if any(bk not in price_table[sel] for sel in selections):
            continue
        implied = [implied_from_decimal(price_table[sel][bk]) for sel in selections]
        fair = devig_proportional(implied)
        fair_per_book.append(fair)
        used_books.append(bk)

    if not fair_per_book:
        return [], []

    # Average across books (axis=0 = average each selection's prob)
    consensus = np.mean(np.array(fair_per_book), axis=0).tolist()
    return consensus, used_books


# ─────────────────────────────────────────────────────────────
# FORMATTING
# ─────────────────────────────────────────────────────────────

def decimal_to_american(dec: float) -> str:
    """
    Convert decimal odds to American format for display.
    e.g. 2.50 → "+150",  1.67 → "-150"
    """
    if dec >= 2.0:
        return f"+{round((dec - 1) * 100)}"
    return f"{round(-100 / (dec - 1))}"