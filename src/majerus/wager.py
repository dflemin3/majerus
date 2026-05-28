"""Stake sizing and odds-conversion utilities.

Implements the Kelly criterion stake recommendation plus helpers for
converting between American and decimal odds and computing realized
returns / profits.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "american_odds_return",
    "american_to_decimal",
    "decimal_odds_return",
    "decimal_to_american",
    "kelly_stake",
    "normalize_monetary_value",
]


# ---------------------------------------------------------------------------
# Kelly criterion
# ---------------------------------------------------------------------------


def kelly_stake(
    p_win: float,
    odds: float,
    fraction: float = 1.0,
    odds_type: str = "American",
    bankroll: float = 1.0,
    normalize: bool = True,
) -> float:
    """Recommend a stake size via the Kelly criterion.

    Uses ``f = (b * p - q) / b`` where ``b = decimal_odds - 1``,
    ``p = p_win``, ``q = 1 - p``. Zero or negative edge is clamped to a
    stake of 0 (no shorting the line).

    Args:
        p_win: Probability of winning the wager, in ``[0, 1]``.
        odds: Odds associated with the wager.
        fraction: Fraction of full Kelly to apply (e.g. ``0.5`` for half).
        odds_type: ``"American"`` (default) or ``"Decimal"``. Case-insensitive.
        bankroll: Bankroll units used to compute the recommended stake.
            Defaults to 1 (returns the fractional stake itself).
        normalize: Round the result to 2 decimal places (USD cents).

    Returns:
        Recommended stake in the same units as ``bankroll``. Zero when the
        wager has zero or negative expected value.

    Raises:
        ValueError: ``p_win`` is outside ``[0, 1]``, ``odds_type`` is
            unknown, or the implied decimal odds are not strictly greater
            than 1.
    """
    if not (0.0 <= p_win <= 1.0):
        raise ValueError(f"p_win must be within [0, 1]; got {p_win!r}")

    odds_type_norm = str(odds_type).lower()
    if odds_type_norm == "american":
        decimal_odds = american_to_decimal(odds, decimals=10)
    elif odds_type_norm == "decimal":
        decimal_odds = float(odds)
    else:
        raise ValueError(
            f"Unknown odds_type {odds_type!r}; expected 'American' or 'Decimal'"
        )

    b = decimal_odds - 1.0
    if b <= 0:
        raise ValueError(
            f"Decimal odds must be > 1 (b > 0); got decimal odds {decimal_odds!r}"
        )

    q = 1.0 - p_win
    fractional_stake = (b * p_win - q) / b
    if fractional_stake <= 0:
        return 0.0

    stake = fractional_stake * float(fraction) * float(bankroll)

    if normalize:
        stake = float(normalize_monetary_value(stake))

    return stake


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_monetary_value(val: float) -> float:
    """Round a monetary value to two decimal places (USD cents)."""
    return np.round(val, decimals=2)


def decimal_odds_return(
    stake: float, odds: float, success: bool, return_net: bool = False
) -> float:
    """Compute the return on a decimal-odds wager.

    Args:
        stake: Stake size (positive, in USD).
        odds: Decimal odds (must be > 1 for a meaningful bet).
        success: Whether the wager won.
        return_net: If True, return the net return (including stake
            recovery on wins or stake loss on losses). If False (default),
            return only the profit.

    Returns:
        Profit or net return, rounded to USD cents.
    """
    if stake <= 0:
        raise ValueError(f"stake must be positive; got {stake!r}")

    if success:
        ret = stake * odds if return_net else stake * odds - stake
    elif return_net:
        ret = -stake
    else:
        ret = 0.0

    return normalize_monetary_value(ret)


def american_odds_return(
    stake: float, odds: float, success: bool, return_net: bool = False
) -> float:
    """Compute the return on an American-odds wager.

    Args:
        stake: Stake size (positive, in USD).
        odds: American odds (e.g. ``-110`` or ``+150``).
        success: Whether the wager won.
        return_net: If True, return the net return; if False, return only
            the profit.

    Returns:
        Profit or net return, rounded to USD cents.
    """
    if stake <= 0:
        raise ValueError(f"stake must be positive; got {stake!r}")

    ret = (100.0 / np.fabs(odds)) * stake if odds < 0 else odds * (stake / 100.0)

    if success:
        if return_net:
            ret = ret + stake
    elif return_net:
        ret = -stake
    else:
        ret = 0.0

    return normalize_monetary_value(ret)


def american_to_decimal(odds: float, decimals: int | None = None) -> float:
    """Convert American odds to decimal odds.

    The returned decimal odds compute net return: ``odds=+110`` -> ``2.1``
    (a winning $100 wager returns $210 net).

    Args:
        odds: American odds, e.g. ``-110`` or ``+110``.
        decimals: If set, round the result to this many decimal places.

    Returns:
        Equivalent decimal odds.
    """
    ret = (100.0 / np.fabs(odds)) + 1 if odds < 0 else (odds / 100.0) + 1
    if decimals is not None:
        return np.round(ret, decimals=decimals)
    return ret


def decimal_to_american(odds: float, decimals: int | None = None) -> float:
    """Convert decimal odds to American odds.

    Inverse of :func:`american_to_decimal`; ``odds=2.1`` -> ``110``.

    Args:
        odds: Decimal odds (must be > 1).
        decimals: If set, round the result to this many decimal places.

    Returns:
        Equivalent American odds.

    Raises:
        ValueError: ``odds`` is not strictly greater than 1.
    """
    if odds <= 1:
        raise ValueError(f"decimal_to_american requires decimal odds > 1; got {odds!r}")

    ret = -100.0 / (odds - 1) if odds < 2 else 100 * (odds - 1)

    if decimals is not None:
        return np.round(ret, decimals=decimals)
    return ret
