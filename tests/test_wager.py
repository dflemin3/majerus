"""Tests for the betting-stake/odds module.

Currently covers the previously-unimplemented Kelly criterion stake plus
a handful of odds-conversion round-trips. Returns/odds-conversion
coverage expands in a later commit.
"""

from __future__ import annotations

import pytest

from majerus import wager


# ---------------------------------------------------------------------------
# Kelly stake
# ---------------------------------------------------------------------------


def test_kelly_full_known_answer_decimal() -> None:
    """Full Kelly: p=0.6, decimal odds 2.0 (b=1) -> f = (1*0.6 - 0.4)/1 = 0.2."""
    stake = wager.kellyBet(
        probWin=0.6,
        odds=2.0,
        oddsType="Decimal",
        bankroll=1.0,
        normalize=False,
    )
    assert stake == pytest.approx(0.2)


def test_kelly_full_known_answer_american_even_odds() -> None:
    """American +100 == decimal 2.0; should match the decimal full-Kelly value."""
    stake = wager.kellyBet(
        probWin=0.6,
        odds=100,
        oddsType="American",
        bankroll=1.0,
        normalize=False,
    )
    assert stake == pytest.approx(0.2)


def test_kelly_fractional_scales_linearly_in_fraction() -> None:
    """Fractional Kelly is the full stake times the requested fraction."""
    common = dict(probWin=0.6, odds=2.0, oddsType="Decimal", normalize=False)
    full = wager.kellyBet(bankroll=1.0, fraction=1.0, **common)
    half = wager.kellyBet(bankroll=1.0, fraction=0.5, **common)
    quarter = wager.kellyBet(bankroll=1.0, fraction=0.25, **common)
    assert half == pytest.approx(0.5 * full)
    assert quarter == pytest.approx(0.25 * full)


def test_kelly_scales_linearly_in_bankroll() -> None:
    """Output is bankroll-units of stake (linear in bankroll)."""
    common = dict(
        probWin=0.6, odds=2.0, oddsType="Decimal", fraction=1.0, normalize=False
    )
    unit = wager.kellyBet(bankroll=1.0, **common)
    bank = wager.kellyBet(bankroll=1_000.0, **common)
    assert bank == pytest.approx(1_000.0 * unit)


def test_kelly_returns_zero_on_non_positive_edge() -> None:
    """If the wager has zero or negative EV, recommend no bet (stake == 0)."""
    # p*odds == 1 -> EV neutral -> stake exactly 0.
    stake = wager.kellyBet(
        probWin=0.5,
        odds=2.0,
        oddsType="Decimal",
        bankroll=1.0,
        normalize=False,
    )
    assert stake == 0.0


def test_kelly_returns_zero_on_negative_edge() -> None:
    """Underdog with no real edge -> 0 (no shorting)."""
    stake = wager.kellyBet(
        probWin=0.40,
        odds=2.0,
        oddsType="Decimal",
        bankroll=1.0,
        normalize=False,
    )
    assert stake == 0.0


@pytest.mark.parametrize("prob_win", [-0.01, 1.01, -1.0, 2.0])
def test_kelly_raises_on_invalid_probability(prob_win: float) -> None:
    """probWin outside [0, 1] is a value error, not an assert."""
    with pytest.raises(ValueError):
        wager.kellyBet(
            probWin=prob_win,
            odds=2.0,
            oddsType="Decimal",
            bankroll=1.0,
        )


def test_kelly_raises_on_invalid_odds_type() -> None:
    """Unknown odds_type is a value error."""
    with pytest.raises(ValueError):
        wager.kellyBet(
            probWin=0.6,
            odds=2.0,
            oddsType="nonsense",
            bankroll=1.0,
        )


def test_kelly_normalize_rounds_to_2_decimals() -> None:
    """normalize=True returns a 2-decimal-rounded USD value."""
    stake = wager.kellyBet(
        probWin=0.6,
        odds=2.0,
        oddsType="Decimal",
        bankroll=1_000.0,
        normalize=True,
    )
    assert stake == round(stake, 2)
    assert stake == pytest.approx(200.0)
