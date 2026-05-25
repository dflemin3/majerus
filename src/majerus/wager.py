#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@author: dflemin3

This file contains routines estimating optimal stake sizes, given prior odds and
estimated probabilities of success. This file also contains utilities for working
with typical stake systems, e.g. converting from decimal to American odds.

XXX: - validate input types, e.g. float stakes
     - implement Wager class to handle wager, returns, etc

"""

# Imports
import numpy as np


__all__ = ["decimalOddsReturn", "americanOddsReturn", "normalizeMonetaryValue",
           "americanToDecimal", "decimalToAmerican"]


################################################################################
#
# Kelly criterion-related functions - maximize the expected log of wealth
#
################################################################################


def kellyBet(probWin, odds, fraction=1, oddsType="American", bankroll=1.0,
             normalize=True):
    """
    Given odds (and the type of odds), the probability of winning the bet,
    compute the optimal fraction of the bankroll to wager in order to maximize
    the expected log of your wealth.

    Uses the Kelly Criterion ``f = (b*p - q) / b`` where
    ``b = decimal_odds - 1``, ``p = probWin``, ``q = 1 - p``. Negative ``f``
    (zero or negative edge) is clamped to 0 -- you don't bet the other side
    by flipping the sign of an asymmetric American-odds line.

    Parameters
    ----------
    probWin : float
        Probability of winning the wager, in [0, 1].
    odds : float
        Odds associated with the given wager.
    fraction : float (optional)
        Fraction of Kelly criterion bet to apply (e.g. 0.5 for half-Kelly).
        Defaults to 1.
    oddsType : str (optional)
        Type of odds passed in. Case-insensitive: ``"American"`` (default)
        or ``"Decimal"``.
    bankroll : float (optional)
        Size of bankroll used when computing the recommended stake.
        Defaults to 1 (return the fractional stake).
    normalize : bool (optional)
        Round the result to 2 decimal places (USD cents). Defaults to True.

    Returns
    -------
    stake : float
        Recommended stake in the same units as ``bankroll``. Zero when the
        wager has zero or negative expected value.

    Raises
    ------
    ValueError
        ``probWin`` is outside [0, 1] or ``oddsType`` isn't recognized.
    """
    if not (0.0 <= probWin <= 1.0):
        raise ValueError(
            f"probWin must be within [0, 1]; got {probWin!r}"
        )

    odds_type_norm = str(oddsType).lower()
    if odds_type_norm == "american":
        decimal_odds = americanToDecimal(odds, decimals=10)
    elif odds_type_norm == "decimal":
        decimal_odds = float(odds)
    else:
        raise ValueError(
            f"Unknown oddsType {oddsType!r}; expected 'American' or 'Decimal'"
        )

    b = decimal_odds - 1.0
    if b <= 0:
        raise ValueError(
            f"Decimal odds must be > 1 (b > 0); got decimal odds {decimal_odds!r}"
        )

    q = 1.0 - probWin
    fractional_stake = (b * probWin - q) / b
    if fractional_stake <= 0:
        return 0.0

    stake = fractional_stake * float(fraction) * float(bankroll)

    if normalize:
        stake = float(normalizeMonetaryValue(stake))

    return stake
# end function


################################################################################
#
# Utility functions
#
################################################################################


def normalizeMonetaryValue(val):
    """
    Round monetary value to proper base unit, e.g. for USD, round to 2 decimal
    places. If val = 4.335, this function returns 4.34

    Parameters
    ----------
    val : float
        Monetary value, e.g. USD

    Returns
    -------
    ret : float
        Monetary value rounded to 2 decimal places
    """

    return np.round(val, decimals=2)
# end function


def decimalOddsReturn(stake, odds, success, returnNet=False):
    """
    Given a decimal odds, compute the return from the bet for a given stake and
    whether or not the bet was successful.

    Parameters
    ----------
    stake : float
        total amount to stake in USD
    odds : float
        decimal odds associated with the bet
    success : bool
        whether or not the bet was successful
    returnNet : bool (optional)
        Whether or not to return the net return. Defaults to False, e.g. return
        the profit computed as (netReturn - stake)

    Returns
    -------
    ret : float
        Either the net return or the profit (net return - stake), depending on
        whether returnNet is True or False. Defaults to returning the profit.
    """

    # Validate that stake is positive
    err_msg = "ERROR: Can only place a positive stake: stake = %e" % stake
    assert stake > 0, err_msg

    # If the bet was successful...
    if success:
        # Return net return?
        if returnNet:
            ret = (stake * odds)
        # Return profit?
        else:
            ret = (stake * odds) - stake
    # Lost the bet!
    else:
        # Net return?
        if returnNet:
            ret = -stake
        # Return profit?
        else:
            ret = 0.0

    # Ensure correct number of decimal places
    ret = normalizeMonetaryValue(ret)
    return ret
# end function


def americanOddsReturn(stake, odds, success, returnNet=False):
    """
    Given a American odds, compute the return from the bet for a given stake and
    whether or not the bet was successful.

    Parameters
    ----------
    stake : float
        total amount to stake in USD
    odds : float
        American odds associated with the bet
    success : bool
        whether or not the bet was successful
    returnNet : bool (optional)
        Whether or not to return the net return. Defaults to False, e.g. return
        the profit computed as (netReturn - stake)

    Returns
    -------
    ret : float
        Either the net return or the profit (net return - stake), depending on
        whether returnNet is True or False. Defaults to returning the profit.
    """

    # Validate that stake is positive
    err_msg = "ERROR: Can only place a positive stake: stake = %e" % stake
    assert stake > 0, err_msg

    # Handle + and - odds
    if odds < 0:
        ret = (100.0 / np.fabs(odds)) * stake
    else:
        ret = odds * (stake / 100.0)

    # If the bet was successful...
    if success:
        # Return net return?
        if returnNet:
            ret = ret + stake
    # Lost the bet!
    else:
        # Net return?
        if returnNet:
            ret = -stake
        # Return profit?
        else:
            ret = 0.0

    # Ensure correct number of decimal places
    ret = normalizeMonetaryValue(ret)
    return ret
# end function


def americanToDecimal(odds, decimals=None):
    """
    Convert American odds to decimal odds. By definition, the decimal odds
    returned by this function are used to compute the net return. For example,
    when given odds = +110, this function would return ret = 2.1 as a successful
    wager of $100 would net a profit of $110, that is, a net return of $210.

    Parameters
    ----------
    odds : float
        American odds, e.g. -110 or +110
    decimals : int (optional)
        Decimals for calculated decimal odds. Defaults to None (no rounding).

    Returns
    -------
    ret : float
        Decimal odds
    """

    # Handle + and - odds
    if odds < 0:
        ret = (100.0 / np.fabs(odds)) + 1
    else:
        ret = (odds / 100.0) + 1

    if decimals is not None:
        return np.round(ret, decimals=decimals)
    else:
        return ret
# end function


def decimalToAmerican(odds, decimals=None):
    """
    Convert decimal odds to American odds. By definition, the decimal odds
    taken by this function are used to compute the net return. For example,
    when given odds = 2.1, this function would return ret = 110.

    Parameters
    ----------
    odds : float
        decimal odds, e.g. 3.1
    american : int (optional)
        Decimal for calculated American odds. Defaults to None, aka no rounding,
        but a useful choice is 0 (so -110.1 would become -110).

    Returns
    -------
    ret : float
        American odds
    """

    # Validate odds
    err_msg = "ERROR: decimalToAmerican requires decimal odds > 1."
    assert odds > 1, err_msg

    # Handle + and - odds
    if odds < 2:
        ret = -100.0 / (odds - 1)
    else:
        ret = 100 * (odds - 1)

    if decimals is not None:
        return np.round(ret, decimals=decimals)
    else:
        return ret
# end function
