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

    XXX need to finalize and validate

    Parameters
    ----------
    probWin : float
        Probability of winning the wager
    odds : float
        Odds associated with the given wager
    fraction : float (optional)
        Fraction of Kelly criterion bet to apply. Defaults to 1.
    oddsType : str (optional)
        Specify the type of odds inputed. Defaults to American. Other option
        is Decimal.
    bankroll : float (optional)
        Size of bankroll used when computing Kelly bet. Defaults to 1 (unit).
    normalize : bool (optional)
        Normalize the value to 2 decimals for USD bets? Defauts to True.

    Returns
    -------
    stake : float
        Kelly bet. Note if stake < 0, take the other side, if available.
    """

    raise NotImplementedError("Haven't coded this up and validated it yet!")

    # Validate win probability
    err_msg = "ERROR: probWin must be within the range [0,1]."
    assert np.logical_and((probWin >= 0), (probWin <= 1)), err_msg

    # Validate odds type
    normOdds = str(oddsType).lower()
    if normOdds == "american":
        # Convert American odds to decimal with high precision
        dB = americanToDecimal(odds, decimals=10) - 1.0
    elif normOdds == "decimal":
        dB = odds - 1.0
    # Invalid odds type
    else:
        raise RuntimeError("Invalid oddsType. Options = American, Decimal")

    # Compute fractional stake via Kelly Criterion
    stake = (probWin * (dB + 1.0) - 1.0) / dB

    # Estimate wager given bankroll, fraction
    stake = stake * fraction * bankroll

    # Normalize bet value to 2 decimal places for USD wagers?
    if normalize:
        stake = normalizeMonetaryValue(stake)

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
