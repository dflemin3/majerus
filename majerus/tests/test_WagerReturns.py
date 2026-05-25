#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Test estimating net returns and profits from wagers using either decimal or
American odds.

@author: David P. Fleming, 2024

"""

from majerus import wager
import numpy as np


def test_returns():
    """
    Test American odds wager return functions

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    # Test 1: - odds, successful bet, profit
    odds = -129
    stake = 13.75
    success = 1
    truthRet = 10.66
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=False)

    err_msg = "Test 1 failure: americanOddsReturn returned incorrect profit."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 2: - odds, successful bet, net return
    odds = -129
    stake = 13.75
    success = 1
    truthRet = 24.41
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=True)

    err_msg = "Test 2 failure: americanOddsReturn returned incorrect net return."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 3: - odds, unsuccessful bet, profit
    odds = -129
    stake = 13.75
    success = 0
    truthRet = 0
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=False)

    err_msg = "Test 3 failure: americanOddsReturn returned incorrect profit."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 4: - odds, unsuccessful bet, net return
    odds = -129
    stake = 13.75
    success = 0
    truthRet = -stake
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=True)

    err_msg = "Test 4 failure: americanOddsReturn returned incorrect net return."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 5: + odds, successful bet, profit
    odds = 119
    stake = 15.0
    success = 1
    truthRet = 17.85
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=False)

    err_msg = "Test 5 failure: americanOddsReturn returned incorrect profit."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 6: + odds, successful bet, net return
    odds = 119
    stake = 15.0
    success = 1
    truthRet = 32.85
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=True)

    err_msg = "Test 6 failure: americanOddsReturn returned incorrect net return."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 7: + odds, unsuccessful bet, profit
    odds = 119
    stake = 15.0
    success = 0
    truthRet = 0
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=False)

    err_msg = "Test 7 failure: americanOddsReturn returned incorrect profit."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 8: - odds, unsuccessful bet, net return
    odds = 119
    stake = 15.0
    success = 0
    truthRet = -stake
    testRet = wager.americanOddsReturn(stake, odds, success, returnNet=True)

    err_msg = "Test 8 failure: americanOddsReturn returned incorrect net return."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg
# end function


def test_normalize_money():
    """
    Test function that normalizes monetary value to proper number of decimals,
    e.g. smallest USD unit is 1 cent, so only 2 decimal places are permitted.
    """

    # Test
    val = -11.78583323242
    trueVal = -11.79
    testVal = wager.normalizeMonetaryValue(val)

    err_msg = "Test 1 normalizeMonetaryValue failure: - number, rounding up" \
              + " trueVal: %e, testVal %e" % (trueVal, testVal)
    assert np.allclose(trueVal, testVal), err_msg

    val = -11.7842555555
    trueVal = -11.78
    testVal = wager.normalizeMonetaryValue(val)

    err_msg = "Test 2 normalizeMonetaryValue failure: - number, rounding down" \
              + " trueVal: %e, testVal %e" % (trueVal, testVal)
    assert np.allclose(trueVal, testVal), err_msg

    val = 2.3467e1
    trueVal = 2.347e1
    testVal = wager.normalizeMonetaryValue(val)

    err_msg = "Test 3 normalizeMonetaryValue failure: + number, rounding up" \
              + " trueVal: %e, testVal %e" % (trueVal, testVal)
    assert np.allclose(trueVal, testVal), err_msg

    val = 2.33333333
    trueVal = 2.33
    testVal = wager.normalizeMonetaryValue(val)

    err_msg = "Test 4 normalizeMonetaryValue failure: + number, rounding down" \
              + " trueVal: %e, testVal %e" % (trueVal, testVal)
    assert np.allclose(trueVal, testVal), err_msg

# end function

if __name__ == "__main__":
    test_returns()
    test_normalize_money()
