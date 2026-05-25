#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Test functions that convert between American and decimal odds, and vice versa.

@author: David P. Fleming, 2019

"""

from majerus import wager
import numpy as np


def test_AmericanToDecimal():
    """
    Test function to convert American to decimal odds

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    # Test 1: - odds
    odds = -130
    truthRet = 1.769
    testRet = wager.americanToDecimal(odds, decimals=3)

    err_msg = "Test 1 failure: americanToDecimal returned incorrect odds."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 2: + odds
    odds = +105
    truthRet = 2.05
    testRet = wager.americanToDecimal(odds, decimals=3)

    err_msg = "Test 2 failure: americanToDecimal returned incorrect odds."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg
# end function


def test_DecimalToAmerican():
    """
    Test function to convert decimal to American odds

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    # Test 1: - odds
    odds = 1.909
    truthRet = -110
    testRet = wager.decimalToAmerican(odds, decimals=0)

    err_msg = "Test 1 failure: decimalToAmerican returned incorrect odds."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg

    # Test 2: + odds
    odds = 2.2
    truthRet = 120
    testRet = wager.decimalToAmerican(odds, decimals=0)

    err_msg = "Test 2 failure: decimalToAmerican returned incorrect odds."
    assert np.allclose(truthRet, testRet, equal_nan=False), err_msg
# end function


if __name__ == "__main__":
    test_AmericanToDecimal()
    test_DecimalToAmerican()
