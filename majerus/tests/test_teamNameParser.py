#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Test majerus parsing functions

@author: David P. Fleming, 2019

"""

from majerus.parser import nameNormalizer


def test_TeamNameParser():
    """
    Test nameNormalizer, a NCAA men's team name parsing funtion.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    # Test name parsing
    name = "Abilene Christian NCAA"
    parsedName = nameNormalizer(name, madeTourney=False, returnBoth=False)

    err_msg = "nameNormalizer failed to parse team name."
    assert parsedName == "abilene-christian", err_msg

    # Test function for determining if team made tourney
    bMadeTourney = nameNormalizer(name, madeTourney=True, returnBoth=False)

    err_msg = "nameNormalizer failed to determine if team made tournmanet"
    assert bMadeTourney, err_msg

    # Test returning both values!
    name = "Arkansas-Pine Bluff"
    n, b = nameNormalizer(name, madeTourney=False, returnBoth=True)

    err_msg = "nameNormalizer failed to parse team name."
    assert n == "arkansas-pine-bluff", err_msg
    assert b == 0, err_msg

    name = "Houston"
    n, b = nameNormalizer(name, madeTourney=False, returnBoth=True)
    assert n == "houston", err_msg
    assert b == 0, err_msg

    name = "Saint Louis NCAA"
    nameNormalizer(name, madeTourney=False, returnBoth=True)
    n, b = nameNormalizer(name, madeTourney=False, returnBoth=True)
    assert n == "saint-louis", err_msg
    assert b, err_msg
# end function

if __name__ == "__main__":
    test_TeamNameParser()
