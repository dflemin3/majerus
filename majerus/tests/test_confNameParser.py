#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Test majerus conference name parsing functions

@author: David P. Fleming, 2019

"""

from majerus.parser import confNameNormalizer


def test_ConfNameParser():
    """
    Test confNameNormalizer, a NCAA men's team conference name parsing funtion.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    # Test name parsing
    name = "AtLaNtIc SuN cOnFeReNcE"
    truth = "atlantic-sun"
    parsedConf = confNameNormalizer(name, ignoreErrors=False)

    err_msg = "confNameNormalizer failed to parse conference name: %s." % name
    assert parsedConf == truth, err_msg

    # Test name parsing
    name = "metro atlantic athletic conference"
    truth = "maac"
    parsedConf = confNameNormalizer(name, ignoreErrors=False)

    err_msg = "confNameNormalizer failed to parse conference name: %s." % name

    # Test name parsing
    name = "Big 12 Conference"
    truth = "big-12"
    parsedConf = confNameNormalizer(name, ignoreErrors=False)

    err_msg = "confNameNormalizer failed to parse conference name: %s." % name
# end function

if __name__ == "__main__":
    test_ConfNameParser()
