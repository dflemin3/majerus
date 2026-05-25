#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

Test fetching and processing team season gamelog

@author: David P. Fleming, 2019

"""

import majerus
import numpy as np
from datetime import datetime


def test_TeamGamelogBasicScraping():
    """
    Test scraping all basic gamelogs for a team

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    team = "Saint Louis"
    season = 2014

    # Stats from gamelog from Saint Louis' 2013-2014 season
    truth = ['north-carolina-state', 83.0, 80.0, 31.0, 64.0, 0.484, 9.0, 18.0,
             0.5, 12.0, 26.0, 0.462, 7.0, 37.0, 16.0, 7.0, 4.0, 9.0, 26.0, 28.0,
             60.0, 0.467, 4.0, 9.0, 0.444, 20.0, 37.0, 0.541, 9.0, 38.0, 10.0,
             7.0, 5.0, 12.0, 20.0, 'N', 'saint-louis', 1]

    # Fetch StL's stats
    df = majerus.scraper.scrapeTeamGamelogsBasic(team, season, verbose=False,
                                                 normalizeNames=True)
    test = list(df.iloc[31].values)

    errMsg = "Incorrect SLU 2013-2014 season basic game logs"
    assert np.all(test == truth), errMsg
# end function


def test_TeamGamelogAdvScraping():
    """
    Test scraping all advanced gamelogs for a team

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    team = "Saint Louis"
    season = 2014

    # Stats from gamelog from Saint Louis' 2013-2014 season
    truth = ['north-carolina-state', 83.0, 80.0, 105.1, 101.3, 70.6, 0.406,
             0.281, 0.544, 49.3, 51.6, 8.9, 7.8, 0.555, 10.5, 19.4, 0.188, 0.5,
             13.4, 76.9, 0.333, 'N', 'saint-louis', 1]

    # Fetch StL's stats
    df = majerus.scraper.scrapeTeamGamelogsAdv(team, season, verbose=False,
                                               normalizeNames=True)
    test = list(df.iloc[31].values)

    errMsg = "Incorrect SLU 2013-2014 season adv game logs"
    assert np.all(test == truth), errMsg
# end function


def test_TeamGamelogAllScraping():
    """
    Test scraping all gamelogs for a team

    Parameters
    ----------
    None

    Returns
    -------
    None
    """

    team = "Saint Louis"
    season = 2014

    # Stats from gamelog from Saint Louis' 2013-2014 season
    truth = ['north-carolina-state', 83.0, 80.0, 31.0, 64.0, 0.484, 9.0, 18.0,
             0.5, 12.0, 26.0, 0.462, 7.0, 37.0, 16.0, 7.0, 4.0, 9.0, 26.0, 28.0,
             60.0, 0.467, 4.0, 9.0, 0.444, 20.0, 37.0, 0.541, 9.0, 38.0, 10.0,
             7.0, 5.0, 12.0, 20.0, 'N', 'saint-louis', 1, 105.1, 101.3, 70.6,
             0.406, 0.281, 0.544, 49.3, 51.6, 8.9, 7.8, 0.555, 10.5, 19.4,
             0.188, 0.5, 13.4, 76.9, 0.333]

    # Fetch StL's stats
    df = majerus.scraper.scrapeTeamGamelogs(team, season, verbose=False,
                                            normalizeNames=True)
    test = list(df.iloc[31].values)

    errMsg = "Incorrect SLU 2013-2014 season adv game logs"
    assert np.all(test == truth), errMsg
# end function


if __name__ == "__main__":
    test_TeamGamelogBasicScraping()
    test_TeamGamelogAdvScraping()
    test_TeamGamelogAllScraping()
