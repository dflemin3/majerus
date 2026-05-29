"""Scrapers for sports-reference.com/cbb men's basketball gamelogs.

Downloads, parses, and restructures basic and advanced per-game team logs
into ``pandas.DataFrame``s with the canonical lowercase column schema used
across the rest of the package.
"""

from __future__ import annotations

import datetime
import io
import logging
import time

import pandas as pd
import requests

from . import names

logger = logging.getLogger(__name__)


__all__ = [
    "scrape_conferences",
    "scrape_team_advanced",
    "scrape_team_basic",
    "scrape_team_combined",
]

# sports-reference.com gamelog table id (basic + advanced share it).
_GAMELOG_TABLE_ID = "team_game_log"

# Team/Opponent per-game stat columns, in the order the basic table emits them.
# Team-side columns keep their original casing; opponent-side become ``opp_*``.
_BASIC_STATS = (
    "FG", "FGA", "FG%", "3P", "3PA", "3P%", "2P", "2PA", "2P%", "eFG%",
    "FT", "FTA", "FT%", "ORB", "DRB", "TRB", "AST", "STL", "BLK", "TOV", "PF",
)  # fmt: skip

# Advanced-table id and its stat groups. The "Advanced" group holds efficiency
# / tempo / rate metrics; the two "Four Factors" groups share level-1 names, so
# they are prefixed ``off_`` (team offense) and ``def_`` (opponent / defense).
_ADVANCED_TABLE_ID = "team_advanced_game_log"
_ADVANCED_STATS = (
    "ORtg", "DRtg", "Pace", "FTr", "3PAr", "TS%", "TRB%", "AST%", "STL%", "BLK%",
)  # fmt: skip
_FOUR_FACTORS = ("eFG%", "TOV%", "ORB%", "FT/FGA")

# Season ratings page; its "ratings" table lists every D1 school and its conf.
_RATINGS_TABLE_ID = "ratings"

# sports-reference rejects unidentified clients, so default to a browser-like
# User-Agent unless the caller overrides it.
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}
_TIMEOUT = 30
# Earliest season whose scraping has been validated (the 2010-11 season).
_MIN_SEASON = 2011


def _validate_season(season: int) -> None:
    """Reject seasons before :data:`_MIN_SEASON` or ending in the future.

    The upper bound is the current calendar year: a season ending in year ``Y``
    completes in spring of ``Y``, so anything beyond the current year has not
    happened yet.
    """
    max_season = datetime.date.today().year
    if season > max_season:
        raise OSError(
            f"can't scrape season {season} from the future "
            f"(latest scrapeable season ends in {max_season})"
        )
    if season < _MIN_SEASON:
        raise OSError(
            f"haven't validated scraping for seasons before {_MIN_SEASON - 1}-{_MIN_SEASON}"
        )


# Retry transient rate-limit / server errors with exponential backoff.
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_RETRIES = 3
_BACKOFF = 1.0


def _get(
    url: str, headers: dict | None = None, proxies: dict | None = None
) -> requests.Response:
    """GET ``url`` with default headers, retrying transient failures.

    Caller headers take precedence over the defaults. Responses with a
    rate-limit / server-error status (:data:`_RETRY_STATUS`) are retried with
    exponential backoff up to :data:`_MAX_RETRIES` times; the last response is
    returned either way so the caller can inspect the final status.
    """
    merged = {**_DEFAULT_HEADERS, **(headers or {})}
    response = None
    for attempt in range(_MAX_RETRIES + 1):
        response = requests.get(url, headers=merged, proxies=proxies, timeout=_TIMEOUT)
        if response.status_code not in _RETRY_STATUS:
            return response
        if attempt < _MAX_RETRIES:
            logger.warning(
                "status %d from %s; retrying (attempt %d/%d)",
                response.status_code,
                url,
                attempt + 1,
                _MAX_RETRIES,
            )
            time.sleep(_BACKOFF * 2**attempt)
    return response


def _read_gamelog_table(html: str, table_id: str = _GAMELOG_TABLE_ID) -> pd.DataFrame:
    """Extract a sports-reference gamelog table from a page's HTML.

    sports-reference embeds its stat tables inside HTML comments to deter
    scrapers, so the comment markers are stripped before parsing. Raises
    ``ValueError`` if the expected table is absent (e.g. a site-layout change).
    """
    uncommented = html.replace("<!--", "").replace("-->", "")
    try:
        tables = pd.read_html(io.StringIO(uncommented), attrs={"id": table_id})
    except ValueError as exc:  # "No tables found"
        raise ValueError(
            f"gamelog table id={table_id!r} not found -- sports-reference "
            "layout may have changed"
        ) from exc
    return tables[0]


def _clean_gamelog(
    df: pd.DataFrame, team: str, normalize_names: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restructure a raw gamelog table's metadata into the canonical schema.

    Shared by the basic and advanced scrapers: both tables carry the same
    metadata block (``Date``, location, ``Opp``, ``Score``) and differ only in
    their stat columns. Returns ``(out, df)`` where ``out`` holds the cleaned
    metadata columns and ``df`` is the row-filtered raw table, aligned to
    ``out`` so the caller can map stat columns onto it before dropping
    non-D1 (unparseable-opponent) rows.
    """
    required = [
        ("Unnamed: 2_level_0", "Date"),
        ("Unnamed: 3_level_0", "Unnamed: 3_level_1"),
        ("Unnamed: 4_level_0", "Opp"),
        ("Score", "Tm"),
        ("Score", "Opp"),
        ("Score", "Rslt"),
    ]
    missing = [key for key in required if key not in df.columns]
    if missing:
        raise ValueError(
            f"gamelog table missing expected columns {missing} -- "
            "sports-reference layout may have changed"
        )

    date = df[("Unnamed: 2_level_0", "Date")]
    # Drop repeated mid-table header rows ("Date") and the trailing totals row.
    keep = date.notna() & (date != "Date")
    df = df[keep].reset_index(drop=True)

    out = pd.DataFrame(index=pd.to_datetime(df[("Unnamed: 2_level_0", "Date")]))
    out.index.name = "Date"

    location = df[("Unnamed: 3_level_0", "Unnamed: 3_level_1")]
    out["location"] = location.map({"@": "A", "N": "N"}).fillna("H").to_numpy()

    opponent = df[("Unnamed: 4_level_0", "Opp")]
    out["opponent"] = (
        opponent.apply(names.normalize_team_name, ignore_errors=True).to_numpy()
        if normalize_names
        else opponent.to_numpy()
    )
    out["team"] = names.normalize_team_name(team) if normalize_names else team

    out["team_points"] = df[("Score", "Tm")].astype(float).to_numpy()
    out["opponent_points"] = df[("Score", "Opp")].astype(float).to_numpy()
    out["team_won"] = (df[("Score", "Rslt")] == "W").astype(int).to_numpy()

    return out, df


def _fetch_gamelog(
    team: str,
    season: int,
    *,
    kind: str,
    url_suffix: str,
    table_id: str,
    verbose: bool,
    normalize_names: bool,
    headers: dict | None,
    proxies: dict | None,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Validate, fetch, and clean a gamelog page; map stats in the caller.

    Returns ``(out, raw)`` -- cleaned metadata and the row-filtered raw table --
    or ``None`` if the request failed. Shared by the basic/advanced scrapers,
    which differ only in URL suffix, table id, and which stat columns they map.
    """
    _validate_season(season)
    parsed_team = names.normalize_team_name(team, ignore_errors=False)

    if verbose:
        logger.info(
            "scraping %s gamelogs for %s for the %d-%d season",
            kind,
            parsed_team,
            season - 1,
            season,
        )

    url = f"https://www.sports-reference.com/cbb/schools/{parsed_team}/{season}{url_suffix}"
    try:
        r = _get(url, headers, proxies)
    except requests.RequestException as exc:
        logger.warning("request failed with exception: %s", exc)
        return None
    if r.status_code >= 400:
        logger.warning("request failed with status code %d", r.status_code)
        return None

    raw = _read_gamelog_table(r.text, table_id)
    return _clean_gamelog(raw, team, normalize_names)


def scrape_team_basic(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame | None:
    """Scrape basic gamelogs for ``team`` in the season ending in ``season``.

    Hits ``https://www.sports-reference.com/cbb/schools/<team>/<season>-gamelogs.html``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame with one row per game in canonical lowercase schema, or
        ``None`` if the request failed.
    """
    result = _fetch_gamelog(
        team,
        season,
        kind="basic",
        url_suffix="-gamelogs.html",
        table_id=_GAMELOG_TABLE_ID,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )
    if result is None:
        return None
    out, raw = result
    for stat in _BASIC_STATS:
        out[stat] = raw[("Team", stat)].astype(float).to_numpy()
        out[f"opp_{stat.lower()}"] = raw[("Opponent", stat)].astype(float).to_numpy()

    return out.dropna(subset=["opponent"])


def scrape_team_advanced(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame | None:
    """Scrape advanced gamelogs for ``team`` in the season ending in ``season``.

    Hits ``https://www.sports-reference.com/cbb/schools/<team>/<season>-gamelogs-advanced.html``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame with one row per game in canonical lowercase schema, or
        ``None`` if the request failed.
    """
    result = _fetch_gamelog(
        team,
        season,
        kind="advanced",
        url_suffix="-gamelogs-advanced.html",
        table_id=_ADVANCED_TABLE_ID,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )
    if result is None:
        return None
    out, raw = result
    for stat in _ADVANCED_STATS:
        out[stat] = raw[("Advanced", stat)].astype(float).to_numpy()
    for stat in _FOUR_FACTORS:
        off = raw[("Offensive Four Factors", stat)].astype(float).to_numpy()
        dfn = raw[("Defensive Four Factors", stat)].astype(float).to_numpy()
        out[f"off_{stat}"] = off
        out[f"def_{stat}"] = dfn

    return out.dropna(subset=["opponent"])


def scrape_conferences(
    season: int,
    *,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> dict[str, str] | None:
    """Scrape a season's ``{team: conference}`` map from the ratings page.

    Hits ``.../cbb/seasons/men/<season>-ratings.html``, whose ``ratings`` table
    lists every D1 school and its conference -- a single cheap request per
    season (vs. one per team for gamelogs). Team and conference names are
    normalized to canonical slugs; entries that fail to normalize (e.g. brand-new
    D1 members absent from the name tables) are skipped so the map stays clean.

    Args:
        season: Year the season *ends* in (e.g. ``2024`` for 2023-24).
        normalize_names: Normalize team / conference names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        A ``{team_slug: conf_slug}`` dict, or ``None`` if the request failed.
    """
    _validate_season(season)
    url = f"https://www.sports-reference.com/cbb/seasons/men/{season}-ratings.html"
    try:
        r = _get(url, headers, proxies)
    except requests.RequestException as exc:
        logger.warning("request failed with exception: %s", exc)
        return None
    if r.status_code >= 400:
        logger.warning("request failed with status code %d", r.status_code)
        return None

    table = _read_gamelog_table(r.text, table_id=_RATINGS_TABLE_ID)
    table.columns = [c[-1] if isinstance(c, tuple) else c for c in table.columns]
    table = table[table["School"].notna() & (table["School"] != "School")]

    mapping: dict[str, str] = {}
    for school, conf in zip(table["School"], table["Conf"], strict=False):
        if not isinstance(school, str) or not isinstance(conf, str):
            continue
        if not normalize_names:
            mapping[school] = conf
            continue
        team = names.normalize_team_name(school, ignore_errors=True)
        conf_slug = names.normalize_conf_name(conf, ignore_errors=True)
        if isinstance(team, str) and isinstance(conf_slug, str):
            mapping[team] = conf_slug
    return mapping


def scrape_team_combined(
    team: str,
    season: int,
    verbose: bool = False,
    normalize_names: bool = True,
    headers: dict | None = None,
    proxies: dict | None = None,
) -> pd.DataFrame | None:
    """Scrape and merge basic + advanced gamelogs for ``team`` in ``season``.

    Args:
        team: Team name (free-form; normalized via :func:`names.normalize_team_name`).
        season: Year the season *ends* in. For the 2014-15 season pass ``2015``.
        verbose: Emit per-scrape info logs.
        normalize_names: Normalize team / opponent names to canonical slugs.
        headers: Optional headers dict forwarded to ``requests.get``.
        proxies: Optional proxies dict forwarded to ``requests.get``.

    Returns:
        DataFrame joining basic and advanced gamelogs; advanced columns
        already present in basic output are discarded.
    """
    df_basic = scrape_team_basic(
        team,
        season,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )
    if df_basic is None:
        return None

    df_adv = scrape_team_advanced(
        team,
        season,
        verbose=verbose,
        normalize_names=normalize_names,
        headers=headers,
        proxies=proxies,
    )
    if df_adv is None:
        return df_basic  # basic-only is still usable

    df = df_basic.join(df_adv, how="left", rsuffix="_dup")
    drop_cols = [x for x in df if x.endswith("_dup")]
    df.drop(drop_cols, axis=1, inplace=True)
    return df
