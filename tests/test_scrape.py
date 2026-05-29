"""Tests for the sports-reference.com gamelog scraper.

Network interactions are replayed from VCR cassettes under
``tests/cassettes/`` (recorded via ``make cassettes-record``). The default
record mode is "none", so these run offline in CI; a live re-fetch check is
marked ``network`` and skipped unless ``MAJERUS_RUN_NETWORK=1``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from majerus import names, scrape

_CANONICAL_COLS = (
    "opponent",
    "team",
    "location",
    "team_won",
    "team_points",
    "opponent_points",
)

_CASSETTES = Path(__file__).parent / "cassettes" / "test_scrape"


def _recorded_body(cassette: str) -> str:
    """Return the largest (200 OK) response body from a recorded cassette."""
    data = yaml.safe_load((_CASSETTES / cassette).read_text())
    return max((i["response"]["body"]["string"] for i in data["interactions"]), key=len)


class _FakeResponse:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code


@pytest.mark.vcr
def test_scrape_team_basic_returns_canonical_schema() -> None:
    """A recorded basic-gamelogs page parses into the canonical schema."""
    df = scrape.scrape_team_basic("duke", 2024)

    assert df is not None
    for col in _CANONICAL_COLS:
        assert col in df.columns, f"missing canonical column {col!r}"
    # team_won is a 0/1 flag; team column is the normalized slug.
    assert set(df["team_won"].unique()) <= {0, 1}
    assert (df["team"] == "duke").all()
    # Duke played a full season's worth of games.
    assert len(df) > 20


@pytest.mark.vcr
def test_scrape_team_advanced_returns_efficiency_columns() -> None:
    """A recorded advanced-gamelogs page parses into the canonical schema."""
    df = scrape.scrape_team_advanced("duke", 2024)

    assert df is not None
    for col in _CANONICAL_COLS:
        assert col in df.columns, f"missing canonical column {col!r}"
    # Advanced page contributes efficiency / tempo metrics.
    for col in ("ORtg", "DRtg", "Pace"):
        assert col in df.columns, f"missing advanced column {col!r}"
    assert len(df) > 20


def test_scrape_sends_default_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A browser-like User-Agent is sent when the caller supplies none."""
    captured: dict = {}
    body = _recorded_body("test_scrape_team_basic_returns_canonical_schema.yaml")

    def fake_get(url: str, **kwargs: object) -> _FakeResponse:
        captured.update(kwargs)
        return _FakeResponse(body)

    monkeypatch.setattr(scrape.requests, "get", fake_get)
    scrape.scrape_team_basic("duke", 2024)

    headers = captured.get("headers") or {}
    assert "User-Agent" in headers
    assert "Mozilla" in headers["User-Agent"]


def test_scrape_respects_caller_supplied_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caller headers are merged over (and can extend) the defaults."""
    captured: dict = {}
    body = _recorded_body("test_scrape_team_basic_returns_canonical_schema.yaml")

    def fake_get(url: str, **kwargs: object) -> _FakeResponse:
        captured.update(kwargs)
        return _FakeResponse(body)

    monkeypatch.setattr(scrape.requests, "get", fake_get)
    scrape.scrape_team_basic("duke", 2024, headers={"X-Test": "1"})

    headers = captured.get("headers") or {}
    assert headers.get("X-Test") == "1"
    assert "User-Agent" in headers  # default still present


def test_scrape_retries_then_succeeds_on_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 429 is retried with backoff; a later 200 still yields data."""
    body = _recorded_body("test_scrape_team_basic_returns_canonical_schema.yaml")
    responses = [_FakeResponse("", 429), _FakeResponse("", 429), _FakeResponse(body)]
    calls = {"n": 0}

    def fake_get(url: str, **kwargs: object) -> _FakeResponse:
        resp = responses[calls["n"]]
        calls["n"] += 1
        return resp

    monkeypatch.setattr(scrape.requests, "get", fake_get)
    monkeypatch.setattr(scrape.time, "sleep", lambda *_: None)

    df = scrape.scrape_team_basic("duke", 2024)
    assert df is not None
    assert calls["n"] == 3  # two retries, then success


def test_scrape_gives_up_after_persistent_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent 429s are retried a bounded number of times, then give up."""
    calls = {"n": 0}

    def fake_get(url: str, **kwargs: object) -> _FakeResponse:
        calls["n"] += 1
        return _FakeResponse("", 429)

    monkeypatch.setattr(scrape.requests, "get", fake_get)
    monkeypatch.setattr(scrape.time, "sleep", lambda *_: None)

    df = scrape.scrape_team_basic("duke", 2024)
    assert df is None
    assert calls["n"] > 1  # retried before giving up


def test_scrape_raises_clear_error_when_table_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page with no gamelog table raises a clear, actionable error."""
    monkeypatch.setattr(
        scrape.requests,
        "get",
        lambda url, **kw: _FakeResponse("<html><body>no tables</body></html>"),
    )
    with pytest.raises(ValueError, match="layout"):
        scrape.scrape_team_basic("duke", 2024)


def test_scrape_raises_clear_error_on_unexpected_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gamelog table whose columns changed raises a clear error, not KeyError."""
    malformed = (
        '<table id="team_game_log"><thead><tr><th>foo</th><th>bar</th></tr>'
        "</thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>"
    )
    monkeypatch.setattr(
        scrape.requests, "get", lambda url, **kw: _FakeResponse(malformed)
    )
    with pytest.raises(ValueError, match="layout"):
        scrape.scrape_team_basic("duke", 2024)


def test_scrape_rejects_future_season() -> None:
    """A season ending beyond the current year is rejected as 'from the future'."""
    with pytest.raises(OSError, match="future"):
        scrape.scrape_team_basic("duke", date.today().year + 2)


def test_scrape_allows_recent_completed_season(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Last season passes validation (the bound is dynamic, not hardcoded 2024)."""
    body = _recorded_body("test_scrape_team_basic_returns_canonical_schema.yaml")
    monkeypatch.setattr(scrape.requests, "get", lambda url, **kw: _FakeResponse(body))

    df = scrape.scrape_team_basic("duke", date.today().year - 1)
    assert df is not None


@pytest.mark.vcr
def test_scrape_team_combined_merges_basic_and_advanced() -> None:
    """Combined scrape carries both basic stats and advanced metrics, once each."""
    df = scrape.scrape_team_combined("duke", 2024)

    assert df is not None
    # Basic and advanced contributions both present.
    assert "FGA" in df.columns and "ORtg" in df.columns
    # Shared metadata columns are not duplicated by the join.
    assert "_dup" not in "".join(df.columns)
    assert list(df.columns).count("opponent") == 1
    assert len(df) > 20


@pytest.mark.vcr
def test_scrape_team_combined_parses_old_season() -> None:
    """An old (2010-11) season still parses -- guards the 16-season backfill.

    Cassettes were originally 2024-only; this locks the parse for the earliest
    backfilled season so layout drift across the historical range is caught.
    """
    df = scrape.scrape_team_combined("duke", 2011)

    assert df is not None
    for col in _CANONICAL_COLS:
        assert col in df.columns, f"missing canonical column {col!r}"
    assert "FGA" in df.columns and "ORtg" in df.columns
    assert len(df) > 20


def test_scrape_combined_returns_none_when_basic_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed basic fetch yields None rather than crashing (matters in batch)."""
    monkeypatch.setattr(scrape, "scrape_team_basic", lambda *a, **k: None)
    monkeypatch.setattr(scrape, "scrape_team_advanced", lambda *a, **k: None)
    assert scrape.scrape_team_combined("duke", 2024) is None


@pytest.mark.vcr
def test_scrape_conferences_maps_teams_to_conf_slugs() -> None:
    """The season ratings page yields a clean {team: conference} slug map."""
    conf = scrape.scrape_conferences(2024)

    assert conf is not None
    assert len(conf) > 300  # essentially all of D1
    assert conf["connecticut"] == names.normalize_conf_name("Big East")
    assert conf["houston"] == names.normalize_conf_name("Big 12")
    # Every value is a canonical conference slug.
    assert all(c in names.all_confs() for c in conf.values())


@pytest.mark.network
def test_scrape_live_basic_smoke() -> None:
    """End-to-end live fetch + parse (skipped unless MAJERUS_RUN_NETWORK=1)."""
    df = scrape.scrape_team_basic("duke", 2024)
    assert df is not None
    assert len(df) > 20
    assert set(df["team_won"].unique()) <= {0, 1}
