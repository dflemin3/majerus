"""Tests for team / conference name normalization."""

from __future__ import annotations

import pytest

from majerus import parser


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Duke", "duke"),
        ("North Carolina", "north-carolina"),
        ("North Carolina NCAA", "north-carolina"),
        ("BYU", "brigham-young"),
        ("Saint Louis", "saint-louis"),
    ],
)
def test_team_name_normalizer_known(raw: str, expected: str) -> None:
    assert parser.name_normalizer(raw) == expected


def test_team_name_normalizer_raises_on_unknown() -> None:
    with pytest.raises(KeyError):
        parser.name_normalizer("not a real team", ignore_errors=False)


def test_team_name_normalizer_made_tourney_flag() -> None:
    """`NCAA` suffix sets the made_tourney indicator when requested."""
    name, made = parser.name_normalizer(
        "North Carolina NCAA", made_tourney=True, return_both=True
    )
    assert name == "north-carolina"
    assert made == 1


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ACC", "acc"),
        ("Big Ten", "big-ten"),
        ("Big East", "big-east"),
    ],
)
def test_conf_name_normalizer_known(raw: str, expected: str) -> None:
    assert parser.conf_name_normalizer(raw) == expected


def test_conf_name_error_message_is_formatted() -> None:
    """Regression: the error message used to contain literally
    ``{parsed_conf}`` because the f-string prefix was missing."""
    with pytest.raises(KeyError) as excinfo:
        parser.conf_name_normalizer("not a real conf", ignore_errors=False)
    msg = str(excinfo.value)
    assert "{parsed_conf}" not in msg
    assert "not-a-real-conf" in msg or "not a real conf" in msg


def test_get_all_teams_is_sorted_unique() -> None:
    teams = parser.get_all_teams()
    assert teams == sorted(set(teams))
    assert len(teams) > 300


def test_get_all_confs_returns_canonical_list() -> None:
    confs = parser.get_all_confs()
    assert "acc" in confs
    assert "big-ten" in confs
    assert confs == sorted(set(confs))
