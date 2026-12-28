import pytest
from conftest import row

from mule_detector.dataset import load_labels, open_window
from mule_detector.mules import WINDOWS

TRAIN = WINDOWS[0]


def ids(con):
    return {r[0] for r in con.execute("SELECT id FROM accounts").fetchall()}


def test_seen_holds_only_the_days_the_model_may_see(cleaned):
    path = cleaned(
        row("02 23:59", "1/A", "1/B"),
        row("03 00:00", "1/A", "1/C"),
        row("06 23:59", "1/A", "1/D"),
        row("07 00:00", "1/A", "1/E"),
    )

    con = open_window(path, WINDOWS[1])

    assert con.execute("SELECT to_id FROM seen ORDER BY ts").fetchall() == [("1_C",), ("1_D",)]


def test_seen_has_no_laundering_label(cleaned):
    con = open_window(cleaned(row("01 10:00", "1/A", "1/B", 1)), TRAIN)

    columns = [c[0] for c in con.execute("SELECT * FROM seen").description]

    assert "ts" in columns
    assert "is_laundering" not in columns


def test_accounts_are_those_that_received_from_someone_else(cleaned):
    path = cleaned(
        row("01 10:00", "1/SENDER", "1/RECEIVER"),
        row("01 11:00", "1/SELF", "1/SELF"),
        row("05 10:00", "1/SENDER", "1/LATE"),
    )

    assert ids(open_window(path, TRAIN)) == {"1_RECEIVER"}


def test_labels_keep_mules_that_cannot_be_scored(cleaned):
    path = cleaned(
        row("05 10:00", "1/SOURCE", "1/MULE", 1),
        row("06 10:00", "1/MULE", "1/END", 1),
    )

    assert set(load_labels(path, TRAIN).mules) == {"1_MULE"}


def test_other_laundering_accounts_are_listed_apart_from_mules(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", 1),
        row("05 10:00", "1/MULE", "1/END", 1),
        row("05 10:00", "1/SHOP", "1/CLIENT", 0),
        row("07 10:00", "1/LATER", "1/LATER2", 1),
    )

    assert load_labels(path, TRAIN).other_laundering == {"1_SOURCE", "1_END"}


def test_still_to_come_is_the_share_of_laundered_money_sent_after_the_sees_days(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", 1, amount=100),
        row("04 10:00", "1/MULE", "1/END", 1, amount=75),
        row("05 10:00", "1/MULE", "1/END", 1, amount=25),
        row("07 10:00", "1/MULE", "1/END", 1, amount=900),
    )

    assert load_labels(path, TRAIN).mules["1_MULE"] == pytest.approx(0.25)


def test_still_to_come_never_adds_different_currencies_together(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", 1),
        row("04 10:00", "1/MULE", "1/END", 1, amount=1_000_000, currency="Yen"),
        row("05 10:00", "1/MULE", "1/END", 1, amount=10, currency="Euro"),
    )

    # All of the yen has gone and none of the euros, so half is still to come.
    assert load_labels(path, TRAIN).mules["1_MULE"] == pytest.approx(0.5)
