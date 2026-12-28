import pytest
from conftest import row

from mule_detector.clean import clean_transactions
from mule_detector.mules import WINDOWS, count_roles, count_windows

TRAIN = WINDOWS[0]


@pytest.fixture
def cleaned(write_csv, tmp_path):
    def _clean(*rows):
        out = tmp_path / "clean.parquet"
        clean_transactions(write_csv(*rows), out)
        return out

    return _clean


def train_counts(path):
    return next(w for w in count_windows(path) if w.window == TRAIN)


def test_mule_receives_and_sends_laundering_money(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", 1),
        row("02 10:00", "1/MULE", "1/END", 1),
        row("02 11:00", "1/SHOP", "1/CLIENT", 0),
    )

    roles = count_roles(path)

    assert (roles.accounts, roles.mules, roles.send_only, roles.receive_only) == (5, 1, 1, 1)


def test_self_transfer_does_not_make_a_mule(cleaned):
    path = cleaned(
        row("01 10:00", "1/A", "1/A", 1),
        row("02 10:00", "1/A", "1/B", 1),
    )

    roles = count_roles(path)

    assert (roles.mules, roles.send_only, roles.receive_only) == (0, 1, 1)


def test_ordinary_money_in_does_not_make_a_mule(cleaned):
    path = cleaned(
        row("01 10:00", "1/A", "1/B", 0),
        row("02 10:00", "1/B", "1/C", 1),
    )

    assert count_roles(path).mules == 0


def test_window_mule_sends_in_window_after_receiving(cleaned):
    path = cleaned(
        row("04 10:00", "1/SOURCE", "1/MULE", 1),
        row("05 10:00", "1/MULE", "1/END", 1),
    )

    counts = train_counts(path)

    assert (counts.mules_agreed, counts.mules, counts.mules_scorable) == (1, 1, 1)


def test_window_label_ignores_money_received_after_the_window(cleaned):
    """Otherwise the training labels would contain facts from the test days."""
    path = cleaned(
        row("05 10:00", "1/A", "1/B", 1),
        row("09 10:00", "1/SOURCE", "1/A", 1),
    )

    counts = train_counts(path)

    assert (counts.mules_agreed, counts.mules) == (1, 0)


def test_mule_with_no_activity_in_the_sees_days_cannot_be_scored(cleaned):
    path = cleaned(
        row("05 10:00", "1/SOURCE", "1/MULE", 1),
        row("06 10:00", "1/MULE", "1/END", 1),
        row("01 10:00", "1/SHOP", "1/CLIENT", 0),
    )

    counts = train_counts(path)

    assert (counts.mules, counts.mules_scorable, counts.accounts_scorable) == (1, 0, 2)


def test_windows_cover_whole_days(cleaned):
    path = cleaned(
        row("01 00:00", "1/SOURCE", "1/MULE", 1),
        row("06 23:59", "1/MULE", "1/END", 1),
        row("07 00:00", "1/END", "1/NEXT", 1),
    )

    by_name = {w.window.name: w.mules for w in count_windows(path)}

    assert by_name == {"train": 1, "tune": 1, "test": 0}
