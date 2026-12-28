from conftest import row

from mule_detector.baselines import transaction_count
from mule_detector.dataset import open_window
from mule_detector.mules import WINDOWS


def scores(function, path):
    return dict(function(open_window(path, WINDOWS[0])).fetchall())


def test_transaction_count_adds_payments_in_and_out(cleaned):
    path = cleaned(
        row("01 10:00", "1/A", "1/B"),
        row("02 10:00", "1/A", "1/B"),
        row("03 10:00", "1/B", "1/A"),
    )

    assert scores(transaction_count, path) == {"1_A": 3, "1_B": 3}


def test_transaction_count_ignores_transfers_to_itself(cleaned):
    path = cleaned(
        row("01 10:00", "1/A", "1/B"),
        row("01 11:00", "1/B", "1/B"),
    )

    assert scores(transaction_count, path) == {"1_B": 1}


def test_transaction_count_scores_only_the_accounts_table(cleaned):
    path = cleaned(
        row("01 10:00", "1/SENDER", "1/A"),
        row("01 11:00", "1/A", "1/C"),
    )

    # SENDER received nothing, so it is not in `accounts` and gets no score.
    assert scores(transaction_count, path) == {"1_A": 2, "1_C": 1}
