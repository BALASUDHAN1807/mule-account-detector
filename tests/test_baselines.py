import pytest
from conftest import row

from mule_detector.baselines import fast_pass_through, transaction_count
from mule_detector.dataset import open_window
from mule_detector.mules import WINDOWS

# Expected to fail only while the function is unwritten. Once it has code, a wrong answer fails.
to_write = pytest.mark.xfail(raises=NotImplementedError, reason="not written yet")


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


MONEY_IN = row("01 10:00", "1/PAYER", "1/A", amount=100)


@to_write
@pytest.mark.parametrize(
    ("sent", "score"),
    [
        pytest.param([row("01 16:00", "1/A", "1/B", amount=90)], 1, id="after exactly 6 hours"),
        pytest.param([row("01 16:01", "1/A", "1/B", amount=90)], 0, id="too late"),
        pytest.param([row("01 09:59", "1/A", "1/B", amount=90)], 0, id="before the money came"),
        pytest.param([row("01 11:00", "1/A", "1/B", amount=50)], 0, id="only half"),
        pytest.param(
            [
                row("01 11:00", "1/A", "1/B", amount=30),
                row("01 12:00", "1/A", "1/C", amount=30),
            ],
            1,
            id="split into two payments",
        ),
        pytest.param(
            [row("01 11:00", "1/A", "1/B", amount=90, currency="Yen")], 0, id="other currency"
        ),
        pytest.param([row("01 11:00", "1/A", "1/A", amount=90)], 0, id="sent to itself"),
        pytest.param([], 0, id="never sends"),
    ],
)
def test_fast_pass_through_of_one_payment(cleaned, sent, score):
    assert scores(fast_pass_through, cleaned(MONEY_IN, *sent))["1_A"] == score


@to_write
def test_fast_pass_through_is_the_share_of_payments_passed_on(cleaned):
    path = cleaned(
        MONEY_IN,
        row("01 11:00", "1/A", "1/B", amount=90),
        row("03 10:00", "1/PAYER", "1/A", amount=100),
    )

    assert scores(fast_pass_through, path) == {"1_A": 0.5, "1_B": 0}
