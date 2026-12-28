import pytest
from conftest import row

from mule_detector.dataset import open_window
from mule_detector.features import FEATURES, behaviour_features
from mule_detector.mules import WINDOWS


@pytest.fixture
def features(cleaned):
    """Return the features of account 1/A in the train window."""

    def _features(*rows):
        table = behaviour_features(open_window(cleaned(*rows), WINDOWS[0]))
        return {r[0]: dict(zip(table.columns, r, strict=True)) for r in table.fetchall()}["1_A"]

    return _features


def paid(when, amount=100, **kwargs):
    return row(when, "1/PAYER", "1/A", amount=amount, **kwargs)


def sent(when, amount=100, **kwargs):
    return row(when, "1/A", "1/SHOP", amount=amount, **kwargs)


def test_one_row_for_every_account_to_score_and_the_listed_columns(cleaned):
    con = open_window(
        cleaned(paid("01 10:00"), sent("01 11:00"), row("02 10:00", "1/B", "1/B")), WINDOWS[0]
    )

    table = behaviour_features(con)

    assert table.columns == ["id", *FEATURES]
    assert sorted(r[0] for r in table.fetchall()) == ["1_A", "1_SHOP"]


def test_counts_payments_in_and_out_without_transfers_to_itself(features):
    got = features(
        paid("01 10:00"), paid("01 11:00"), sent("02 10:00"), row("02 11:00", "1/A", "1/A")
    )

    assert (got["payments_in"], got["payments_out"]) == (2, 1)
    assert got["out_share"] == pytest.approx(1 / 3)


def test_passed_on_within_6_and_24_hours(features):
    got = features(
        paid("01 00:00"), sent("01 05:00"), paid("02 00:00"), sent("02 20:00"), paid("04 00:00")
    )

    assert got["passed_on_6h"] == pytest.approx(1 / 3)
    assert got["passed_on_24h"] == pytest.approx(2 / 3)


def test_hours_to_next_payment_out_is_the_middle_wait(features):
    got = features(paid("01 00:00"), paid("01 08:00"), sent("01 10:00"), paid("04 00:00"))

    # Waits of 10 and 2 hours. Nothing was sent after the last payment in.
    assert got["hours_to_send"] == pytest.approx(6)


def test_hours_to_send_is_empty_when_nothing_was_sent_afterwards(features):
    assert features(sent("01 09:00"), paid("01 10:00"))["hours_to_send"] is None


def test_amounts_are_compared_with_the_usual_payment_in_that_currency(features):
    got = features(
        paid("01 10:00", 200),
        row("01 10:00", "1/X", "1/Y", amount=100),
        row("01 10:00", "1/X", "1/Y", amount=100),
        paid("01 11:00", 40_000, currency="Yen"),
        row("01 10:00", "1/X", "1/Y", amount=10_000, currency="Yen"),
        row("01 10:00", "1/X", "1/Y", amount=10_000, currency="Yen"),
    )

    # 2 times the usual dollar payment and 4 times the usual yen payment.
    assert got["middle_size_in"] == pytest.approx(3)
    assert got["largest_size_in"] == pytest.approx(4)
    assert got["middle_size_out"] is None


def test_out_to_in_ratio_uses_money_not_counts(features):
    got = features(paid("01 10:00", 100), sent("01 11:00", 30), sent("01 12:00", 60))

    assert got["money_out_to_in"] == pytest.approx(0.9)


def test_currencies_are_those_the_account_itself_used(features):
    got = features(
        paid("01 10:00", currency="Euro"), paid("01 11:00", currency="Yen", to_currency="Euro")
    )

    assert got["currencies"] == 1


def test_payment_format_shares(features):
    got = features(
        paid("01 10:00", payment_format="ACH"),
        paid("01 11:00", payment_format="ACH"),
        sent("01 12:00", payment_format="Bitcoin"),
        sent("01 13:00", payment_format="Credit Card"),
    )

    assert got["ach_share"] == pytest.approx(0.5)
    assert got["bitcoin_share"] == pytest.approx(0.25)
    assert got["credit_card_share"] == pytest.approx(0.25)
    assert got["cash_share"] == got["cheque_share"] == got["wire_share"] == 0


def test_nothing_after_the_sees_days_changes_a_feature(features):
    early = (paid("04 23:00"), sent("04 23:30"))

    assert features(*early) == features(*early, sent("05 00:00", 999), paid("05 01:00", 999))
