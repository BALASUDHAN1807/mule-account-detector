import math

import numpy as np
import pytest

from mule_detector.dataset import Labels
from mule_detector.evaluate import check_scores, compare, evaluate, pr_auc


def labels(mules, other=()):
    if not isinstance(mules, dict):
        mules = dict.fromkeys(mules, 1.0)
    return Labels(mules=mules, other_laundering=frozenset(other))


def test_precision_and_recall_in_the_top_alerts():
    scores = {"a": 9, "b": 8, "c": 7, "d": 6}

    report = evaluate(scores, labels("acd"), top=2)

    assert report.precision == pytest.approx(1 / 2)
    assert report.recall == pytest.approx(1 / 3)


def test_mules_without_a_score_still_count_as_missed():
    report = evaluate({"a": 2, "b": 1}, labels("az"), top=1)

    assert (report.mules, report.mules_not_scored) == (2, 1)
    assert report.recall == pytest.approx(1 / 2)
    assert report.pr_auc == pytest.approx(1 / 2)


def test_pr_auc_by_hand():
    # Mules at ranks 1 and 3: (1/1 + 2/3) / 2
    report = evaluate({"a": 4, "b": 3, "c": 2, "d": 1}, labels("ac"))

    assert report.pr_auc == pytest.approx((1 + 2 / 3) / 2)


def test_tied_scores_give_the_average_over_all_orders():
    """Otherwise the result would depend on the order the accounts happen to arrive in."""
    report = evaluate({"a": 5, "b": 1, "c": 1, "d": 1, "e": 1}, labels("b"), top=2)

    assert report.precision == pytest.approx(1 / 4 / 2)


def test_alerts_to_catch_half_the_mules():
    scores = {"a": 5, "b": 4, "c": 3, "d": 2, "e": 1}

    assert evaluate(scores, labels("bdez")).alerts_for_half == 4


def test_alerts_for_half_is_none_when_too_few_mules_are_scored():
    assert evaluate({"a": 1}, labels("axyz")).alerts_for_half is None


def test_still_to_come_averages_over_the_mules_caught():
    scores = {"a": 3, "b": 2, "c": 1}

    report = evaluate(scores, labels({"a": 0.2, "b": 0.6, "c": 1.0}), top=2)

    assert report.still_to_come == pytest.approx(0.4)


def test_still_to_come_is_none_when_no_mule_is_caught():
    assert evaluate({"a": 2, "b": 1}, labels("b"), top=1).still_to_come is None


def test_other_laundering_accounts_in_the_top_are_counted():
    report = evaluate({"a": 3, "b": 2, "c": 1}, labels("a", other="bc"), top=2)

    assert report.other_laundering == pytest.approx(1)


def test_ranges_contain_the_score_and_repeat_exactly():
    scores = {str(i): -i for i in range(1000)}
    found = labels([str(i) for i in range(0, 200, 4)])

    first, second = evaluate(scores, found), evaluate(scores, found)

    low, high = first.precision_range
    assert low < first.precision < high
    assert first.pr_auc_range[0] < first.pr_auc < first.pr_auc_range[1]
    assert first == second


def test_ranges_can_be_left_out():
    report = evaluate({"a": 2, "b": 1}, labels("a"), draws=0)

    assert report.pr_auc == pytest.approx(1)
    assert all(math.isnan(end) for end in report.pr_auc_range)


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        ([("a", 1)], "no score"),
        ([("a", 1), ("b", 1), ("b", 2)], "more than one"),
        ([("a", 1), ("b", 1), ("c", 1)], "not in the accounts table"),
        ([("a", 1), ("b", None)], "empty"),
        ([("a", 1), ("b", float("nan"))], "empty"),
    ],
)
def test_bad_scores_are_refused_with_a_reason(rows, problem):
    with pytest.raises(ValueError, match=problem):
        check_scores(rows, {"a", "b"})


def test_good_scores_pass_the_check():
    assert check_scores([("a", 1), ("b", 2)], {"a", "b"}) == {"a": 1.0, "b": 2.0}


def test_gain_is_the_difference_between_two_rankings():
    better, worse = {"a": 3, "b": 2, "c": 1}, {"a": 1, "b": 3, "c": 2}

    gain = compare(better, worse, labels("a"), top=1)

    assert gain.precision == pytest.approx(1)
    assert gain.pr_auc == pytest.approx(1 - 1 / 3)


def test_gain_ranges_use_the_same_draws_for_both_rankings():
    scores = {str(i): -i for i in range(300)}
    found = labels([str(i) for i in range(0, 100, 5)])

    same = compare(scores, dict(reversed(scores.items())), found)

    assert same.precision_range == same.pr_auc_range == (0, 0)


def test_gain_needs_the_same_accounts():
    with pytest.raises(ValueError, match="same accounts"):
        compare({"a": 1}, {"b": 1}, labels("a"))


def test_quick_pr_auc_matches_the_report():
    scores = {"a": 4, "b": 3, "c": 3, "d": 1}

    quick = pr_auc(np.array([4, 3, 3, 1]), np.array([False, True, False, True]), all_mules=3)

    assert quick == pytest.approx(evaluate(scores, labels("bdz"), draws=0).pr_auc)
