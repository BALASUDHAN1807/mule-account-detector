import pytest
from conftest import row

from mule_detector.api import load_results
from mule_detector.model import Settings, load_table, train
from mule_detector.mules import WINDOWS
from mule_detector.results import PARTNERS, build_results, find_flows, save_results

TRAIN = WINDOWS[0]


def test_flows_add_up_payments_and_ignore_other_days(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", amount=100),
        row("02 11:00", "1/SOURCE", "1/MULE", amount=50),
        row("02 12:00", "1/MULE", "1/END", amount=140),
        row("02 13:00", "1/MULE", "1/MULE", amount=999),  # to itself
        row("05 10:00", "1/MULE", "1/LATER", amount=999),  # after the days the model sees
    )

    got = find_flows(path, TRAIN, ["1_MULE"])["1_MULE"]

    assert (got["payers"], got["receivers"]) == (1, 1)
    came_in, went_out = got["flows"]
    assert (came_in.partner, came_in.money_in) == ("1_SOURCE", True)
    assert (came_in.payments, came_in.amount) == (2, 150)
    assert (came_in.first, came_in.last) == ("2022-09-01 10:00", "2022-09-02 11:00")
    assert (went_out.partner, went_out.money_in, went_out.amount) == ("1_END", False, 140)


def test_currencies_are_kept_apart(cleaned):
    path = cleaned(
        row("01 10:00", "1/A", "1/B", amount=10, currency="Euro"),
        row("01 11:00", "1/A", "1/B", amount=20, currency="Yen"),
    )

    got = find_flows(path, TRAIN, ["1_B"])["1_B"]

    assert got["payers"] == 1
    assert [(f.currency, f.amount) for f in got["flows"]] == [("Euro", 10), ("Yen", 20)]


def test_only_the_busiest_partners_are_kept(cleaned):
    many = [row("01 10:00", f"1/P{i:02d}", "1/B") for i in range(PARTNERS + 3)]
    path = cleaned(*many, row("01 11:00", "1/P10", "1/B"))

    got = find_flows(path, TRAIN, ["1_B"])["1_B"]

    assert got["payers"] == PARTNERS + 3
    assert len(got["flows"]) == PARTNERS
    assert got["flows"][0].partner == "1_P10"


@pytest.fixture
def results(cleaned):
    rows = [row("01 10:00", "1/SHOP", f"1/C{i}") for i in range(30)]
    for i in range(10):
        rows += [
            row("01 10:00", "1/SOURCE", f"1/M{i}", 1),
            row("01 11:00", f"1/M{i}", "1/END", 1),
            row("05 10:00", f"1/M{i}", "1/END", 1),
        ]
    path = cleaned(*rows)
    table = load_table(path, TRAIN)
    models = train(table, Settings(3, 5, False, 20), seeds=(0,))
    return build_results("Test model", models, 20, table, path, TRAIN, top=12)


def test_results_are_ranked_by_score(results):
    scores = [a.score for a in results.accounts]

    assert [a.rank for a in results.accounts] == list(range(1, 13))
    assert scores == sorted(scores, reverse=True)
    assert all(a.id.startswith("1_M") for a in results.accounts[:10])
    assert results.accounts_scored == 41


def test_the_file_reads_back_the_same(results, tmp_path):
    file = tmp_path / "new" / "results.json"

    save_results(results, file)

    assert load_results(file) == results
