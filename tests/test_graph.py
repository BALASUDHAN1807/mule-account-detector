import pytest
from conftest import row

from mule_detector.dataset import open_window
from mule_detector.graph import GRAPH_FEATURES, GRAPH_GROUPS, graph_features
from mule_detector.mules import WINDOWS


@pytest.fixture
def graph(cleaned):
    """Take payments such as "A>B" on day 1 and return the features of each account."""

    def _graph(*payments, extra=()):
        rows = [row("01 10:00", *(f"1/{x}" for x in p.split(">"))) for p in payments]
        table = graph_features(open_window(cleaned(*rows, *extra), WINDOWS[0]))
        assert table.columns == ["id", *GRAPH_FEATURES]
        return {r[0][2:]: dict(zip(table.columns, r, strict=True)) for r in table.fetchall()}

    return _graph


def test_every_feature_is_in_one_group():
    grouped = [name for names in GRAPH_GROUPS.values() for name in names]

    assert sorted(grouped) == sorted(GRAPH_FEATURES)


def test_only_accounts_to_score_get_a_row(graph):
    assert set(graph("PAYER>A", "A>B", "SELF>SELF")) == {"A", "B"}


def test_counts_different_payers_and_receivers(graph):
    got = graph("P>A", "P>A", "Q>A", "A>X", "A>A")["A"]

    assert (got["payers"], got["receivers"]) == (2, 1)


def test_largest_shares_show_reliance_on_one_partner(graph):
    got = graph("P>A", "P>A", "P>A", "Q>A", "A>X", "A>Y")

    assert got["A"]["largest_payer_share"] == pytest.approx(0.75)
    assert got["A"]["largest_receiver_share"] == pytest.approx(0.5)
    assert got["X"]["largest_receiver_share"] is None


def test_cycle_length_is_the_shortest_way_back(graph):
    got = graph("A>B", "B>C", "C>D", "D>A", "C>A", "D>E")

    assert got["A"]["cycle_length"] == 3
    assert got["D"]["cycle_length"] == 4
    assert got["E"]["cycle_length"] is None


@pytest.mark.parametrize(("length", "expected"), [(10, 10), (11, None)])
def test_very_long_cycles_are_ignored(graph, length, expected):
    got = graph(*(f"{i}>{(i + 1) % length}" for i in range(length)))

    assert got["0"]["cycle_length"] == expected


def test_two_way_partners(graph):
    got = graph("A>B", "B>A", "A>C", "C>A", "A>D")

    assert got["A"]["two_way_partners"] == 2
    assert got["D"]["two_way_partners"] == 0


def test_shared_source_finds_money_split_and_gathered_again(graph):
    got = graph("S>M1", "S>M2", "S>M3", "M1>A", "M2>A", "M3>A", "Z>A")

    assert got["A"]["shared_source"] == 3
    assert got["M1"]["shared_source"] == 0


def test_two_steps_away_leaves_out_the_account_itself(graph):
    got = graph("P>A", "A>P", "A>X", "X>Y", "X>Z")["A"]

    assert got["receivers_two_steps"] == 2


def test_fans_of_its_partners(graph):
    got = graph("P>A", "P>B", "P>C", "Q>A", "A>X", "B>X", "A>Y")["A"]

    assert got["payer_fan_out"] == 3
    assert got["receiver_fan_in"] == 2


def test_pagerank_is_higher_where_money_gathers(graph):
    got = graph("P>A", "Q>A", "R>A", "P>B")

    assert got["A"]["pagerank"] > got["B"]["pagerank"]


def test_core_is_higher_in_a_tight_group(graph):
    got = graph("A>B", "B>C", "C>A", "A>LEAF")

    assert (got["A"]["core"], got["LEAF"]["core"]) == (2, 1)


def test_payments_after_the_sees_days_change_nothing(graph):
    assert graph("P>A") == graph("P>A", extra=[row("05 00:00", "1/A", "1/P")])
