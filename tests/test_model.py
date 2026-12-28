import numpy as np
import pytest
from conftest import row

from mule_detector.dataset import Labels
from mule_detector.evaluate import evaluate
from mule_detector.features import FEATURES
from mule_detector.graph import GRAPH_FEATURES
from mule_detector.model import Settings, Table, choose, load_table, predict, train, tune
from mule_detector.mules import WINDOWS

QUICK = Settings(leaves=3, min_accounts=5, weighted=False, trees=20)


def table(seed, accounts=600):
    """Accounts where a high first feature makes a mule and the second is noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(accounts, 2))
    ids = [f"{seed}_{i}" for i in range(accounts)]
    mules = {id: 1.0 for id, value in zip(ids, x[:, 0], strict=True) if value > 1.5}
    return Table(ids, ("signal", "noise"), x, Labels(mules, frozenset()))


def test_model_ranks_unseen_mules_first():
    unseen = table(2)

    scores = predict(train(table(1), QUICK, seeds=(0,)), unseen)

    assert evaluate(scores, unseen.labels, top=20).precision > 0.9


@pytest.mark.parametrize("weighted", [True, False])
def test_same_seed_gives_the_same_scores(weighted):
    settings = Settings(leaves=3, min_accounts=5, weighted=weighted, trees=20)

    first, second = (predict(train(table(1), settings, (3,)), table(2)) for _ in range(2))

    assert first == second


def test_scores_are_the_average_over_the_seeds():
    data, unseen = table(1), table(2)
    one, two = (predict(train(data, QUICK, (seed,)), unseen) for seed in (0, 1))

    both = predict(train(data, QUICK, (0, 1)), unseen)

    assert one != two
    assert both["2_0"] == pytest.approx((one["2_0"] + two["2_0"]) / 2)


def test_empty_features_are_allowed():
    data = table(1)
    data.x[::3, 1] = np.nan

    assert len(predict(train(data, QUICK, (0,)), data)) == 600


def test_fewer_trees_can_be_read_from_a_longer_model():
    data, unseen = table(1), table(2)
    longer = Settings(leaves=3, min_accounts=5, weighted=False, trees=40)

    cut = predict(train(data, longer, (0,)), unseen, trees=20)

    assert cut == pytest.approx(predict(train(data, QUICK, (0,)), unseen))


def test_choose_takes_the_best_pr_auc():
    worse, better = QUICK, Settings(leaves=7, min_accounts=5, weighted=True, trees=20)

    assert choose({worse: 0.1, better: 0.2}) == better


def test_choose_takes_the_simpler_settings_when_tied():
    simple = Settings(leaves=3, min_accounts=50, weighted=False, trees=20)
    complex_ = Settings(leaves=15, min_accounts=5, weighted=False, trees=200)

    assert choose({complex_: 0.2, simple: 0.2}) == simple


def test_load_table_lines_up_ids_features_and_labels(cleaned):
    path = cleaned(
        row("01 10:00", "1/SOURCE", "1/MULE", 1),
        row("01 11:00", "1/SOURCE", "1/MULE", 1),
        row("05 10:00", "1/MULE", "1/END", 1),
        row("01 10:00", "1/SHOP", "1/CLIENT"),
    )

    got = load_table(path, WINDOWS[0])

    payments_in = got.only(["payments_in"]).x[:, 0]
    assert dict(zip(got.ids, payments_in, strict=True)) == {"1_MULE": 2, "1_CLIENT": 1}
    assert got.is_mule.tolist() == [id == "1_MULE" for id in got.ids]


def test_load_table_refuses_the_test_window(cleaned):
    with pytest.raises(ValueError, match="final test"):
        load_table(cleaned(row("05 10:00", "1/A", "1/B")), WINDOWS[2])


def test_table_has_behaviour_and_graph_features(cleaned):
    got = load_table(cleaned(row("01 10:00", "1/A", "1/B")), WINDOWS[0])

    assert got.names == (*FEATURES, *GRAPH_FEATURES)
    assert got.x.shape == (1, len(got.names))


def test_only_keeps_the_named_features_in_order():
    data = table(1)

    got = data.only(["noise", "signal"])

    assert got.names == ("noise", "signal")
    assert got.x[:, 0].tolist() == data.x[:, 1].tolist()
    assert got.ids == data.ids


def test_tune_returns_the_best_settings_and_their_scores():
    choices = [QUICK, Settings(leaves=2, min_accounts=250, weighted=False, trees=20)]
    unseen = table(2)

    best = tune(table(1), unseen, choices, trees=(20,))

    assert best.settings == QUICK
    assert best.scores == predict(train(table(1), QUICK), unseen)
