import math

import numpy as np
import pytest

from mule_detector.dataset import Labels
from mule_detector.features import FEATURES
from mule_detector.graph import GRAPH_FEATURES
from mule_detector.model import Settings, Table, train
from mule_detector.reasons import TEMPLATES, explain

SETTINGS = Settings(leaves=3, min_accounts=5, weighted=False, trees=20)


@pytest.fixture(scope="module")
def table():
    """Accounts that are mules when they sent many payments. The wire share is noise."""
    rng = np.random.default_rng(1)
    x = np.column_stack([rng.integers(0, 20, 600), rng.random(600)]).astype(float)
    ids = [f"1_{i}" for i in range(600)]
    mules = {id: 1.0 for id, sent in zip(ids, x[:, 0], strict=True) if sent >= 17}
    return Table(ids, ("payments_out", "wire_share"), x, Labels(mules, frozenset()))


@pytest.fixture(scope="module")
def models(table):
    return train(table, SETTINGS, seeds=(0, 1))


def test_every_feature_has_a_template():
    assert set(TEMPLATES) == {*FEATURES, *GRAPH_FEATURES}


@pytest.mark.parametrize("name", TEMPLATES)
@pytest.mark.parametrize("value", [0.0, 0.4, 1.0, 25.0, math.nan])
def test_every_template_makes_a_sentence(name, value):
    sentence = TEMPLATES[name].sentence(value)

    assert "{" not in sentence and "nan" not in sentence


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("payments_in", 1, "It received 1 payment"),
        ("payments_in", 1200, "It received 1,200 payments"),
        ("passed_on_6h", 0.955, "It passed on 96% of its incoming payments within 6 hours"),
        ("hours_to_send", 0, "After money came in, it usually sent some out within 0 minutes"),
        ("hours_to_send", 1, "After money came in, it usually sent some out within 1 hour"),
        ("hours_to_send", math.nan, "It sent no money after receiving some"),
        ("receivers", 0, "It sent no money in these days"),
    ],
)
def test_sentences(name, value, expected):
    assert TEMPLATES[name].sentence(value) == expected


def test_strongest_reason_is_the_feature_that_makes_a_mule(models, table):
    mule = next(iter(table.labels.mules))

    reasons = explain(models, SETTINGS.trees, table, [mule])[mule]

    assert reasons[0].feature == "payments_out"
    assert reasons[0].typical.endswith("payments")
    assert 0.5 < reasons[0].share <= 1


def test_reasons_never_include_what_lowered_the_score(models, table):
    quiet = table.ids[int(np.argmin(table.x[:, 0]))]

    reasons = explain(models, SETTINGS.trees, table, [quiet])[quiet]

    assert "payments_out" not in [r.feature for r in reasons]


def test_top_limits_the_reasons(models, table):
    found = explain(models, SETTINGS.trees, table, table.ids, top=1)

    assert max(len(reasons) for reasons in found.values()) == 1


def test_the_same_sentence_is_not_repeated():
    # Both features read "It sent no money in these days" for an account that sent nothing.
    x = np.zeros((400, 2))
    x[40:] = np.random.default_rng(0).integers(1, 9, (360, 2))
    ids = [str(i) for i in range(400)]
    data = Table(ids, ("payments_out", "receivers"), x, Labels({i: 1.0 for i in ids[:40]}, set()))

    reasons = explain(train(data, SETTINGS, (0, 1, 2)), SETTINGS.trees, data, ["0"])["0"]

    assert [r.text for r in reasons] == ["It sent no money in these days"]
