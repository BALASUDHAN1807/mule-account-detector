"""Train LightGBM with and without the graph features, and compare them on the tune window.

    uv run python -m mule_detector.model

Both models learn from the train window and choose from the same settings, so any gain comes from
the graph features. The tune window picks the settings, so its scores are a little too good. Only
the final test, which is run once, gives a fair number.
"""

import argparse
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from mule_detector.dataset import Labels, load_labels, open_window
from mule_detector.evaluate import Gain, compare, evaluate, pr_auc, print_report
from mule_detector.features import FEATURES, behaviour_features
from mule_detector.graph import GRAPH_FEATURES, GRAPH_GROUPS, graph_features
from mule_detector.mules import WINDOWS, Window

SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Settings:
    # Most groups one tree may split the accounts into.
    leaves: int
    # Fewest accounts allowed in a group. A higher number makes the model more careful.
    min_accounts: int
    # Whether mules count for more, so that mules and other accounts weigh the same in total.
    weighted: bool
    trees: int


TREES = (25, 50, 100, 200, 400)
CHOICES = [
    Settings(leaves, min_accounts, weighted, max(TREES))
    for leaves, min_accounts, weighted in product((4, 8, 16), (50, 500), (False, True))
]


@dataclass(frozen=True)
class Table:
    """The accounts of one window. `x` has a row for each id and a column for each name."""

    ids: list[str]
    names: tuple[str, ...]
    x: np.ndarray
    labels: Labels

    @property
    def is_mule(self) -> np.ndarray:
        return np.array([id in self.labels.mules for id in self.ids])

    def only(self, names: Iterable[str]) -> "Table":
        """Keep only the named features."""
        names = tuple(names)
        return replace(self, names=names, x=self.x[:, [self.names.index(n) for n in names]])


def load_table(path: Path, window: Window) -> Table:
    """Work out every behaviour and graph feature for a window, and add the answers."""
    if window.name == "test":
        raise ValueError("The test window is kept for the final test, which is run once")
    with open_window(path, window) as con:
        # A fixed order makes the results repeat exactly.
        behaviour = behaviour_features(con).order("id").fetchnumpy()
        graph = graph_features(con).order("id").fetchnumpy()
    ids = [str(id) for id in behaviour["id"]]
    if ids != [str(id) for id in graph["id"]]:
        raise ValueError("The behaviour and graph features cover different accounts")
    columns = {**behaviour, **graph}
    names = (*FEATURES, *GRAPH_FEATURES)
    x = np.column_stack(
        [np.ma.filled(np.ma.asarray(columns[name], dtype=float), np.nan) for name in names]
    )
    return Table(ids, names, x, load_labels(path, window))


def train(table: Table, settings: Settings, seeds: tuple[int, ...] = SEEDS) -> list[lgb.Booster]:
    """Train one model per seed. The seed decides which rows and features each tree sees."""
    is_mule = table.is_mule
    mules = int(is_mule.sum())
    return [
        lgb.train(
            {
                "objective": "binary",
                "num_leaves": settings.leaves,
                "min_data_in_leaf": settings.min_accounts,
                "scale_pos_weight": (len(is_mule) - mules) / mules if settings.weighted else 1,
                "learning_rate": 0.03,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "seed": seed,
                "deterministic": True,
                "force_row_wise": True,
                "verbose": -1,
            },
            lgb.Dataset(table.x, is_mule.astype(int)),
            num_boost_round=settings.trees,
        )
        for seed in seeds
    ]


def _average(models: list[lgb.Booster], table: Table, trees: int | None) -> np.ndarray:
    return np.mean([m.predict(table.x, num_iteration=trees) for m in models], axis=0)


def predict(models: list[lgb.Booster], table: Table, trees: int | None = None) -> dict[str, float]:
    """Average the models' scores. `trees` uses only the first trees of each model."""
    return dict(zip(table.ids, _average(models, table, trees).tolist(), strict=True))


def choose(results: dict[Settings, float]) -> Settings:
    """Take the settings with the best PR-AUC, or the simplest of them if several tie."""
    return min(results, key=lambda s: (-results[s], s.leaves, s.trees, -s.min_accounts))


@dataclass(frozen=True)
class Tuned:
    settings: Settings
    models: list[lgb.Booster]
    scores: dict[str, float]


def tune(
    learn: Table,
    check: Table,
    choices: Sequence[Settings] = CHOICES,
    trees: Sequence[int] = TREES,
) -> Tuned:
    """Train on `learn` with every choice, and keep the one that ranks `check` best."""
    is_mule, all_mules = check.is_mule, len(check.labels.mules)
    results, trained = {}, {}
    print("leaves  min_accounts  weighted  PR-AUC by number of trees")
    print(" " * 32 + "".join(f"{count:>9}" for count in trees))
    for choice in choices:
        choice = replace(choice, trees=max(trees))
        trained[choice] = train(learn, choice)
        line = f"{choice.leaves:>6}{choice.min_accounts:>14}{choice.weighted!s:>10}  "
        for count in trees:
            area = pr_auc(_average(trained[choice], check, count), is_mule, all_mules)
            results[replace(choice, trees=count)] = area
            line += f"{area:>9.5f}"
        print(line, flush=True)
    best = choose(results)
    models = trained[replace(best, trees=max(trees))]
    return Tuned(best, models, predict(models, check, best.trees))


def _print_gain(name: str, gain: Gain) -> None:
    (p_low, p_high), (a_low, a_high) = gain.precision_range, gain.pr_auc_range
    print(f"{name:<26}{gain.precision:>+8.1%} ({p_low:+.1%} to {p_high:+.1%})", end="")
    print(f"{gain.pr_auc:>+11.4f} ({a_low:+.4f} to {a_high:+.4f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the model with and without the graph.")
    parser.add_argument("--data", type=Path, default=Path("data/clean/transactions.parquet"))
    path = parser.parse_args().data
    train_window, tune_window, _ = WINDOWS
    learn = load_table(path, train_window)
    start = time.perf_counter()
    check = load_table(path, tune_window)
    feature_seconds = time.perf_counter() - start

    tuned = {}
    for name, features in {
        "behaviour": tuple(FEATURES),
        "behaviour + graph": (*FEATURES, *GRAPH_FEATURES),
    }.items():
        print(f"\n=== {name}: {len(features)} features ===")
        best = tuned[name] = tune(learn.only(features), check.only(features))
        print(f"Best: {best.settings}\n")

        start = time.perf_counter()
        predict(best.models, check.only(features), best.settings.trees)
        seconds = feature_seconds + time.perf_counter() - start
        print_report(name, tune_window, evaluate(best.scores, check.labels), seconds)
        for measure in ("precision", "pr_auc"):
            values = []
            for model in best.models:
                scores = predict([model], check.only(features), best.settings.trees)
                values.append(getattr(evaluate(scores, check.labels, draws=0), measure))
            print(f"  {measure} of each seed: " + ", ".join(f"{v:.4f}" for v in values))

        gain = np.mean(
            [m.feature_importance("gain", iteration=best.settings.trees) for m in best.models],
            axis=0,
        )
        print("  relies most on: ", end="")
        print(", ".join(f"{features[i]} {gain[i] / gain.sum():.0%}" for i in np.argsort(-gain)[:8]))

    behaviour, graph = tuned.values()
    print("\n=== Does the graph help? ===")
    print("Change (95% range). A range that stays above 0 is a clear gain.")
    print(f"{'':<26}{'top-100 precision':>28}{'PR-AUC':>30}")
    _print_gain("Adding the graph", compare(graph.scores, behaviour.scores, check.labels))
    for group, members in GRAPH_GROUPS.items():
        kept = [n for n in check.names if n not in members]
        models = train(learn.only(kept), graph.settings)
        without = predict(models, check.only(kept))
        _print_gain(f"  part from {group}", compare(graph.scores, without, check.labels))


if __name__ == "__main__":
    main()
