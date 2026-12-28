"""Train a LightGBM model on the behaviour features and score it on the tune window.

    uv run python -m mule_detector.model

The model learns from the train window. The tune window then picks the settings, so its scores
are a little too good. Only the final test, which is run once, gives a fair number.
"""

import argparse
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from mule_detector.dataset import Labels, load_labels, open_window
from mule_detector.evaluate import evaluate, print_report
from mule_detector.features import FEATURES, behaviour_features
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
    """The accounts of one window, with one row of `x` for each id."""

    ids: list[str]
    x: np.ndarray
    labels: Labels

    @property
    def is_mule(self) -> np.ndarray:
        return np.array([id in self.labels.mules for id in self.ids])


def load_table(path: Path, window: Window) -> Table:
    if window.name == "test":
        raise ValueError("The test window is kept for the final test, which is run once")
    with open_window(path, window) as con:
        # A fixed order makes the results repeat exactly.
        columns = behaviour_features(con).order("id").fetchnumpy()
    x = np.column_stack(
        [np.ma.filled(np.ma.asarray(columns[name], dtype=float), np.nan) for name in FEATURES]
    )
    return Table([str(id) for id in columns["id"]], x, load_labels(path, window))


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


def predict(models: list[lgb.Booster], table: Table, trees: int | None = None) -> dict[str, float]:
    """Average the models' scores. `trees` uses only the first trees of each model."""
    scores = np.mean([m.predict(table.x, num_iteration=trees) for m in models], axis=0)
    return dict(zip(table.ids, scores.tolist(), strict=True))


def choose(results: dict[Settings, float]) -> Settings:
    """Take the settings with the best PR-AUC, or the simplest of them if several tie."""
    return min(results, key=lambda s: (-results[s], s.leaves, s.trees, -s.min_accounts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and tune the behaviour model.")
    parser.add_argument("--data", type=Path, default=Path("data/clean/transactions.parquet"))
    path = parser.parse_args().data
    train_window, tune_window, _ = WINDOWS
    learn = load_table(path, train_window)
    start = time.perf_counter()
    tune = load_table(path, tune_window)
    feature_seconds = time.perf_counter() - start

    results, trained = {}, {}
    print("leaves  min_accounts  weighted  PR-AUC on tune by number of trees")
    print(" " * 32 + "".join(f"{trees:>9}" for trees in TREES))
    for settings in CHOICES:
        models = train(learn, settings)
        trained[replace(settings, trees=0)] = models
        line = f"{settings.leaves:>6}{settings.min_accounts:>14}{settings.weighted!s:>10}  "
        for trees in TREES:
            pr_auc = evaluate(predict(models, tune, trees), tune.labels, draws=0).pr_auc
            results[replace(settings, trees=trees)] = pr_auc
            line += f"{pr_auc:>9.5f}"
        print(line, flush=True)

    best = choose(results)
    models = trained[replace(best, trees=0)]
    print(f"\nBest: {best}\n")

    start = time.perf_counter()
    scores = predict(models, tune, best.trees)
    seconds = feature_seconds + time.perf_counter() - start
    print_report("behaviour model", tune_window, evaluate(scores, tune.labels), seconds)

    by_seed = [evaluate(predict([m], tune, best.trees), tune.labels, draws=0) for m in models]
    for name in ("precision", "pr_auc"):
        values = [getattr(r, name) for r in by_seed]
        print(f"  {name} of each seed: " + ", ".join(f"{v:.5f}" for v in values))

    gain = np.mean([m.feature_importance("gain", iteration=best.trees) for m in models], axis=0)
    print("\nWhat the model relies on most (share of its total gain)")
    for i in np.argsort(-gain)[:8]:
        print(f"  {list(FEATURES)[i]:<20}{gain[i] / gain.sum():>6.1%}")


if __name__ == "__main__":
    main()
