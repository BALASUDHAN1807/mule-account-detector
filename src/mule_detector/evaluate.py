"""Score a baseline against the project's success measures.

    uv run python -m mule_detector.evaluate transaction_count --window tune

The test window is not offered here, because the final test is run only once.
"""

import argparse
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mule_detector.baselines import BASELINES
from mule_detector.dataset import Labels, load_labels, open_window
from mule_detector.mules import WINDOWS, Window

Range = tuple[float, float]


@dataclass(frozen=True)
class Report:
    accounts: int
    mules: int
    # Mules that got no score. They count as missed in recall, PR-AUC and alerts_for_half.
    mules_not_scored: int
    precision: float
    precision_range: Range
    recall: float
    pr_auc: float
    pr_auc_range: Range
    # None if fewer than half the mules have a score.
    alerts_for_half: int | None
    # Average share of laundered money not yet sent, over the mules in the top alerts.
    still_to_come: float | None
    # Accounts in the top alerts that touched laundering money without being mules.
    other_laundering: float


def check_scores(rows: Iterable[tuple[str, float]], accounts: set[str]) -> dict[str, float]:
    """Stop if any account lacks a usable score, or has more than one."""
    rows = list(rows)
    scores = dict(rows)
    if len(scores) != len(rows):
        raise ValueError(f"{len(rows) - len(scores):,} accounts have more than one score")
    if extra := scores.keys() - accounts:
        raise ValueError(f"{len(extra):,} scored ids are not in the accounts table")
    if missing := accounts - scores.keys():
        raise ValueError(f"{len(missing):,} accounts have no score, such as {min(missing)}")
    empty = [id for id, score in rows if score is None or math.isnan(score)]
    if empty:
        raise ValueError(f"{len(empty):,} scores are empty, such as the one for {min(empty)}")
    return {id: float(score) for id, score in rows}


def _top_weights(sizes: np.ndarray, top: int) -> np.ndarray:
    """For each group of tied accounts, the chance that a member is in the top alerts."""
    before = np.cumsum(sizes) - sizes
    return np.clip((top - before) / np.maximum(sizes, 1), 0, 1)


def _precision(sizes: np.ndarray, mules: np.ndarray, top: int) -> float:
    return float((_top_weights(sizes, top) * mules).sum() / max(min(top, sizes.sum()), 1))


def _pr_auc(sizes: np.ndarray, mules: np.ndarray, all_mules: int) -> float:
    if all_mules == 0:
        return math.nan
    precision = np.cumsum(mules) / np.maximum(np.cumsum(sizes), 1)
    return float((precision * mules).sum() / all_mules)


def _alerts_for_half(sizes: np.ndarray, mules: np.ndarray, all_mules: int) -> int | None:
    found = np.cumsum(mules)
    if all_mules == 0 or found[-1] < all_mules / 2:
        return None
    group = int(np.searchsorted(found, all_mules / 2))
    needed = all_mules / 2 - (found[group] - mules[group])
    before = sizes[:group].sum()
    return math.ceil(before + sizes[group] * needed / mules[group])


def _group_starts(ranked_values: np.ndarray) -> np.ndarray:
    """Accounts with the same score form one group. Return where each group begins."""
    return np.flatnonzero(np.r_[True, ranked_values[1:] != ranked_values[:-1]])


def pr_auc(values: np.ndarray, is_mule: np.ndarray, all_mules: int) -> float:
    """Only the PR-AUC, for trying many settings quickly."""
    order = np.argsort(-values)
    starts = _group_starts(values[order])
    mules = np.add.reduceat(is_mule[order].astype(int), starts)
    return _pr_auc(np.diff(np.r_[starts, len(values)]), mules, all_mules)


def _middle_95(results: list[float]) -> Range:
    if not results:
        return math.nan, math.nan
    low, high = np.nanpercentile(results, [2.5, 97.5])
    return float(low), float(high)


def evaluate(
    scores: dict[str, float], labels: Labels, top: int = 100, draws: int = 500, seed: int = 0
) -> Report:
    """Measure a ranking.

    Tied scores get the average result over every order they could be in. The ranges are 95%
    bootstrap ranges: they show how much the result moves when the accounts are resampled.
    With `draws=0` they are left out, which is faster.
    """
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    values = np.array([scores[id] for id in ranked])
    is_mule = np.array([id in labels.mules for id in ranked])
    is_other = np.array([id in labels.other_laundering for id in ranked])
    share = np.array([labels.mules.get(id, 0.0) for id in ranked])

    starts = _group_starts(values)

    def grouped(per_account: np.ndarray) -> np.ndarray:
        return np.add.reduceat(per_account, starts)

    sizes, mules = grouped(np.ones(len(ranked), dtype=int)), grouped(is_mule.astype(int))
    all_mules = len(labels.mules)
    not_scored = all_mules - int(mules.sum())
    weights = _top_weights(sizes, top)
    caught = float((weights * mules).sum())

    rng = np.random.default_rng(seed)
    precisions, pr_aucs = [], []
    for _ in range(draws):
        copies = rng.poisson(1, len(ranked))
        drawn, drawn_mules = grouped(copies), grouped(copies * is_mule)
        if drawn.sum() == 0:
            continue
        precisions.append(_precision(drawn, drawn_mules, top))
        drawn_all = int(drawn_mules.sum()) + rng.poisson(1, not_scored).sum()
        pr_aucs.append(_pr_auc(drawn, drawn_mules, drawn_all))

    return Report(
        accounts=len(ranked),
        mules=all_mules,
        mules_not_scored=not_scored,
        precision=_precision(sizes, mules, top),
        precision_range=_middle_95(precisions),
        recall=caught / all_mules if all_mules else math.nan,
        pr_auc=_pr_auc(sizes, mules, all_mules),
        pr_auc_range=_middle_95(pr_aucs),
        alerts_for_half=_alerts_for_half(sizes, mules, all_mules),
        still_to_come=float((weights * grouped(share)).sum()) / caught if caught else None,
        other_laundering=float((weights * grouped(is_other.astype(int))).sum()),
    )


@dataclass(frozen=True)
class Gain:
    """How much better one ranking is than another. A range above 0 is a clear gain."""

    precision: float
    precision_range: Range
    pr_auc: float
    pr_auc_range: Range


def compare(
    new: dict[str, float],
    old: dict[str, float],
    labels: Labels,
    top: int = 100,
    draws: int = 1000,
    seed: int = 0,
) -> Gain:
    """Measure how much `new` improves on `old`.

    Each draw resamples the accounts once and scores both rankings on that same sample. Luck in
    who was sampled then affects both alike, so the range is about the difference itself.
    """
    if new.keys() != old.keys():
        raise ValueError("Both rankings must score the same accounts")
    ids = list(new)
    is_mule = np.array([id in labels.mules for id in ids])
    not_scored = len(labels.mules) - int(is_mule.sum())

    rankings = []
    for scores in (new, old):
        values = np.array([scores[id] for id in ids])
        order = np.argsort(-values)
        rankings.append((order, _group_starts(values[order])))

    def gains(copies: np.ndarray, missed: int) -> tuple[float, float]:
        mule_copies = copies * is_mule
        all_mules = int(mule_copies.sum()) + missed
        results = []
        for order, starts in rankings:
            sizes = np.add.reduceat(copies[order], starts)
            mules = np.add.reduceat(mule_copies[order], starts)
            results.append((_precision(sizes, mules, top), _pr_auc(sizes, mules, all_mules)))
        (new_precision, new_pr_auc), (old_precision, old_pr_auc) = results
        return new_precision - old_precision, new_pr_auc - old_pr_auc

    precision, area = gains(np.ones(len(ids), dtype=int), not_scored)
    rng = np.random.default_rng(seed)
    drawn = [
        gains(rng.poisson(1, len(ids)), int(rng.poisson(1, not_scored).sum())) for _ in range(draws)
    ]
    return Gain(
        precision=precision,
        precision_range=_middle_95([p for p, _ in drawn]),
        pr_auc=area,
        pr_auc_range=_middle_95([a for _, a in drawn]),
    )


def print_report(name: str, window: Window, r: Report, seconds: float) -> None:
    """Print a report. `seconds` is how long it took to score every account."""
    chance = (r.mules - r.mules_not_scored) / r.accounts
    half = f"{r.alerts_for_half:,}" if r.alerts_for_half else "never"
    to_come = "-" if r.still_to_come is None else f"{r.still_to_come:.0%}"
    print(f"{name} on the {window.name} window")
    print(f"  accounts scored         {r.accounts:,}")
    print(f"  mules                   {r.mules} ({r.mules_not_scored} not scored)")
    print(f"  top-100 precision       {r.precision:.2%}  (95% range ", end="")
    print(f"{r.precision_range[0]:.2%} to {r.precision_range[1]:.2%}, random {chance:.2%})")
    print(f"  top-100 recall          {r.recall:.2%}")
    print(f"  PR-AUC                  {r.pr_auc:.5f}  (95% range ", end="")
    print(f"{r.pr_auc_range[0]:.5f} to {r.pr_auc_range[1]:.5f})")
    print(f"  alerts to catch half    {half}")
    print(f"  money still to come     {to_come}")
    print(f"  other laundering in top {r.other_laundering:.1f}")
    print(f"  time per account        {seconds / r.accounts * 1e6:.1f} microseconds")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a baseline.")
    parser.add_argument("baseline", choices=BASELINES)
    parser.add_argument("--window", choices=["train", "tune"], default="tune")
    parser.add_argument("--data", type=Path, default=Path("data/clean/transactions.parquet"))
    args = parser.parse_args()
    window = next(w for w in WINDOWS if w.name == args.window)

    with open_window(args.data, window) as con:
        accounts = {id for (id,) in con.execute("SELECT id FROM accounts").fetchall()}
        start = time.perf_counter()
        rows = BASELINES[args.baseline](con).fetchall()
        seconds = time.perf_counter() - start
    r = evaluate(check_scores(rows, accounts), load_labels(args.data, window))

    print_report(args.baseline, window, r, seconds)


if __name__ == "__main__":
    main()
