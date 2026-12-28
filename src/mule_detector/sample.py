"""Make the sample results, so the dashboard runs without the real data or model.

    uv run python -m mule_detector.sample

Every account and payment is made up. They go through the same cleaning, features, model and
reasons code as the real data, but the scores say nothing about how good the real model is.
"""

import tempfile
from pathlib import Path

import numpy as np

from mule_detector.clean import RAW_HEADER, clean_transactions
from mule_detector.model import Settings, load_table, train
from mule_detector.mules import WINDOWS
from mule_detector.results import build_results, save_results

SAMPLE_FILE = Path("results/sample.json")
ACCOUNTS = 3000
RINGS = 60
FORMATS = ("ACH", "Cheque", "Credit Card", "Cash", "Wire")
DAY = 24 * 60


def make_payments(seed: int = 7) -> list[str]:
    """Make CSV lines for ordinary payments, plus rings that pass laundering money through mules."""
    rng = np.random.default_rng(seed)
    # Bank codes start with S, so a sample account can't be mistaken for a real one.
    names = [f"S{rng.integers(1, 21):02d},{100000 + i}" for i in range(ACCOUNTS)]
    lines = []

    def pay(minute: float, sender: int, receiver: int, amount: float, laundering: bool) -> None:
        day, rest = divmod(int(minute), DAY)
        if day >= 10:
            return
        money = f"{amount:.2f},US Dollar"
        when = f"2022/09/{day + 1:02d} {rest // 60:02d}:{rest % 60:02d}"
        lines.append(
            f"{when},{names[sender]},{names[receiver]},{money},{money},"
            f"{rng.choice(FORMATS)},{int(laundering)}"
        )

    # A few accounts, such as shops, are paid far more often than others.
    popular = rng.pareto(1.5, ACCOUNTS) + 0.2
    popular /= popular.sum()
    for _ in range(ACCOUNTS * 8):
        sender, receiver = rng.integers(ACCOUNTS), rng.choice(ACCOUNTS, p=popular)
        if sender != receiver:
            pay(rng.uniform(0, 10 * DAY), sender, receiver, rng.lognormal(6, 1), False)

    # In each ring, a source pays a few mules and each mule soon pays a collector.
    for _ in range(RINGS):
        source, collector, *mules = rng.choice(ACCOUNTS, 2 + rng.integers(2, 6), replace=False)
        start = rng.uniform(0, 5) * DAY
        for mule in mules:
            for _ in range(rng.integers(3, 7)):
                minute = start + rng.uniform(0, 5) * DAY
                amount = rng.lognormal(7, 0.6)
                pay(minute, source, mule, amount, True)
                wait = rng.exponential(5 * 60)
                pay(minute + wait, mule, collector, amount * rng.uniform(0.85, 0.98), True)
    return lines


def main() -> None:
    train_window, tune_window, _ = WINDOWS
    with tempfile.TemporaryDirectory() as folder:
        csv, path = Path(folder, "sample.csv"), Path(folder, "sample.parquet")
        csv.write_text("\n".join([RAW_HEADER, *make_payments()]) + "\n")
        clean_transactions(csv, path)
        settings = Settings(leaves=8, min_accounts=20, weighted=False, trees=60)
        models = train(load_table(path, train_window), settings)
        table = load_table(path, tune_window)
        results = build_results(
            "Sample model", models, settings.trees, table, path, tune_window, sample=True
        )
    save_results(results, SAMPLE_FILE)
    print(f"{SAMPLE_FILE}: {len(results.accounts)} of {results.accounts_scored:,} made-up accounts")


if __name__ == "__main__":
    main()
