"""Count the mules, for the whole period and for each prediction window.

    uv run python -m mule_detector.mules data/clean/transactions.parquet

A mule both receives and sends laundering money. Transfers to itself do not count.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb


@dataclass(frozen=True)
class Window:
    """Days in September 2022, both ends included."""

    name: str
    sees: tuple[int, int]
    predicts: tuple[int, int]


WINDOWS = (
    Window("train", sees=(1, 4), predicts=(5, 6)),
    Window("tune", sees=(3, 6), predicts=(7, 8)),
    Window("test", sees=(5, 8), predicts=(9, 10)),
)


@dataclass(frozen=True)
class RoleCounts:
    accounts: int
    mules: int
    send_only: int
    receive_only: int


@dataclass(frozen=True)
class WindowCounts:
    window: Window
    # Mules by the whole-period definition that send laundering money in the window.
    mules_agreed: int
    # The same, but the account must have received laundering money before it sends.
    # This uses nothing from after the window, so it is safe as a training label.
    mules: int
    # Those the model gives a score to: see `scored_accounts`.
    mules_scorable: int
    accounts_scorable: int


def days(span: tuple[int, int]) -> str:
    """SQL condition for a range of September days, both ends included."""
    return (
        f"ts >= make_timestamp(2022, 9, {span[0]}, 0, 0, 0) "
        f"AND ts < make_timestamp(2022, 9, {span[1] + 1}, 0, 0, 0)"
    )


def scored_accounts(path: Path, window: Window) -> str:
    """SQL for the accounts the model scores: they received money from someone else.

    A mule must receive money before it can pass it on. This also leaves out the 1 September
    "Reinvestment" transfers, which accounts made to themselves on no other day.
    """
    return (
        f"(SELECT DISTINCT to_id AS id FROM '{path}' "
        f"WHERE {days(window.sees)} AND from_id <> to_id)"
    )


def laundering(path: Path) -> str:
    """SQL for the laundering payments, without transfers from an account to itself."""
    return f"(SELECT * FROM '{path}' WHERE is_laundering AND from_id <> to_id)"


def window_mules(path: Path, window: Window) -> str:
    """SQL for the accounts that act as mules in a window.

    `received_first` is false when an account is only known to be a mule because of money it
    received later. Such an account must not be used as a label.
    """
    return f"""(
        SELECT id, first_in.ts <= last_out.ts AS received_first
        FROM (SELECT from_id AS id, max(ts) AS ts FROM {laundering(path)}
              WHERE {days(window.predicts)} GROUP BY from_id) last_out
        JOIN (SELECT to_id AS id, min(ts) AS ts FROM {laundering(path)}
              GROUP BY to_id) first_in USING (id))"""


def count_roles(path: Path) -> RoleCounts:
    """Split accounts by the part they play in laundering over the whole period."""
    row = duckdb.execute(f"""
        WITH senders AS (SELECT DISTINCT from_id AS id FROM {laundering(path)}),
             receivers AS (SELECT DISTINCT to_id AS id FROM {laundering(path)})
        SELECT
            (SELECT count(*) FROM (
                SELECT from_id FROM '{path}' UNION SELECT to_id FROM '{path}')),
            (SELECT count(*) FROM senders SEMI JOIN receivers USING (id)),
            (SELECT count(*) FROM senders ANTI JOIN receivers USING (id)),
            (SELECT count(*) FROM receivers ANTI JOIN senders USING (id))
    """).fetchone()
    return RoleCounts(*row)


def count_windows(path: Path) -> list[WindowCounts]:
    """Count the mules that each window asks the model to find."""
    return [WindowCounts(w, *_count_window(path, w)) for w in WINDOWS]


def _count_window(path: Path, window: Window) -> tuple[int, int, int, int]:
    return duckdb.execute(f"""
        WITH agreed AS {window_mules(path, window)},
             scored AS {scored_accounts(path, window)}
        SELECT
            (SELECT count(*) FROM agreed),
            (SELECT count(*) FROM agreed WHERE received_first),
            (SELECT count(*) FROM agreed SEMI JOIN scored USING (id) WHERE received_first),
            (SELECT count(*) FROM scored)
    """).fetchone()


def main() -> None:
    parser = argparse.ArgumentParser(description="Count mule accounts.")
    parser.add_argument("parquet", type=Path)
    path = parser.parse_args().parquet

    for name, value in vars(count_roles(path)).items():
        print(f"{name:<14}{value:>10,}")

    print(f"\n{'window':<8}{'sees':<7}{'predicts':<10}", end="")
    print(f"{'agreed':>8}{'mules':>8}{'scorable':>10}{'accounts':>10}{'rate':>8}")
    for c in count_windows(path):
        w = c.window
        rate = c.mules_scorable / c.accounts_scorable if c.accounts_scorable else 0
        sees, predicts = (f"{a}-{b}" for a, b in (w.sees, w.predicts))
        print(f"{w.name:<8}{sees:<7}{predicts:<10}{c.mules_agreed:>8,}{c.mules:>8,}", end="")
        print(f"{c.mules_scorable:>10,}{c.accounts_scorable:>10,}{rate:>8.3%}")


if __name__ == "__main__":
    main()
