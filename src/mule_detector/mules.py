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
    # Those with any transaction in the "sees" days. Only these can be given a score.
    mules_scorable: int
    accounts_scorable: int


def _laundering(path: Path) -> str:
    return f"(SELECT * FROM '{path}' WHERE is_laundering AND from_id <> to_id)"


def count_roles(path: Path) -> RoleCounts:
    """Split accounts by the part they play in laundering over the whole period."""
    row = duckdb.execute(f"""
        WITH senders AS (SELECT DISTINCT from_id AS id FROM {_laundering(path)}),
             receivers AS (SELECT DISTINCT to_id AS id FROM {_laundering(path)})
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
    def days(span: tuple[int, int]) -> str:
        return (
            f"ts >= make_timestamp(2022, 9, {span[0]}, 0, 0, 0) "
            f"AND ts < make_timestamp(2022, 9, {span[1] + 1}, 0, 0, 0)"
        )

    return duckdb.execute(f"""
        WITH laundering AS {_laundering(path)},
             first_in AS (SELECT to_id AS id, min(ts) AS ts FROM laundering GROUP BY to_id),
             last_out AS (
                 SELECT from_id AS id, max(ts) AS ts FROM laundering
                 WHERE {days(window.predicts)} GROUP BY from_id),
             agreed AS (
                 SELECT id, first_in.ts <= last_out.ts AS received_first
                 FROM last_out JOIN first_in USING (id)),
             active AS (
                 SELECT from_id AS id FROM '{path}' WHERE {days(window.sees)}
                 UNION
                 SELECT to_id FROM '{path}' WHERE {days(window.sees)})
        SELECT
            (SELECT count(*) FROM agreed),
            (SELECT count(*) FROM agreed WHERE received_first),
            (SELECT count(*) FROM agreed SEMI JOIN active USING (id) WHERE received_first),
            (SELECT count(*) FROM active)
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
