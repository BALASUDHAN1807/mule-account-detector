"""Give features what they may see, and keep the answers apart from them."""

from dataclasses import dataclass
from pathlib import Path

import duckdb

from mule_detector.mules import Window, days, laundering, scored_accounts, window_mules


@dataclass(frozen=True)
class Labels:
    """The answers for one window. Features must never use these."""

    # Every mule in the window, with or without a score. The value is the share of its laundered
    # money that is still to be sent after the "sees" days, so 1.0 means caught in time.
    mules: dict[str, float]
    # Accounts that touched laundering money by the end of the window but are not mules in it:
    # sources, end points and mules that already finished.
    other_laundering: frozenset[str]


def open_window(path: Path, window: Window) -> duckdb.DuckDBPyConnection:
    """Open a database holding only what a feature may use.

    - `seen`: the transactions in the days the model sees, without the laundering label
    - `accounts`: one row per account to score, in the column `id`
    """
    con = duckdb.connect()
    con.execute(f"""
        CREATE TABLE seen AS
        SELECT * EXCLUDE (is_laundering) FROM '{path}' WHERE {days(window.sees)}
    """)
    con.execute(f"CREATE TABLE accounts AS SELECT id FROM {scored_accounts(path, window)}")
    return con


def load_labels(path: Path, window: Window) -> Labels:
    """Read the answers for a window. Nothing after the window is used."""
    # Amounts in different currencies can't be added, so the share is worked out for each
    # currency and then averaged. Nearly all mules use only one.
    until_window_ends = days((1, window.predicts[1]))
    mules = duckdb.execute(f"""
        WITH sent AS (
            SELECT
                from_id AS id,
                payment_currency,
                coalesce(sum(amount_paid) FILTER ({days(window.predicts)}), 0)
                    / sum(amount_paid) AS still_to_come
            FROM {laundering(path)}
            WHERE {until_window_ends}
            GROUP BY ALL)
        SELECT id, avg(still_to_come)
        FROM {window_mules(path, window)} JOIN sent USING (id)
        WHERE received_first
        GROUP BY id
    """).fetchall()
    touched = duckdb.execute(f"""
        SELECT from_id FROM {laundering(path)} WHERE {until_window_ends}
        UNION
        SELECT to_id FROM {laundering(path)} WHERE {until_window_ends}
    """).fetchall()

    mules = dict(mules)
    return Labels(mules, frozenset(id for (id,) in touched if id not in mules))
