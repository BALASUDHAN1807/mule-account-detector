"""Describe how each account behaves, using only what the model may see.

    uv run python -m mule_detector.features

This writes one Parquet file each for the train and tune windows, without any labels. The test
window is left out, because the final test is run only once.
"""

import argparse
from pathlib import Path

import duckdb

from mule_detector.dataset import open_window
from mule_detector.mules import WINDOWS

FEATURES = {
    # How busy the account is
    "payments_in": "Payments received",
    "payments_out": "Payments sent",
    "out_share": "Share of its payments that were sent",
    # How fast money moves through it
    "passed_on_6h": "Share of payments in that were passed on within 6 hours",
    "passed_on_24h": "Share of payments in that were passed on within 24 hours",
    "hours_to_send": "Middle wait from a payment in to the next payment out",
    # How much money moves. 1 is the usual payment in that currency.
    "middle_size_in": "Middle size of a payment in",
    "largest_size_in": "Largest payment in",
    "middle_size_out": "Middle size of a payment out",
    "largest_size_out": "Largest payment out",
    "money_out_to_in": "Money sent divided by money received",
    # What kind of payments it uses
    "currencies": "Number of currencies it used",
    "ach_share": "Share of payments by ACH (bank transfer)",
    "bitcoin_share": "Share of payments by Bitcoin",
    "cash_share": "Share of payments by cash",
    "cheque_share": "Share of payments by cheque",
    "credit_card_share": "Share of payments by credit card",
    "wire_share": "Share of payments by wire",
}


def passed_on(hours: int) -> str:
    """SQL with one row per payment in: the account, and whether it quickly passed the money on.

    It did if, within the time limit, it sent other accounts more than half of that amount in the
    same currency.
    """
    return f"""(
        SELECT i.to_id AS id, coalesce(sum(o.amount_paid), 0) > i.amount_received / 2 AS passed
        FROM (SELECT rowid AS payment, * FROM seen WHERE from_id <> to_id) i
        LEFT JOIN (SELECT * FROM seen WHERE from_id <> to_id) o
            ON o.from_id = i.to_id
            AND o.payment_currency = i.receiving_currency
            AND o.ts BETWEEN i.ts AND i.ts + INTERVAL {hours} HOUR
        GROUP BY i.payment, i.to_id, i.amount_received)"""


def behaviour_features(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Return one row per account to score: its id, then the columns in FEATURES.

    A feature is empty (NULL) when it has no meaning, such as the size of payments out for an
    account that sent nothing.
    """
    return con.sql(f"""
        -- Each payment appears twice: once for its sender and once for its receiver.
        WITH moves AS (
            SELECT from_id AS id, false AS is_in, ts, amount_paid AS amount,
                payment_currency AS currency, payment_format AS format
            FROM seen WHERE from_id <> to_id
            UNION ALL
            SELECT to_id, true, ts, amount_received, receiving_currency, payment_format
            FROM seen WHERE from_id <> to_id),
        -- The data has no exchange rates, so amounts are compared with the usual payment in
        -- their own currency.
        usual AS (SELECT currency, median(amount) AS amount FROM moves GROUP BY currency),
        sized AS (
            SELECT moves.*, moves.amount / usual.amount AS size
            FROM moves JOIN usual USING (currency) SEMI JOIN accounts USING (id)),
        totals AS (
            SELECT
                id,
                count(*) FILTER (is_in) AS payments_in,
                count(*) FILTER (NOT is_in) AS payments_out,
                avg((NOT is_in)::INT) AS out_share,
                median(size) FILTER (is_in) AS middle_size_in,
                max(size) FILTER (is_in) AS largest_size_in,
                median(size) FILTER (NOT is_in) AS middle_size_out,
                max(size) FILTER (NOT is_in) AS largest_size_out,
                coalesce(sum(size) FILTER (NOT is_in), 0) / sum(size) FILTER (is_in)
                    AS money_out_to_in,
                count(DISTINCT currency) AS currencies,
                avg((format = 'ACH')::INT) AS ach_share,
                avg((format = 'Bitcoin')::INT) AS bitcoin_share,
                avg((format = 'Cash')::INT) AS cash_share,
                avg((format = 'Cheque')::INT) AS cheque_share,
                avg((format = 'Credit Card')::INT) AS credit_card_share,
                avg((format = 'Wire')::INT) AS wire_share
            FROM sized GROUP BY id),
        -- ASOF finds the first payment out at or after each payment in.
        waits AS (
            SELECT i.id, median(date_diff('minute', i.ts, o.ts)) / 60 AS hours_to_send
            FROM (SELECT id, ts FROM sized WHERE is_in) i
            ASOF JOIN (SELECT id, ts FROM sized WHERE NOT is_in) o
                ON i.id = o.id AND i.ts <= o.ts
            GROUP BY i.id),
        fast AS (SELECT id, avg(passed::INT) AS passed_on_6h FROM {passed_on(6)} GROUP BY id),
        day AS (SELECT id, avg(passed::INT) AS passed_on_24h FROM {passed_on(24)} GROUP BY id)
        SELECT id, {", ".join(FEATURES)}
        FROM accounts
        JOIN totals USING (id)
        JOIN fast USING (id)
        JOIN day USING (id)
        LEFT JOIN waits USING (id)
    """)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the behaviour features.")
    parser.add_argument("--data", type=Path, default=Path("data/clean/transactions.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/features"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        if window.name == "test":
            continue
        path = args.out / f"{window.name}.parquet"
        with open_window(args.data, window) as con:
            behaviour_features(con).write_parquet(str(path))
        rows = duckdb.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0]
        print(f"{path}: {rows:,} accounts, {len(FEATURES)} features")


if __name__ == "__main__":
    main()
