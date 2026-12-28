"""Simple ways to rank accounts. A model is only useful if it beats these.

Each baseline takes the connection from `open_window` and returns a DuckDB relation with two
columns: the account id and its score. A higher score means more suspicious. Every row of
`accounts` needs exactly one score.
"""

import duckdb

from mule_detector.features import passed_on


def transaction_count(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Score each account by its number of payments, in and out, with other accounts."""
    return con.sql("""
        SELECT id, count(*) AS score
        FROM (
            SELECT from_id AS id FROM seen WHERE from_id <> to_id
            UNION ALL
            SELECT to_id AS id FROM seen WHERE from_id <> to_id
        )
        SEMI JOIN accounts USING (id)
        GROUP BY id
    """)


def fast_pass_through(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Score each account by the share of its incoming payments that it quickly passes on.

    A payment in is passed on if, within 6 hours, the account sends other accounts more than half
    of that amount in the same currency. The score runs from 0 (never) to 1 (always).
    """
    return con.sql(f"""
        SELECT id, avg(passed::INT) AS score
        FROM {passed_on(6)} SEMI JOIN accounts USING (id)
        GROUP BY id
    """)


BASELINES = {
    "transaction_count": transaction_count,
    "fast_pass_through": fast_pass_through,
}
