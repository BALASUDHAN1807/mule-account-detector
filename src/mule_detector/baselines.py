"""Simple ways to rank accounts. A model is only useful if it beats these.

Each baseline takes the connection from `open_window` and returns a DuckDB relation with two
columns: the account id and its score. A higher score means more suspicious. Every row of
`accounts` needs exactly one score.
"""

import duckdb


def transaction_count(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Score each account by its number of payments, in and out, with other accounts."""
    raise NotImplementedError("transaction_count is not written yet")


BASELINES = {
    "transaction_count": transaction_count,
}
