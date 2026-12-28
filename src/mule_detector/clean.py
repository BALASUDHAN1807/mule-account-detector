"""Turn the raw Kaggle CSV into a clean Parquet file.

    uv run python -m mule_detector.clean data/raw/HI-Small_Trans.csv data/clean/transactions.parquet

Rows after 10 September 2022 are dropped. There are about a thousand of them and most are
laundering, so a model could cheat by learning "late date means laundering" (arXiv 2605.18913).
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb

FIRST_DROPPED_DAY = "2022-09-11"

# The raw file has two columns called "Account", so columns are named here by position.
RAW_COLUMNS = {
    "ts": "TIMESTAMP",
    "from_bank": "VARCHAR",
    "from_account": "VARCHAR",
    "to_bank": "VARCHAR",
    "to_account": "VARCHAR",
    "amount_received": "DOUBLE",
    "receiving_currency": "VARCHAR",
    "amount_paid": "DOUBLE",
    "payment_currency": "VARCHAR",
    "payment_format": "VARCHAR",
    "is_laundering": "BOOLEAN",
}
RAW_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)


@dataclass(frozen=True)
class CleanReport:
    rows_read: int
    rows_kept: int
    dropped_late: int
    dropped_late_laundering: int
    duplicate_rows: int


def clean_transactions(csv_path: Path, parquet_path: Path) -> CleanReport:
    """Write the cleaned transactions to `parquet_path` and report what was dropped."""
    with open(csv_path, encoding="utf-8-sig") as f:
        header = f.readline().strip()
    if header != RAW_HEADER:
        raise ValueError(f"Unexpected columns in {csv_path}: {header!r}")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.read_csv(
            str(csv_path),
            header=True,
            columns=RAW_COLUMNS,
            timestamp_format="%Y/%m/%d %H:%M",
        ).create_view("raw")

        # An account number is only unique inside its bank, so an account id needs both.
        con.execute(f"""
            COPY (
                SELECT
                    ts,
                    from_bank || '_' || from_account AS from_id,
                    to_bank || '_' || to_account AS to_id,
                    * EXCLUDE (ts)
                FROM raw
                WHERE ts < TIMESTAMP '{FIRST_DROPPED_DAY}'
                ORDER BY ts, from_id, to_id
            ) TO '{parquet_path}' (FORMAT parquet, COMPRESSION zstd)
        """)

        read, late, late_laundering = con.execute(f"""
            SELECT
                count(*),
                count(*) FILTER (ts >= TIMESTAMP '{FIRST_DROPPED_DAY}'),
                count(*) FILTER (ts >= TIMESTAMP '{FIRST_DROPPED_DAY}' AND is_laundering)
            FROM raw
        """).fetchone()
        kept, distinct = con.execute(f"""
            SELECT (SELECT count(*) FROM '{parquet_path}'),
                   (SELECT count(*) FROM (SELECT DISTINCT * FROM '{parquet_path}'))
        """).fetchone()

    if kept + late != read:
        raise RuntimeError(f"Row counts do not add up: {read} read, {kept} kept, {late} late")
    return CleanReport(read, kept, late, late_laundering, kept - distinct)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the raw transactions CSV.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    report = clean_transactions(args.csv, args.parquet)
    for name, value in vars(report).items():
        print(f"{name:<26}{value:>12,}")


if __name__ == "__main__":
    main()
