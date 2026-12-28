import datetime as dt

import duckdb
import pytest
from conftest import row

from mule_detector.clean import clean_transactions


def test_drops_rows_after_10_september_and_keeps_the_last_minute(write_csv, tmp_path):
    csv = write_csv(
        row("01 00:00", "010/A", "020/B"),
        row("10 23:59", "010/A", "020/B"),
        row("11 00:00", "010/A", "020/B", 1),
        row("18 09:00", "010/A", "020/B", 1),
    )
    out = tmp_path / "clean.parquet"

    report = clean_transactions(csv, out)

    kept = duckdb.execute(f"SELECT max(ts), count(*) FROM '{out}'").fetchone()
    assert kept == (dt.datetime(2022, 9, 10, 23, 59), 2)
    assert (report.rows_read, report.rows_kept) == (4, 2)
    assert (report.dropped_late, report.dropped_late_laundering) == (2, 2)


def test_keeps_sender_and_receiver_apart_and_bank_codes_as_text(write_csv, tmp_path):
    out = tmp_path / "clean.parquet"
    clean_transactions(write_csv(row("01 00:00", "010/A", "0020/B", 1)), out)

    got = duckdb.execute(
        f"SELECT from_id, to_id, amount_paid, payment_format, is_laundering FROM '{out}'"
    ).fetchone()

    assert got == ("010_A", "0020_B", 10.5, "Cheque", True)


def test_same_account_number_at_two_banks_is_two_accounts(write_csv, tmp_path):
    out = tmp_path / "clean.parquet"
    clean_transactions(write_csv(row("01 00:00", "010/A", "020/A")), out)

    assert duckdb.execute(f"SELECT from_id = to_id FROM '{out}'").fetchone() == (False,)


def test_counts_exact_duplicates_but_keeps_them(write_csv, tmp_path):
    same = row("01 00:00", "010/A", "020/B")
    report = clean_transactions(write_csv(same, same, same), tmp_path / "clean.parquet")

    assert (report.rows_kept, report.duplicate_rows) == (3, 2)


def test_stops_on_a_bad_value_instead_of_skipping_it(write_csv, tmp_path):
    csv = write_csv(row("01 00:00", "010/A", "020/B").replace("10.50", "lots"))

    with pytest.raises(duckdb.Error):
        clean_transactions(csv, tmp_path / "clean.parquet")


def test_stops_when_the_columns_are_not_the_expected_ones(tmp_path):
    csv = tmp_path / "wrong.csv"
    csv.write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="columns"):
        clean_transactions(csv, tmp_path / "clean.parquet")
