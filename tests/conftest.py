from pathlib import Path

import pytest

from mule_detector.clean import clean_transactions

# The real file repeats the column name "Account", so the tests do too.
HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)


def row(
    when: str,
    sender: str,
    receiver: str,
    laundering: int = 0,
    amount: float = 10.5,
    currency: str = "US Dollar",
    to_currency: str | None = None,
    payment_format: str = "Cheque",
) -> str:
    """One CSV line. `when` is 'DD HH:MM' in September 2022; accounts are 'bank/account'."""
    from_bank, from_account = sender.split("/")
    to_bank, to_account = receiver.split("/")
    return (
        f"2022/09/{when},{from_bank},{from_account},{to_bank},{to_account},"
        f"{amount:.2f},{to_currency or currency},{amount:.2f},{currency},"
        f"{payment_format},{laundering}"
    )


@pytest.fixture
def write_csv(tmp_path: Path):
    def _write(*rows: str) -> Path:
        path = tmp_path / "trans.csv"
        path.write_text("\n".join([HEADER, *rows]) + "\n")
        return path

    return _write


@pytest.fixture
def cleaned(write_csv, tmp_path):
    """Write some rows, clean them and return the Parquet path."""

    def _clean(*rows: str) -> Path:
        out = tmp_path / "clean.parquet"
        clean_transactions(write_csv(*rows), out)
        return out

    return _clean
