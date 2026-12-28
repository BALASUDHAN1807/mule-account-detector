from pathlib import Path

import pytest

# The real file repeats the column name "Account", so the tests do too.
HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)


def row(when: str, sender: str, receiver: str, laundering: int = 0) -> str:
    """One CSV line. `when` is 'DD HH:MM' in September 2022; accounts are 'bank/account'."""
    from_bank, from_account = sender.split("/")
    to_bank, to_account = receiver.split("/")
    return (
        f"2022/09/{when},{from_bank},{from_account},{to_bank},{to_account},"
        f"10.50,US Dollar,10.50,US Dollar,Cheque,{laundering}"
    )


@pytest.fixture
def write_csv(tmp_path: Path):
    def _write(*rows: str) -> Path:
        path = tmp_path / "trans.csv"
        path.write_text("\n".join([HEADER, *rows]) + "\n")
        return path

    return _write
