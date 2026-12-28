"""Save the riskiest accounts to one JSON file, which is all the API and dashboard read.

The dataclasses below are the file format. Any model can fill it, so the dashboard does not change
when the model does.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb

from mule_detector.dataset import open_window
from mule_detector.model import Table, predict
from mule_detector.mules import Window
from mule_detector.reasons import Reason, explain

# Partners shown on each side of the money-flow picture
PARTNERS = 8


@dataclass(frozen=True)
class Flow:
    """All payments between the account and one partner, in one currency."""

    partner: str
    money_in: bool
    payments: int
    amount: float
    currency: str
    first: str
    last: str


@dataclass(frozen=True)
class Account:
    id: str
    rank: int
    score: float
    reasons: list[Reason]
    # Every account that paid it or was paid by it. `flows` holds only the busiest ones.
    payers: int
    receivers: int
    flows: list[Flow]


@dataclass(frozen=True)
class Results:
    # True for made-up accounts, so the dashboard can say so.
    sample: bool
    model: str
    # September days, both ends included
    sees: tuple[int, int]
    predicts: tuple[int, int]
    accounts_scored: int
    accounts: list[Account]


def find_flows(path: Path, window: Window, ids: Sequence[str]) -> dict[str, dict]:
    """Find who paid each account and whom it paid, in the days the model sees."""
    found = {id: {"payers": 0, "receivers": 0, "flows": []} for id in ids}
    with open_window(path, window) as con:
        con.execute("CREATE TABLE wanted (id VARCHAR)")
        con.executemany("INSERT INTO wanted VALUES (?)", [[id] for id in ids])
        rows = con.execute("""
            WITH moves AS (
                SELECT to_id AS id, from_id AS partner, true AS money_in,
                    amount_received AS amount, receiving_currency AS currency, ts
                FROM seen WHERE from_id <> to_id
                UNION ALL
                SELECT from_id, to_id, false, amount_paid, payment_currency, ts
                FROM seen WHERE from_id <> to_id),
            flows AS (
                SELECT id, partner, money_in, currency, count(*) AS payments,
                    sum(amount) AS amount, min(ts) AS first, max(ts) AS last
                FROM moves SEMI JOIN wanted USING (id)
                GROUP BY ALL),
            busiest AS (
                SELECT id, money_in, partner, count(*) OVER (PARTITION BY id, money_in) AS partners,
                    row_number() OVER (
                        PARTITION BY id, money_in ORDER BY sum(payments) DESC, partner) AS place
                FROM flows GROUP BY id, money_in, partner)
            SELECT id, money_in, partners, place, partner, payments, amount, currency,
                strftime(first, '%Y-%m-%d %H:%M'), strftime(last, '%Y-%m-%d %H:%M')
            FROM flows JOIN busiest USING (id, money_in, partner)
            ORDER BY id, money_in DESC, place, currency
        """).fetchall()
    for id, money_in, partners, place, partner, payments, amount, currency, first, last in rows:
        found[id]["payers" if money_in else "receivers"] = partners
        if place <= PARTNERS:
            found[id]["flows"].append(
                Flow(partner, money_in, payments, round(amount, 2), currency, first, last)
            )
    return found


def build_results(
    name: str,
    models: Sequence[lgb.Booster],
    trees: int,
    table: Table,
    path: Path,
    window: Window,
    top: int = 100,
    sample: bool = False,
) -> Results:
    """Rank the accounts in `table`, and explain the riskiest ones.

    `table` must hold the features the models were trained on, for this same window.
    """
    scores = predict(list(models), table, trees)
    ids = sorted(scores, key=lambda id: (-scores[id], id))[:top]
    reasons = explain(models, trees, table, ids)
    flows = find_flows(path, window, ids)
    accounts = [
        Account(id=id, rank=rank, score=scores[id], reasons=reasons[id], **flows[id])
        for rank, id in enumerate(ids, start=1)
    ]
    return Results(sample, name, window.sees, window.predicts, len(scores), accounts)


def save_results(results: Results, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(asdict(results), indent=1) + "\n")
