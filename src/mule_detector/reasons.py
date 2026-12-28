"""Explain a score in plain English.

SHAP splits a score into one push per feature: up (riskier) or down (safer). The features that
pushed it up most are turned into sentences with the templates below. LightGBM works out SHAP
values itself, so no extra library is needed.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from mule_detector.model import Table


@dataclass(frozen=True)
class Reason:
    feature: str
    text: str
    # The same number for the middle account, so an investigator can compare.
    typical: str
    # This feature's part of everything that pushed the score up, from 0 to 1.
    share: float


@dataclass(frozen=True)
class Template:
    text: str
    show: Callable[[float], str]
    # Used instead when the feature is empty, or is 0.
    if_empty: str = ""
    if_zero: str = ""

    def sentence(self, value: float) -> str:
        if math.isnan(value):
            return self.if_empty or self.text.format("an unknown amount")
        if value == 0 and self.if_zero:
            return self.if_zero
        return self.text.format(self.show(value))


def _count(one: str, many: str = "") -> Callable[[float], str]:
    return lambda value: f"{value:,.0f} {one if round(value) == 1 else many or one + 's'}"


def _share(value: float) -> str:
    return f"{value:.0%}"


def _times(value: float) -> str:
    return f"{value:,.1f} times"


def _wait(hours: float) -> str:
    if hours < 1:
        return _count("minute")(hours * 60)
    number = f"{hours:.1f}".removesuffix(".0")
    return f"{number} hour" if number == "1" else f"{number} hours"


NOTHING_SENT = "It sent no money in these days"
USUAL = "the usual size for that currency"

# One for each feature in features.py and graph.py
TEMPLATES = {
    "payments_in": Template("It received {}", _count("payment")),
    "payments_out": Template("It sent {}", _count("payment"), if_zero=NOTHING_SENT),
    "out_share": Template("{} of its payments were money going out", _share, if_zero=NOTHING_SENT),
    "passed_on_6h": Template("It passed on {} of its incoming payments within 6 hours", _share),
    "passed_on_24h": Template("It passed on {} of its incoming payments within 24 hours", _share),
    "hours_to_send": Template(
        "After money came in, it usually sent some out within {}",
        _wait,
        if_empty="It sent no money after receiving some",
    ),
    "middle_size_in": Template(f"Its typical payment in was {{}} {USUAL}", _times),
    "largest_size_in": Template(f"Its largest payment in was {{}} {USUAL}", _times),
    "middle_size_out": Template(f"Its typical payment out was {{}} {USUAL}", _times, NOTHING_SENT),
    "largest_size_out": Template(f"Its largest payment out was {{}} {USUAL}", _times, NOTHING_SENT),
    "money_out_to_in": Template(
        "It sent {} as much money as it received", _times, if_zero=NOTHING_SENT
    ),
    "currencies": Template("It used {}", _count("currency", "currencies")),
    "ach_share": Template("{} of its payments were bank transfers (ACH)", _share),
    "bitcoin_share": Template("{} of its payments were in Bitcoin", _share),
    "cash_share": Template("{} of its payments were in cash", _share),
    "cheque_share": Template("{} of its payments were by cheque", _share),
    "credit_card_share": Template("{} of its payments were by credit card", _share),
    "wire_share": Template("{} of its payments were by wire", _share),
    "payers": Template("It was paid by {}", _count("account")),
    "receivers": Template("It paid {}", _count("account"), if_zero=NOTHING_SENT),
    "largest_payer_share": Template("{} of its incoming payments came from one account", _share),
    "largest_receiver_share": Template(
        "{} of its outgoing payments went to one account", _share, NOTHING_SENT
    ),
    "cycle_length": Template(
        "Money that leaves it can come back in {}",
        _count("payment"),
        if_empty="No short loop brings its money back to it",
    ),
    "two_way_partners": Template(
        "It both paid and was paid by {}",
        _count("account"),
        if_zero="No account both paid it and was paid by it",
    ),
    "shared_source": Template(
        "One account paid {}",
        _count("of its payers", "of its payers"),
        if_zero="Its payers have no source of money in common",
    ),
    "pagerank": Template("The network sends it {} the average flow of money", _times),
    "core": Template("The accounts around it are linked at level {}", lambda v: f"{v:.0f}"),
    "receivers_two_steps": Template(
        "The accounts it paid went on to pay {}",
        _count("account"),
        if_zero="The money it sent did not move on to other accounts",
    ),
    "payer_fan_out": Template("One of its payers paid {}", _count("account")),
    "receiver_fan_in": Template(
        "One account it paid was paid by {}", _count("account"), if_zero=NOTHING_SENT
    ),
}


def explain(
    models: Sequence[lgb.Booster],
    trees: int,
    table: Table,
    ids: Sequence[str],
    top: int = 4,
) -> dict[str, list[Reason]]:
    """Give each account the features that raised its score most, strongest first."""
    row_of = {id: row for row, id in enumerate(table.ids)}
    x = table.x[[row_of[id] for id in ids]]
    # One row per account and one column per feature. The last column is the model's starting
    # point, which is the same for every account, so it is dropped.
    pushes = np.mean(
        [m.predict(x, num_iteration=trees, pred_contrib=True)[:, :-1] for m in models], axis=0
    )
    typical = [_middle(column) for column in table.x.T]

    reasons = {}
    for id, values, push in zip(ids, x, pushes, strict=True):
        total = push[push > 0].sum()
        found: dict[str, Reason] = {}
        for i in np.argsort(-push):
            if push[i] <= 0 or len(found) == top:
                break
            name = table.names[i]
            template = TEMPLATES[name]
            text = template.sentence(values[i])
            # Several features can say the same thing, such as "it sent no money".
            if text not in found:
                shown = "" if math.isnan(typical[i]) else template.show(typical[i])
                found[text] = Reason(name, text, shown, float(push[i] / total))
        reasons[id] = list(found.values())
    return reasons


def _middle(column: np.ndarray) -> float:
    known = column[~np.isnan(column)]
    return float(np.median(known)) if len(known) else math.nan
