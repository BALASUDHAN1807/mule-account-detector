"""Serve the saved scores and reasons.

    uv run uvicorn mule_detector.api:app

Nothing is calculated here. The scores were worked out earlier and saved, so an answer is quick.
Open http://localhost:8000/docs to try it.
"""

from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import TypeAdapter

from mule_detector.results import Account, Results

REAL_FILE = Path("results/results.json")
SAMPLE_FILE = Path("results/sample.json")


@dataclass(frozen=True)
class About:
    sample: bool
    model: str
    sees: tuple[int, int]
    predicts: tuple[int, int]
    accounts_scored: int


@dataclass(frozen=True)
class ListedAccount:
    rank: int
    id: str
    score: float
    main_reason: str


def load_results(file: Path) -> Results:
    """Read a results file, and stop with a clear error if its format is wrong."""
    return TypeAdapter(Results).validate_json(file.read_text())


def create_app(file: Path) -> FastAPI:
    results = load_results(file)
    by_id = {account.id: account for account in results.accounts}
    app = FastAPI(title="Mule Account Detector")

    @app.get("/about")
    def about() -> About:
        """Which model made the scores, and for which days."""
        return About(
            results.sample,
            results.model,
            results.sees,
            results.predicts,
            results.accounts_scored,
        )

    @app.get("/accounts")
    def accounts() -> list[ListedAccount]:
        """The riskiest accounts, highest score first."""
        return [
            ListedAccount(a.rank, a.id, a.score, a.reasons[0].text if a.reasons else "")
            for a in sorted(results.accounts, key=lambda a: a.rank)
        ]

    @app.get("/accounts/{id}")
    def account(id: str) -> Account:
        """One account's score, reasons and money flow."""
        if id not in by_id:
            raise HTTPException(404, f"Account {id} is not in the ranked list")
        return by_id[id]

    return app


# Real results are used as soon as they exist. Until then, the made-up sample is.
app = create_app(REAL_FILE if REAL_FILE.exists() else SAMPLE_FILE)
