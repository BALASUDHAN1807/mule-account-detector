"""The investigator's screen: ranked accounts on the left, one account's details on the right.

    uv run streamlit run src/mule_detector/dashboard.py

It gets everything from the API, which must be running.
"""

import os

import httpx
import streamlit as st
from pyvis.network import Network

API_URL = os.environ.get("API_URL", "http://localhost:8000")
# Fill and border colours for money coming in, money going out, and the account itself
MONEY_IN = {"background": "#e3effc", "border": "#257de0"}
MONEY_OUT = {"background": "#fdeadf", "border": "#f47230"}
CENTRE = {"background": "#16262c", "border": "#16262c"}
ROW_HEIGHT = 58


def get(path: str):
    response = httpx.get(f"{API_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def september(days: list[int]) -> str:
    return f"{days[0]}-{days[1]} September"


def plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def draw_flows(account: dict) -> tuple[str, int]:
    """Draw payers on the left, the account in the middle and receivers on the right.

    Returns the picture as HTML, and its height.
    """
    sides = {
        money_in: [f for f in account["flows"] if f["money_in"] == money_in]
        for money_in in (True, False)
    }
    height = max(200, ROW_HEIGHT * max(len(side) for side in sides.values()) + 40)
    # "in_line" puts the drawing library inside the page, so it also works offline.
    net = Network(height=f"{height}px", width="100%", directed=True, cdn_resources="in_line")
    net.toggle_physics(False)
    net.set_edge_smooth("cubicBezier")
    box = {"shape": "box", "physics": False, "margin": 8}
    net.add_node("account", account["id"], x=0, y=0, color=CENTRE, font={"color": "#ffffff"}, **box)
    for money_in, flows in sides.items():
        colour = MONEY_IN if money_in else MONEY_OUT
        for i, flow in enumerate(flows):
            node = f"{money_in}-{i}"
            label = (
                f"{flow['partner']}\n{flow['amount']:,.0f} {flow['currency']}"
                f" in {plural(flow['payments'], 'payment')}"
            )
            net.add_node(
                node,
                label,
                x=-330 if money_in else 330,
                y=(i - (len(flows) - 1) / 2) * ROW_HEIGHT,
                color=colour,
                font={"color": "#16262c"},
                title=f"First {flow['first']}, last {flow['last']}",
                **box,
            )
            ends = (node, "account") if money_in else ("account", node)
            net.add_edge(*ends, color=colour["border"], width=1.5)
    return net.generate_html(), height + 20


def show_list(accounts: list[dict]) -> str:
    """Show the ranked list, and return the id of the chosen account."""
    picked = st.dataframe(
        [
            {
                "Rank": a["rank"],
                "Account": a["id"],
                "Score": a["score"] * 100,
                "Main reason": a["main_reason"],
            }
            for a in accounts
        ],
        hide_index=True,
        height=720,
        on_select="rerun",
        selection_mode="single-cell",
        column_config={
            "Rank": st.column_config.NumberColumn(width=50),
            "Account": st.column_config.TextColumn(width=100),
            "Score": st.column_config.NumberColumn(format="%.1f", width=55),
        },
    )
    cells = picked.selection.cells
    return accounts[cells[0][0] if cells else 0]["id"]


def show_reasons(account: dict) -> None:
    st.markdown("#### Why it was flagged")
    for reason in account["reasons"]:
        text, effect = st.columns([3, 2], gap="medium")
        typical = f"  \n:gray[Typical account: {reason['typical']}]" if reason["typical"] else ""
        text.markdown(f"**{reason['text']}**{typical}")
        effect.progress(reason["share"], f"{reason['share']:.0%} of what raised the score")


def show_flows(account: dict) -> None:
    st.markdown("#### Money in and out")
    payers, receivers = (
        plural(account["payers"], "account"),
        plural(account["receivers"], "account"),
    )
    st.markdown(f":blue[**Left:**] {payers} paid it. :orange[**Right:**] it paid {receivers}.")
    shown = len({(f["partner"], f["money_in"]) for f in account["flows"]})
    if shown < account["payers"] + account["receivers"]:
        st.caption("Only the busiest accounts on each side are drawn.")
    picture, height = draw_flows(account)
    st.iframe(picture, height=height)
    with st.expander("See the same payments as a table"):
        st.dataframe(
            [
                {
                    "Direction": "Paid it" if f["money_in"] else "It paid",
                    "Account": f["partner"],
                    "Payments": f["payments"],
                    "Amount": f"{f['amount']:,.2f}",
                    "Currency": f["currency"],
                    "First": f["first"],
                    "Last": f["last"],
                }
                for f in account["flows"]
            ],
            hide_index=True,
        )


def main() -> None:
    st.set_page_config("Mule Account Detector", layout="wide")
    try:
        about, accounts = get("/about"), get("/accounts")
    except httpx.TransportError:
        st.error(
            f"The API is not running at {API_URL}. Start it with "
            "`uv run uvicorn mule_detector.api:app`, then reload this page."
        )
        st.stop()

    st.header("Accounts to check first")
    if about["sample"]:
        st.warning("Sample data. These accounts are made up, and the scores are not real results.")
    st.markdown(
        f"The {len(accounts)} riskiest of {about['accounts_scored']:,} accounts, using payments on "
        f"{september(about['sees'])}. A high score means the account may pass on laundering money "
        f"on {september(about['predicts'])}."
    )

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.caption("Click a row to open that account.")
        chosen = show_list(accounts)
    with right:
        account = get(f"/accounts/{chosen}")
        st.subheader(account["id"])
        st.markdown(f"Rank **{account['rank']}**, score **{account['score'] * 100:.1f}** of 100")
        show_reasons(account)
        show_flows(account)
        st.caption("A high score is a reason to look closer, not proof. A person decides.")


if __name__ == "__main__":
    main()
