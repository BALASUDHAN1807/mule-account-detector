"""Test the API and dashboard on the sample results in the repo."""

import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from mule_detector import api, dashboard

app = api.create_app(api.SAMPLE_FILE)
client = TestClient(app)


def test_list_has_100_accounts_in_order():
    accounts = client.get("/accounts").json()

    assert [a["rank"] for a in accounts] == list(range(1, 101))
    assert accounts == sorted(accounts, key=lambda a: -a["score"])
    assert all(a["main_reason"] for a in accounts)


def test_an_account_has_reasons_and_flows():
    first = client.get("/accounts").json()[0]

    account = client.get(f"/accounts/{first['id']}").json()

    assert account["reasons"][0]["text"] == first["main_reason"]
    assert account["flows"]


def test_unknown_account_is_a_404():
    assert client.get("/accounts/nobody").status_code == 404


def test_sample_says_it_is_a_sample():
    assert client.get("/about").json()["sample"] is True


def test_a_file_in_the_wrong_format_is_refused(tmp_path):
    file = tmp_path / "bad.json"
    file.write_text('{"accounts": []}')

    with pytest.raises(ValidationError):
        api.load_results(file)


@pytest.fixture(scope="module")
def running_api():
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join()


def open_dashboard(monkeypatch, url: str) -> AppTest:
    monkeypatch.setenv("API_URL", url)
    return AppTest.from_file(dashboard.__file__, default_timeout=30).run()


def test_dashboard_opens_the_riskiest_account(monkeypatch, running_api):
    screen = open_dashboard(monkeypatch, running_api)
    first = client.get("/accounts").json()[0]

    assert not screen.exception
    assert screen.subheader[0].value == first["id"]
    assert "Sample data" in screen.warning[0].value
    assert any(first["main_reason"] in text.value for text in screen.markdown)


def test_dashboard_says_how_to_start_the_api(monkeypatch):
    screen = open_dashboard(monkeypatch, "http://127.0.0.1:1")

    assert "uvicorn mule_detector.api:app" in screen.error[0].value


def test_picture_has_one_box_for_each_partner():
    account = client.get("/accounts/" + client.get("/accounts").json()[0]["id"]).json()

    picture, _ = dashboard.draw_flows(account)

    assert all(flow["partner"] in picture for flow in account["flows"])
