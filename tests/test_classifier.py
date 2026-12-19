"""Tests for classifier.py.

They use a fake Claude client, so they need no API key and make no network calls.
"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import classifier


class FakeMessages:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=self.text)])


class FakeClient:
    def __init__(self, text):
        self.messages = FakeMessages(text)


def test_prompt_includes_examples_and_ticket():
    prompt = classifier.build_few_shot_prompt("Printer is jammed")
    assert prompt.endswith('Ticket: "Printer is jammed"\nResponse:')
    assert prompt.count("Response:") == len(classifier.FEW_SHOT_EXAMPLES) + 1


@pytest.mark.parametrize(
    "raw",
    [
        '{"category": "network"}',
        '```json\n{"category": "network"}\n```',
        'Here you go: {"category": "network"} Thanks!',
    ],
)
def test_parse_model_json_handles_common_reply_formats(raw):
    assert classifier.parse_model_json(raw) == {"category": "network"}


def test_parse_model_json_rejects_reply_without_json():
    with pytest.raises(ValueError):
        classifier.parse_model_json("Sorry, I can't help with that.")


def test_classify_ticket_uses_the_model_answer():
    answer = {
        "category": "cloud",
        "severity": "critical",
        "routing": "cloud_team",
        "reason": "Production outage",
    }
    client = FakeClient(json.dumps(answer))

    result = classifier.classify_ticket("Prod VM is down", client=client)

    assert (result.category, result.severity, result.routing) == ("cloud", "critical", "cloud_team")
    assert result.reason == "Production outage"
    call = client.messages.calls[0]
    assert call["model"] == classifier.MODEL
    assert call["system"] == classifier.SYSTEM_PROMPT
    assert "Prod VM is down" in call["messages"][0]["content"]


def test_unexpected_labels_fall_back_to_safe_defaults():
    answer = {"category": "printer", "severity": "urgent", "routing": "facilities", "reason": "?"}

    result = classifier.classify_ticket("Paper jam", client=FakeClient(json.dumps(answer)))

    assert (result.category, result.severity, result.routing) == ("unknown", "medium", "help_desk")


def test_missing_api_key_raises_a_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        classifier.classify_ticket("Anything")


def test_batch_classify_writes_results_and_errors(tmp_path, monkeypatch):
    answer = json.dumps(
        {"category": "network", "severity": "medium", "routing": "network_team", "reason": "VPN"}
    )

    real_classify = classifier.classify_ticket

    def fake_classify(ticket, client=None):
        if ticket == "bad":
            raise ValueError("model error")
        return real_classify(ticket, client=FakeClient(answer))

    monkeypatch.setattr(classifier, "classify_ticket", fake_classify)
    source = tmp_path / "tickets.csv"
    source.write_text("ticket\nVPN is down\nbad\n", encoding="utf-8")
    output = tmp_path / "results.csv"

    classifier.batch_classify(str(source), str(output))

    rows = output.read_text(encoding="utf-8").splitlines()
    assert rows[0] == ",".join(classifier.RESULT_FIELDS)
    assert rows[1].startswith("VPN is down,network,medium,network_team")
    assert rows[2].startswith("bad,") and rows[2].endswith("model error")


def test_health_and_categories_endpoints():
    client = TestClient(classifier.create_app())

    assert client.get("/health").json() == {"status": "healthy", "model": classifier.MODEL}
    body = client.get("/categories").json()
    assert body["categories"] == list(classifier.CATEGORIES)
    assert body["routing"] == list(classifier.ROUTES)


def test_classify_endpoint_rejects_an_empty_ticket():
    client = TestClient(classifier.create_app())

    response = client.post("/classify", json={"ticket": "   "})

    assert response.status_code == 400
