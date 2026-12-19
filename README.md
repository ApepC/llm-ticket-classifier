# LLM IT Support Ticket Classifier

[![CI](https://github.com/ApepC/llm-ticket-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/ApepC/llm-ticket-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-Haiku-D97757)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)

Sorts IT support tickets by **category**, **severity** and **team** using few-shot prompting
with the Anthropic Claude API. It runs from the command line, on a CSV of tickets, or as a
small REST API.

A portfolio project by [ApepC](https://github.com/ApepC).

---

## Classification labels

| Field | Values |
|---|---|
| **Category** | `hardware` · `software` · `network` · `identity` · `cloud` |
| **Severity** | `low` · `medium` · `high` · `critical` |
| **Routing** | `help_desk` · `network_team` · `cloud_team` · `security_team` |

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/ApepC/llm-ticket-classifier.git
cd llm-ticket-classifier

# 2. Install
pip install -r requirements.txt

# 3. Configure: put your Anthropic API key in .env
cp .env.example .env

# 4. Classify a single ticket
python src/classifier.py classify \
  --ticket "Azure production database is down, website is showing 500 errors"

# 5. Classify a CSV of tickets
python src/classifier.py batch \
  --input data/sample_tickets.csv \
  --output results.csv

# 6. Measure accuracy against labeled tickets
python src/classifier.py evaluate \
  --input data/labeled_tickets.csv

# 7. Start the REST API on http://127.0.0.1:8000 (add --host 0.0.0.0 to expose it)
python src/classifier.py serve
```

---

## What a result looks like

This example is illustrative; the model's wording varies from run to run.

```text
$ python src/classifier.py classify \
    --ticket "Azure production VM is down — website offline"

Classification Result
  Category: cloud
  Severity: critical
  Routing:  cloud_team
  Reason:   Production outage requires immediate cloud team response
```

---

## API

```bash
python src/classifier.py serve --port 8000

curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"ticket": "I cannot log in — account says locked"}'
```

The response has this shape:

```json
{
  "ticket": "I cannot log in — account says locked",
  "category": "identity",
  "severity": "high",
  "routing": "security_team",
  "reason": "Account lockout may indicate a security incident",
  "model": "claude-haiku-5-5"
}
```

Other endpoints: `GET /health` and `GET /categories`. Interactive docs are at `/docs`.

---

## How it works

- **Few-shot prompting:** eight labeled example tickets in the prompt show the model the
  labels and the reply format to use.
- **System prompt:** defines the allowed labels and when to use each severity.
- **Checked JSON replies:** the reply is parsed as JSON even if the model wraps it in a code
  fence. Any label outside the allowed lists falls back to a safe default (`unknown`,
  `medium`, `help_desk`).
- **Explanations:** each result includes a one-sentence reason.
- **Evaluation:** `evaluate` reports category and severity accuracy against
  `data/labeled_tickets.csv`.
- **Batch mode:** classifies a CSV of tickets and records an error for any ticket that fails,
  instead of stopping.

---

## Tests

CI runs a lint check and unit tests on every push. The tests use a fake Claude client, so they
need no API key and make no network calls.

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Project structure

```
llm-ticket-classifier/
├── src/
│   └── classifier.py          # classify, batch, evaluate, serve
├── tests/
│   └── test_classifier.py     # unit tests with a fake Claude client
├── data/
│   ├── sample_tickets.csv     # sample tickets for batch mode
│   └── labeled_tickets.csv    # labeled tickets for evaluation
├── .github/workflows/
│   └── ci.yml                 # lint + tests
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .env.example
└── LICENSE
```

---

## License

[MIT](LICENSE)
