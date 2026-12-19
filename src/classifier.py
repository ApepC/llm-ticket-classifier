"""
classifier.py — LLM-powered IT support ticket classifier
========================================================
Author: ApepC (github.com/ApepC)

Classifies IT support tickets by category, severity and routing
destination using few-shot prompting with the Anthropic Claude API.

Categories: hardware, software, network, identity, cloud
Severity:   low, medium, high, critical
Routing:    help_desk, cloud_team, network_team, security_team

Usage:
    python classifier.py classify --ticket "My laptop won't turn on"
    python classifier.py batch    --input tickets.csv --output results.csv
    python classifier.py evaluate --input labeled.csv
    python classifier.py serve    --port 8000
"""

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import asdict, dataclass

try:
    import anthropic
    import uvicorn
    from dotenv import load_dotenv
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    from rich import box
    from rich.console import Console
    from rich.table import Table
except ImportError as e:
    print(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")
    sys.exit(1)

load_dotenv()  # reads ANTHROPIC_API_KEY from a .env file, if there is one
console = Console()

MODEL = "claude-haiku-5-5"  # fast and inexpensive for classification
MAX_TOKENS = 256

CATEGORIES = ("hardware", "software", "network", "identity", "cloud")
SEVERITIES = ("low", "medium", "high", "critical")
ROUTES = ("help_desk", "network_team", "cloud_team", "security_team")

# ── Few-shot examples ────────────────────────────────────────
FEW_SHOT_EXAMPLES = [
    {
        "ticket": "My laptop screen is cracked and won't display anything",
        "result": {
            "category": "hardware",
            "severity": "high",
            "routing": "help_desk",
            "reason": "Physical hardware damage requiring in-person repair",
        },
    },
    {
        "ticket": "Outlook keeps crashing when I open attachments",
        "result": {
            "category": "software",
            "severity": "medium",
            "routing": "help_desk",
            "reason": "Application crash likely fixable via update or reinstall",
        },
    },
    {
        "ticket": "I cannot connect to the VPN from home",
        "result": {
            "category": "network",
            "severity": "medium",
            "routing": "network_team",
            "reason": "VPN connectivity requires network team investigation",
        },
    },
    {
        "ticket": "My account is locked and I cannot log into any company systems",
        "result": {
            "category": "identity",
            "severity": "high",
            "routing": "security_team",
            "reason": "Account lockout may indicate security incident",
        },
    },
    {
        "ticket": "Azure VM in production is down — website is offline",
        "result": {
            "category": "cloud",
            "severity": "critical",
            "routing": "cloud_team",
            "reason": "Production outage requires immediate cloud team response",
        },
    },
    {
        "ticket": "Keyboard is making a clicking sound but works fine",
        "result": {
            "category": "hardware",
            "severity": "low",
            "routing": "help_desk",
            "reason": "Non-critical hardware cosmetic issue",
        },
    },
    {
        "ticket": "Suspicious email asking for my password — I didn't click anything",
        "result": {
            "category": "identity",
            "severity": "high",
            "routing": "security_team",
            "reason": "Phishing attempt requires security team review",
        },
    },
    {
        "ticket": "Need Microsoft Word installed on my new laptop",
        "result": {
            "category": "software",
            "severity": "low",
            "routing": "help_desk",
            "reason": "Standard software installation request",
        },
    },
]

SYSTEM_PROMPT = """You are an expert IT support ticket classifier with 10+ years of experience
triaging enterprise help desk tickets. Your job is to classify incoming tickets accurately
so they reach the right team quickly.

You must respond ONLY with a valid JSON object — no preamble, no explanation, no markdown.

Classification rules:
- category: "hardware" | "software" | "network" | "identity" | "cloud"
- severity:  "low" | "medium" | "high" | "critical"
- routing:   "help_desk" | "network_team" | "cloud_team" | "security_team"
- reason:    one sentence explaining the classification

Severity guidelines:
- critical: production down, active security breach, total work stoppage
- high:     significant business impact, account lockout, data loss risk
- medium:   work degraded but possible workaround exists
- low:      minor inconvenience, cosmetic issue, non-urgent request"""


def build_few_shot_prompt(ticket: str) -> str:
    examples = "\n".join(
        f'Ticket: "{ex["ticket"]}"\nResponse: {json.dumps(ex["result"])}'
        for ex in FEW_SHOT_EXAMPLES
    )
    return f'{examples}\n\nTicket: "{ticket}"\nResponse:'


@dataclass
class ClassificationResult:
    ticket: str
    category: str
    severity: str
    routing: str
    reason: str
    model: str


def parse_model_json(raw: str) -> dict:
    """Pull the JSON object out of the model's reply, even if it is wrapped in a code fence."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"Model reply did not contain a JSON object: {raw[:80]!r}")
    return json.loads(match.group(0))


def _pick(value, allowed: tuple, default: str) -> str:
    """Return the value if it is one of the allowed labels, otherwise the default."""
    return value if value in allowed else default


def classify_ticket(ticket: str, client=None) -> ClassificationResult:
    """Classify a single ticket using few-shot prompting with Claude.

    Pass a client to reuse one, or to test without calling the API.
    """
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set.")
        client = anthropic.Anthropic(api_key=api_key)

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_few_shot_prompt(ticket)}],
    )
    parsed = parse_model_json(response.content[0].text)
    return ClassificationResult(
        ticket=ticket,
        category=_pick(parsed.get("category"), CATEGORIES, "unknown"),
        severity=_pick(parsed.get("severity"), SEVERITIES, "medium"),
        routing=_pick(parsed.get("routing"), ROUTES, "help_desk"),
        reason=str(parsed.get("reason", "")),
        model=MODEL,
    )


# ── Batch classification ─────────────────────────────────────
RESULT_FIELDS = ["ticket", "category", "severity", "routing", "reason", "model", "error"]


def batch_classify(input_path: str, output_path: str) -> None:
    """Classify tickets from a CSV file (column: ticket) and write the results to a CSV."""
    with open(input_path, newline="", encoding="utf-8") as f:
        tickets = [row["ticket"] for row in csv.DictReader(f)]

    if not tickets:
        console.print("[yellow]No tickets found in the input file.[/yellow]")
        return

    console.print(f"Classifying {len(tickets)} tickets...")
    results = []
    for i, ticket in enumerate(tickets, 1):
        console.print(f"  [{i}/{len(tickets)}] {ticket[:60]}...")
        try:
            results.append(asdict(classify_ticket(ticket)))
        except Exception as e:  # keep going; record the error for this ticket
            results.append({"ticket": ticket, "error": str(e)})

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    console.print(f"[green]Results saved to {output_path}[/green]")
    _print_summary(results)


def _print_summary(results: list) -> None:
    table = Table(box=box.ROUNDED, title="[bold]Classification Summary[/bold]")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    counts = {}
    for r in results:
        category = r.get("category", "error")
        counts[category] = counts.get(category, 0) + 1
    for category, count in sorted(counts.items()):
        table.add_row(category, str(count))
    console.print(table)


# ── Evaluation ───────────────────────────────────────────────
def evaluate(input_path: str) -> None:
    """Evaluate the classifier against labeled data.

    The CSV needs the columns: ticket, true_category, true_severity.
    """
    with open(input_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        console.print("[yellow]No labeled tickets found in the input file.[/yellow]")
        return

    cat_correct = sev_correct = 0
    misses = []
    for row in rows:
        ticket = row["ticket"]
        true_cat = row["true_category"]
        true_sev = row["true_severity"]
        try:
            result = classify_ticket(ticket)
        except Exception as e:  # count it as wrong and keep going
            console.print(f"[red]Error on '{ticket[:40]}': {e}[/red]")
            continue
        if result.category == true_cat:
            cat_correct += 1
        else:
            misses.append((ticket, result.category, true_cat))
        if result.severity == true_sev:
            sev_correct += 1

    total = len(rows)
    console.print("\n[bold]Evaluation Results[/bold]")
    console.print(f"Total tickets:      {total}")
    console.print(f"Category accuracy:  {cat_correct / total:.1%}  ({cat_correct}/{total})")
    console.print(f"Severity accuracy:  {sev_correct / total:.1%}  ({sev_correct}/{total})")

    if misses:
        console.print(f"\n[yellow]Category misses ({len(misses)}):[/yellow]")
        for ticket, predicted, true in misses:
            console.print(f"  Ticket: {ticket[:50]}")
            console.print(f"    Predicted: {predicted} | True: {true}")


# ── FastAPI ──────────────────────────────────────────────────
class TicketRequest(BaseModel):
    ticket: str


def create_app() -> FastAPI:
    app = FastAPI(
        title="LLM IT Support Ticket Classifier",
        description="Classifies IT support tickets using Claude few-shot prompting.",
        version="1.1.0",
        contact={"name": "ApepC", "url": "https://github.com/ApepC/llm-ticket-classifier"},
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "healthy", "model": MODEL}

    @app.post("/classify")
    def classify_endpoint(req: TicketRequest):
        if not req.ticket.strip():
            raise HTTPException(400, "Ticket text cannot be empty.")
        try:
            return asdict(classify_ticket(req.ticket))
        except Exception as e:
            raise HTTPException(500, str(e)) from e

    @app.get("/categories")
    def categories():
        return {
            "categories": list(CATEGORIES),
            "severities": list(SEVERITIES),
            "routing": list(ROUTES),
        }

    return app


# ── CLI ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LLM IT Support Ticket Classifier")
    sub = parser.add_subparsers(dest="command")

    cp = sub.add_parser("classify", help="Classify a single ticket")
    cp.add_argument("--ticket", required=True, help="Ticket description text")

    bp = sub.add_parser("batch", help="Batch classify from CSV")
    bp.add_argument("--input", required=True, help="Input CSV (column: ticket)")
    bp.add_argument("--output", required=True, help="Output CSV path")

    ep = sub.add_parser("evaluate", help="Evaluate against labeled CSV")
    ep.add_argument(
        "--input", required=True, help="CSV with columns: ticket, true_category, true_severity"
    )

    sp = sub.add_parser("serve", help="Start FastAPI server")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "classify":
        result = classify_ticket(args.ticket)
        console.print("\n[bold cyan]Classification Result[/bold cyan]")
        console.print(f"  Category: [bold]{result.category}[/bold]")
        console.print(f"  Severity: [bold]{result.severity}[/bold]")
        console.print(f"  Routing:  [bold]{result.routing}[/bold]")
        console.print(f"  Reason:   {result.reason}")
    elif args.command == "batch":
        batch_classify(args.input, args.output)
    elif args.command == "evaluate":
        evaluate(args.input)
    elif args.command == "serve":
        print(f"Starting classifier API at http://{args.host}:{args.port}")
        uvicorn.run(create_app(), host=args.host, port=args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
