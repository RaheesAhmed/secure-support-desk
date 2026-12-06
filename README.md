# Secure Support Desk

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-1C3C3C.svg)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)

**A secure, human-in-the-loop support agent built with LangGraph and LangChain.**

Secure Support Desk demonstrates how to combine guardrails, specialist agents, tool access, sensitive-data protection, and approval workflows in one production-shaped support system.

Repository: https://github.com/RaheesAhmed/secure-support-desk.git

```mermaid
flowchart LR
    A[Customer Request] --> B{Security Guardrails}
    B -->|Approved| C{Ticket Router}
    B -->|Blocked| D[Safe Rejection]
    C -->|Billing| E[Billing Agent]
    C -->|Technical| F[Technical Agent]
    E --> G{Refund Required?}
    G -->|Yes| H[Human Approval]
    G -->|No| I[Resolved]
    H -->|Approved| I
    H -->|Rejected| J[Refund Declined]
    F --> K[Answered]
```

## Why Secure Support Desk

Support automation should do more than call an LLM. It needs clear boundaries, explainable routing, controlled tool access, and approval points for consequential actions.

This project provides a focused reference implementation with:

- Guardrails for prompt injection, oversized input, and prohibited topics
- LLM-powered routing to billing or technical specialists
- PII masking and secrets redaction before model, output, and tool-result processing
- A structured billing workflow with order lookup and service-status tools
- Technical research through Stack Exchange and Wikipedia
- Human approval before a refund proceeds
- Conversation checkpoints for state inspection and replay
- JSON, streaming, and raw LangGraph API interfaces

## Workflow

1. **Screen request** — reject unsafe or unsupported input before it reaches an agent.
2. **Route ticket** — classify the request as billing or technical.
3. **Run a specialist** — use a billing or technical agent with scoped tools.
4. **Protect sensitive data** — mask card numbers and redact secrets or charge IDs.
5. **Check for refunds** — billing responses include a structured refund amount.
6. **Pause for approval** — refunds greater than zero require a human decision.
7. **Resume or decline** — continue the workflow using the approved decision.

## Security Controls

| Control | Implementation |
|---|---|
| Prompt injection screening | Input guardrail blocks instruction-hijacking attempts |
| Input limits | Requests over 2,000 characters are rejected |
| Topic blocking | Configured escalation keywords are blocked |
| PII masking | Credit-card numbers are masked across inputs and outputs |
| Secret redaction | API keys and secrets are removed from agent and tool data |
| Charge-ID filtering | Charge identifiers matching `ch_...` are redacted |
| Refund policy | Billing output is judged for a maximum $100 refund |
| Human approval | Refund decisions pause the graph until explicitly resumed |
| API protection | Optional Bearer authentication on all `/v1` routes |

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- A [Groq API key](https://console.groq.com/)

### Clone the repository

```bash
git clone https://github.com/RaheesAhmed/secure-support-desk.git
cd secure-support-desk
```

### Configure

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Set the required key in `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

### Run the CLI

```bash
uv sync
uv run python -m src.index "I was charged twice for order 1042"
```

The CLI asks for confirmation if the workflow reaches a refund approval step.

### Run the API

```bash
uv run uvicorn src.server:app --reload --port 8000
```

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## API

### Invoke

```bash
curl -X POST http://localhost:8000/v1/invoke \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I was charged twice for order 1042",
    "thread_id": "demo"
  }'
```

When approval is required, the response includes an interrupt:

```json
{
  "thread_id": "demo",
  "output": "",
  "structured": {
    "refund_amount": 49.0,
    "summary": "Duplicate charge reported for order 1042"
  },
  "interrupt": {
    "question": "Approve this refund?",
    "content": "..."
  }
}
```

### Resume

Approve:

```bash
curl -X POST http://localhost:8000/v1/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","resume":"yes"}'
```

Reject:

```bash
curl -X POST http://localhost:8000/v1/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","resume":"no"}'
```

### Stream

```bash
curl -N -X POST http://localhost:8000/v1/stream \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How do I reset my account password?",
    "thread_id": "demo"
  }'
```

The stream emits `token`, `reasoning`, `tool_call_delta`, `tool_start`, `tool_end`, `usage`, `structured`, `interrupt`, and `done` events.

| Route | Method | Description |
|---|---|---|
| `/health` | `GET` | Liveness probe |
| `/v1/invoke` | `POST` | Run the workflow to completion or an interrupt |
| `/v1/stream` | `POST` | Stream workflow events with Server-Sent Events |
| `/v1/events` | `POST` | Stream raw LangGraph state, messages, tools, tasks, and checkpoints |
| `/v1/threads/{thread_id}` | `GET` | Read thread history and pending steps |
| `/v1/resume` | `POST` | Resume a paused workflow |

## Configuration

| Variable | Required | Default | Description |
|---|---:|---:|---|
| `GROQ_API_KEY` | Yes | — | Groq API key for routing and specialist models |
| `API_KEY` | No | — | Bearer key required for `/v1` routes |
| `PORT` | No | `8000` | Default server port |
| `RECURSION_LIMIT` | No | `50` | Maximum graph recursion depth |
| `DURABILITY` | No | `async` | Checkpoint durability: `exit`, `async`, or `sync` |
| `CORS_ORIGIN` | No | `*` | Comma-separated CORS origins |
| `THREAD_ID` | No | `support` | Default CLI and time-travel thread |

To protect the API:

```dotenv
API_KEY=replace_with_a_long_random_token
```

Protected requests must include:

```text
Authorization: Bearer <API_KEY>
```

## Project Structure

```text
src/
├── agents.py       Billing and technical specialist agents
├── graph.py        LangGraph state, nodes, and routing
├── guardrails.py   Input, output, PII, and policy guardrails
├── helpers.py      Shared utilities
├── index.py        Command-line entry point
├── memory.py       In-process conversation checkpointer
├── models.py       Groq model configuration
├── server.py       FastAPI application
├── time_travel.py  Checkpoint replay and fork tooling
├── tools.py        Billing and research tools
└── visualize.py    Mermaid graph generator
tests/
└── test_graph.py   Graph structure and optional end-to-end tests
```

## Development

### Run tests

```bash
uv run pytest
```

The default suite validates graph structure without making model calls.

For an end-to-end Groq test:

```bash
RUN_E2E=1 uv run pytest
```

Windows PowerShell:

```powershell
$env:RUN_E2E="1"; uv run pytest
```

### Visualize the graph

```bash
uv run python -m src.visualize
```

The compiled graph can also be viewed in [GRAPH.md](GRAPH.md) or pasted into [Mermaid Live](https://mermaid.live).

### Inspect checkpoints

```bash
uv run python -m src.time_travel
uv run python -m src.time_travel <checkpoint_id>
uv run python -m src.time_travel <checkpoint_id> "replacement message"
```

The last command forks the selected checkpoint with a replacement message.

### LangGraph Studio

```bash
uv add --dev "langgraph-cli[inmem]"
uv run langgraph dev
```

Studio provides live graph inspection, thread state, checkpoint history, rewind, and fork controls. The [langgraph.json](langgraph.json) file maps Studio to `src/graph.py:graph`.

## Docker

Build and run:

```bash
docker build -t secure-support-desk .
docker run --env-file .env -p 8000:8000 secure-support-desk
```

The container uses `uv sync --no-dev` and starts `src.server:app`.

## Production Notes

The included checkpointer is in-memory and is suitable for development and demonstrations. A production deployment should replace it with a persistent LangGraph checkpointer such as PostgreSQL, manage secrets with a secret manager, restrict CORS origins, add rate limiting and request observability, and define an audited approval process.

## Contributing

Contributions are welcome. Please open an issue to discuss larger changes, then submit a pull request with focused tests and documentation updates.

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Rahees Ahmed.
