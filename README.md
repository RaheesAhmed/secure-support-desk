# Secure Support Desk

Secure Support Desk is a Python reference application for building an observable, policy-aware support workflow with LangGraph and LangChain.

It screens incoming requests, routes them to billing or technical specialists, protects sensitive output, and pauses for human approval before completing eligible refunds.

## Highlights

- Prompt-injection, message-length, and banned-topic guardrails
- LLM-based billing-versus-technical ticket routing
- Billing tools for order lookup and payment-provider status
- Technical research through Stack Exchange and Wikipedia
- Credit-card masking, secret redaction, and charge-ID filtering
- Optional human approval for refunds
- In-process conversation checkpoints
- JSON and Server-Sent Events HTTP endpoints
- LangGraph Studio and Docker support

## Architecture

The workflow starts with input validation, then selects a specialist. Billing requests proceed through a refund check and may pause for approval. Technical requests go directly to an answer step.

```mermaid
graph TD
  input["Input"]
  input --> screen_input
  screen_input["Screen Input"]
  screen_input -->|Pass| route_ticket
  screen_input -->|Blocked| rejected
  rejected["Rejected"]
  route_ticket["Route Ticket"]
  route_ticket -->|Billing| billing_agent
  route_ticket -->|Technical| tech_agent
  billing_agent["Billing Specialist"]
  billing_agent --> refund_needed
  tech_agent["Technical Specialist"]
  tech_agent --> answered
  refund_needed["Refund Needed?"]
  refund_needed -->|True| manager_approval
  refund_needed -->|False| resolved
  manager_approval["Manager Approval"]
  manager_approval -->|Approved| resolved
  manager_approval -->|Rejected| refund_declined
  resolved["Resolved"]
  refund_declined["Refund Declined"]
  answered["Answered"]
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- A [Groq API key](https://console.groq.com/)

## Quick start

1. Copy the environment template:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

2. Add your credentials to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

3. Install dependencies and run the sample:

```bash
uv sync
uv run python -m src.index "I was charged twice for order 1042"
```

To start the HTTP API:

```bash
uv run uvicorn src.server:app --reload --port 8000
```

- API: http://localhost:8000
- Interactive documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Configuration

| Variable | Required | Default | Description |
|---|---:|---:|---|
| `GROQ_API_KEY` | Yes | — | Groq API key for routing and agent models |
| `API_KEY` | No | — | Bearer key for `/v1` routes |
| `PORT` | No | `8000` | Default port used by the server module |
| `RECURSION_LIMIT` | No | `50` | Maximum LangGraph recursion depth |
| `DURABILITY` | No | `async` | Checkpoint durability: `exit`, `async`, or `sync` |
| `CORS_ORIGIN` | No | `*` | Comma-separated allowed CORS origins |
| `THREAD_ID` | No | `support` | Thread ID for CLI and time-travel commands |

When `API_KEY` is set, protected requests must include:

```text
Authorization: Bearer <API_KEY>
```

## HTTP API

### Invoke a workflow

```bash
curl -X POST http://localhost:8000/v1/invoke \
  -H "Content-Type: application/json" \
  -d '{"message":"I was charged twice for order 1042","thread_id":"demo"}'
```

Example response:

```json
{
  "thread_id": "demo",
  "output": "I can help with that order.",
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

The `interrupt` field appears when the workflow is waiting for human approval.

### Resume after approval

```bash
curl -X POST http://localhost:8000/v1/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","resume":"yes"}'
```

Use `"no"` to reject the refund.

### Stream output

```bash
curl -N -X POST http://localhost:8000/v1/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"How do I reset my account password?","thread_id":"demo"}'
```

The stream emits events such as `token`, `reasoning`, `tool_call_delta`, `tool_start`, `tool_end`, `usage`, `structured`, `interrupt`, and `done`.

| Route | Purpose |
|---|---|
| `GET /health` | Liveness probe |
| `POST /v1/invoke` | Run the workflow and return the final result |
| `POST /v1/stream` | Stream workflow events over Server-Sent Events |
| `POST /v1/events` | Stream raw LangGraph modes and sub-agent events |
| `GET /v1/threads/{thread_id}` | Read conversation history and pending steps |
| `POST /v1/resume` | Resume an interrupted approval |

## Project layout

```text
src/
  graph.py          LangGraph state, nodes, and routing
  agents.py         Billing and technical specialist agents
  models.py         Groq model initialization
  tools.py          Billing and research tools
  memory.py         In-process checkpointer configuration
  helpers.py        Shared text, HTTP, matching, and utility functions
  guardrails.py     Guardrail implementations and middleware
  server.py         FastAPI application
  index.py          Command-line entry point
  visualize.py      Prints the compiled graph as Mermaid
  time_travel.py    List, replay, and fork checkpoints
tests/
  test_graph.py     Structural test plus an opt-in end-to-end test
```

## Development

### Test

```bash
uv run pytest
```

The default test suite does not require API credentials. To run the sample against Groq:

```bash
RUN_E2E=1 uv run pytest
```

On Windows PowerShell:

```powershell
$env:RUN_E2E="1"; uv run pytest
```

### Visualize

```bash
uv run python -m src.visualize
```

Paste the generated Mermaid output into [Mermaid Live](https://mermaid.live), or open [GRAPH.md](GRAPH.md) for the project diagram.

### Inspect and replay checkpoints

```bash
uv run python -m src.time_travel
uv run python -m src.time_travel <checkpoint_id>
uv run python -m src.time_travel <checkpoint_id> "replacement message"
```

The final command creates a fork by replacing the state message and replaying from the selected checkpoint.

### LangGraph Studio

The project can use LangGraph CLI for local graph inspection:

```bash
uv add --dev "langgraph-cli[inmem]"
uv run langgraph dev
```

Studio lets you chat with the graph, inspect state at every step, and rewind or fork checkpoints. `langgraph.json` points LangGraph tooling to `src/graph.py:graph`.

## Docker

```bash
docker build -t secure-support-desk .
docker run --env-file .env -p 8000:8000 secure-support-desk
```

The image installs dependencies with `uv sync --no-dev` and serves `src.server:app`.
