from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel
from src.guardrails import check_guardrail
from src.helpers import as_text, last_text, matches
from typing import Annotated, Any, Literal, TypedDict
from src import agents
from src import memory
from src import models
from src import tools
import asyncio


def _merge_dicts(prev, new):
    return {**(prev or {}), **(new if isinstance(new, dict) else {})}


def _collect(prev, new):
    if new is None:
        return list(prev or [])
    return [*(prev or []), *(new if isinstance(new, list) else [new])]


def _add(prev, new):
    try:
        return (prev or 0) + float(new or 0)
    except (TypeError, ValueError):
        return prev or 0


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    route: str
    iterations: Annotated[dict[str, int], _merge_dicts]
    refund_amount: float
    summary: str


# Input
async def input_node(state: State) -> dict:
    return {}

# Screen Input: routes to "pass" or "blocked"
screen_input_guards = [
    {
        "name": "Prompt Injection Guardrail",
        "kind": "injection",
        "check_input": True,
        "check_output": False,
        "action": "block",
        "message": "I can't follow instructions that try to change how I work.",
    },
    {
        "name": "Length Guardrail",
        "kind": "length",
        "check_input": True,
        "check_output": False,
        "action": "block",
        "message": "That message is too long. Please shorten it.",
        "max_chars": 2000,
    },
    {
        "name": "Escalation Topics",
        "kind": "keywords",
        "check_input": True,
        "check_output": True,
        "action": "block",
        "message": "Sorry, I can't help with that request.",
        "words": ["lawsuit", "chargeback fraud", "hack"],
    },
]


async def screen_input_node(state: State) -> dict:
    text = last_text(state.get("messages", []))
    for guard in screen_input_guards:
        result = await check_guardrail(text, guard, "input")
        if result["ok"] or guard["action"] == "redact":
            continue
        if guard["action"] == "error":
            raise RuntimeError(f"{guard['name']} blocked the input: {result['reason']}")
        return {"route": "blocked", "messages": [AIMessage(content=guard["message"] or "Sorry, I can't help with that request.")]}
    return {"route": "pass"}

# Rejected
async def rejected_node(state: State) -> dict:
    return {}

# Route Ticket: the model classifies the latest message
route_ticket_routes = {"billing": "billing", "technical": "technical"}


class route_ticket_route(BaseModel):
    route: Literal["billing", "technical"]


async def route_ticket_node(state: State) -> dict:
    decision = await models.groq_gpt_oss_20b_model.with_structured_output(route_ticket_route).ainvoke(
        [
            {"role": "system", "content": "Classify the conversation into exactly one route:\n- billing: Charges, refunds, invoices, payment methods\n- technical: Bugs, errors, setup and how-to questions"},
            *state.get("messages", []),
        ]
    )
    return {"route": route_ticket_routes[decision.route]}

# Billing Specialist
async def billing_agent_node(state: State) -> dict:
    result = await agents.billing_agent.ainvoke({"messages": state.get("messages", [])})
    return {"messages": result["messages"][-1:], **(result["structured_response"].model_dump() if hasattr(result.get("structured_response"), "model_dump") else result.get("structured_response") or {})}

# Tech Specialist
async def tech_agent_node(state: State) -> dict:
    result = await agents.tech_agent.ainvoke({"messages": state.get("messages", [])}, {"recursion_limit": 13})
    return {"messages": result["messages"][-1:]}

# Refund Needed?
async def refund_needed_node(state: State) -> dict:
    route = "true" if matches(as_text(state.get("refund_amount", "")), "gt", "0") else "false"
    return {"route": route}

# Manager Approval: pauses until resumed with Command(resume="yes")
async def manager_approval_node(state: State) -> dict:
    decision = interrupt({"question": "Approve this refund?", "content": last_text(state.get("messages", []))})
    approved = decision is True or str(decision).strip().lower() in ("y", "yes", "approve", "approved", "true")
    return {"route": "approved" if approved else "rejected"}

# Resolved
async def resolved_node(state: State) -> dict:
    return {}

# Refund Declined
async def refund_declined_node(state: State) -> dict:
    return {}

# Answered
async def answered_node(state: State) -> dict:
    return {}

# Where each branch of Screen Input leads
screen_input_branches = {"pass": ["route_ticket"], "blocked": ["rejected"]}


def screen_input_route(state: State):
    return [END if t == "__END__" else t for t in screen_input_branches.get(state.get("route", ""), [END])]

# Where each branch of Route Ticket leads
route_ticket_branches = {"billing": ["billing_agent"], "technical": ["tech_agent"]}


def route_ticket_route(state: State):
    return [END if t == "__END__" else t for t in route_ticket_branches.get(state.get("route", ""), [END])]

# Where each branch of Refund Needed? leads
refund_needed_branches = {"true": ["manager_approval"], "false": ["resolved"]}


def refund_needed_route(state: State):
    return [END if t == "__END__" else t for t in refund_needed_branches.get(state.get("route", ""), [END])]

# Where each branch of Manager Approval leads
manager_approval_branches = {"approved": ["resolved"], "rejected": ["refund_declined"]}


def manager_approval_route(state: State):
    return [END if t == "__END__" else t for t in manager_approval_branches.get(state.get("route", ""), [END])]


builder = StateGraph(State)
builder.add_node("input", input_node)
builder.add_node("screen_input", screen_input_node)
builder.add_node("rejected", rejected_node)
builder.add_node("route_ticket", route_ticket_node)
builder.add_node("billing_agent", billing_agent_node)
builder.add_node("tech_agent", tech_agent_node)
builder.add_node("refund_needed", refund_needed_node)
builder.add_node("manager_approval", manager_approval_node)
builder.add_node("resolved", resolved_node)
builder.add_node("refund_declined", refund_declined_node)
builder.add_node("answered", answered_node)
builder.add_edge(START, "input")
builder.add_edge("input", "screen_input")
builder.add_conditional_edges("screen_input", screen_input_route)
builder.add_edge("rejected", END)
builder.add_conditional_edges("route_ticket", route_ticket_route)
builder.add_edge("billing_agent", "refund_needed")
builder.add_edge("tech_agent", "answered")
builder.add_conditional_edges("refund_needed", refund_needed_route)
builder.add_conditional_edges("manager_approval", manager_approval_route)
builder.add_edge("resolved", END)
builder.add_edge("refund_declined", END)
builder.add_edge("answered", END)


graph = builder.compile(checkpointer=memory.checkpointer)
