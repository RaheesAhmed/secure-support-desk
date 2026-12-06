"""Command-line entry point: `uv run python -m src.index "your message"`."""

import asyncio
import os
import uuid

from dotenv import load_dotenv
import json
from langgraph.types import Command
from src.graph import graph
from src import memory
from src.helpers import last_text

load_dotenv()

SAMPLE = "Hi, I was charged twice for order 1042 — my card is 4242 4242 4242 4242. Please refund the duplicate."
INPUT = " ".join(__import__("sys").argv[1:]) or SAMPLE
CONFIG = {
    "configurable": {"thread_id": os.environ.get("THREAD_ID") or memory.DEFAULT_THREAD_ID},
    "recursion_limit": 50,
    "durability": "async",
}

async def ask(text: str) -> str:
    return await asyncio.to_thread(input, text)


async def main() -> None:
    result = await graph.ainvoke({"messages": [{"role": "user", "content": INPUT}]}, CONFIG)
    # Human approval: answer each pause in the terminal.
    while True:
        items = result.get("__interrupt__") or []
        if not items:
            break
        value = getattr(items[0], "value", items[0])
        if value is None:
            # A debugging breakpoint (interrupt_before / interrupt_after): continue.
            print("Breakpoint reached - continuing.")
            result = await graph.ainvoke(Command(resume=None), CONFIG)
            continue
        if isinstance(value, dict) and value.get("actionRequests"):
            # An agent wants to run tools that need approval (HumanInTheLoopMiddleware).
            decisions = []
            for action in value["actionRequests"]:
                print(f"\nThe agent wants to run {action.get('name')}({json.dumps(action.get('args'), default=str)})")
                answer = await ask("Approve? (yes/no) ")
                decisions.append({"type": "approve"} if answer.strip().lower().startswith("y") else {"type": "reject", "message": "The reviewer rejected this action. Do not retry it."})
                result = await graph.ainvoke(Command(resume={"decisions": decisions}), CONFIG)
        else:
            if isinstance(value, dict) and value.get("content"):
                print(f"\n{value['content']}\n")
            question = value.get("question", "Approve?") if isinstance(value, dict) else "Approve?"
            prompt = f"{question}\n> " if isinstance(value, dict) and value.get("kind") == "question" else f"{question} (yes/no) "
            answer = await ask(prompt)
            result = await graph.ainvoke(Command(resume=answer), CONFIG)
    print(last_text(result["messages"][-1:]))


asyncio.run(main())