"""Time travel: inspect, replay and fork a thread's checkpoints.

    uv run python -m src.time_travel                        list the checkpoints of a thread
    uv run python -m src.time_travel <checkpoint_id>        replay the run from that checkpoint
    uv run python -m src.time_travel <checkpoint_id> "new message"   fork: edit the state, then replay
"""

import asyncio
import os
import sys

from dotenv import load_dotenv

from src.graph import graph
from src.helpers import last_text
from src.memory import DEFAULT_THREAD_ID

load_dotenv()

checkpoint_id = sys.argv[1] if len(sys.argv) > 1 else None
new_message = sys.argv[2] if len(sys.argv) > 2 else None
THREAD = {"configurable": {"thread_id": os.environ.get("THREAD_ID") or DEFAULT_THREAD_ID}}


async def main() -> None:
    if not checkpoint_id:
        async for snapshot in graph.aget_state_history(THREAD):
            messages = (snapshot.values or {}).get("messages") or []
            config = snapshot.config.get("configurable", {})
            step = (snapshot.metadata or {}).get("step", "?")
            tail = last_text(messages[-1:])[:60] if messages else ""
            print(f"{config.get('checkpoint_id')}  step {step}  next: {list(snapshot.next)}  {tail}")
        return
    config = {"configurable": {**THREAD["configurable"], "checkpoint_id": checkpoint_id}}
    if new_message:
        # Fork: write an edited state as a new checkpoint, then continue from it.
        config = await graph.aupdate_state(config, {"messages": [{"role": "user", "content": new_message}]})
    result = await graph.ainvoke(None, config)
    print(last_text(result["messages"][-1:]))


asyncio.run(main())
