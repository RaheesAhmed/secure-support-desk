"""Production HTTP API for the workflow.

    GET  /health                 liveness probe
    POST /v1/invoke              run to completion, JSON response
    POST /v1/stream              Server-Sent Events: tokens, reasoning, tool calls, usage, result
    POST /v1/events              raw LangGraph stream: every mode, including sub-agents (SSE)
    GET  /v1/threads/{thread_id}   conversation history of a thread
    POST /v1/resume              answer an approval and continue

Set API_KEY to require "Authorization: Bearer <API_KEY>" on /v1 routes.
"""

import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from langgraph.types import Command

from src.graph import graph
from src import memory

load_dotenv()
PORT = int(os.environ.get("PORT", "8000"))
API_KEY = os.environ.get("API_KEY")
RECURSION_LIMIT = int(os.environ.get("RECURSION_LIMIT", "50"))
# How often LangGraph saves checkpoints: "exit" | "async" | "sync".
DURABILITY = os.environ.get("DURABILITY", "async")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    memory.close()


app = FastAPI(title="Secure Support Desk", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in os.environ.get("CORS_ORIGIN", "*").split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def require_key(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")


if not API_KEY:
    print("API_KEY is not set: anyone who can reach this server can use the API.")

router = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=100_000)


class ChatRequest(BaseModel):
    message: str | None = Field(default=None, min_length=1, max_length=100_000)
    messages: list[ChatMessage] | None = Field(default=None, max_length=200)
    thread_id: str | None = Field(default=None, min_length=1, max_length=200)
    user_id: str | None = Field(default=None, min_length=1, max_length=200)


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=200)
    resume: Any


def input_for(body: ChatRequest) -> dict:
    return {"messages": [m.model_dump() for m in body.messages] if body.messages else [{"role": "user", "content": body.message}]}


def config_for(thread_id: str, user_id: str | None = None) -> dict:
    return {
        "configurable": {"thread_id": thread_id, "user_id": user_id or "default"},
        "recursion_limit": RECURSION_LIMIT,
        "durability": DURABILITY,
    }


def text_of(message: Any) -> str:
    if message is None:
        return ""
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    return ""


def type_of(message: Any) -> str:
    if getattr(message, "type", None):
        return str(message.type)
    name = type(message).__name__
    return "ai" if name.startswith("AI") else "human" if name.startswith("Human") else name


def jsonable(value: Any) -> Any:
    return value.model_dump() if hasattr(value, "model_dump") else value


def interrupts_of(updates: Any) -> Any:
    items = updates.get("__interrupt__") if isinstance(updates, dict) else None
    if not items:
        return None
    item = items[0]
    return getattr(item, "value", item)


def summarize(result: dict, thread_id: str) -> dict:
    messages = result.get("messages") or []
    output = {
        "thread_id": thread_id,
        "output": text_of(messages[-1]) if messages else "",
    }
    structured = result.get("structured_response")
    if structured is not None:
        output["structured"] = jsonable(structured)
    pending = interrupts_of(result)
    if pending is not None:
        output["interrupt"] = pending
    return output


def unpack(chunk: Any) -> tuple[tuple, str, Any]:
    if isinstance(chunk, tuple):
        if len(chunk) == 3:
            return chunk[0], chunk[1], chunk[2]
        if len(chunk) == 2:
            return (), chunk[0], chunk[1]
    return (), "values", chunk


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/invoke")
async def invoke(body: ChatRequest) -> dict:
    if not body.message and not body.messages:
        raise HTTPException(status_code=400, detail="Send a message (or a messages array).")
    thread_id = body.thread_id or str(uuid.uuid4())
    result = await graph.ainvoke(input_for(body), config_for(thread_id, body.user_id))
    return summarize(result, thread_id)


@router.post("/stream")
async def stream(body: ChatRequest, request: Request) -> StreamingResponse:
    if not body.message and not body.messages:
        raise HTTPException(status_code=400, detail="Send a message (or a messages array).")
    thread_id = body.thread_id or str(uuid.uuid4())

    async def events():
        yield sse("start", {"thread_id": thread_id})
        output = ""
        structured = None
        pending = None
        run_id = None
        try:
            stream = graph.astream(
                input_for(body),
                config_for(thread_id, body.user_id),
                stream_mode=["messages", "updates", "tools", "custom"],
                subgraphs=True,
            )
            async for chunk in stream:
                namespace, mode, data = unpack(chunk)
                subagent = namespace[0].split(":")[0] if namespace else None
                if mode == "messages":
                    message = data[0] if isinstance(data, tuple) else data
                    if type_of(message) not in ("ai", "AIMessageChunk"):
                        continue
                    text = text_of(message)
                    if text:
                        yield sse("token", {"text": text, "subagent": subagent})
                    reasoning = (getattr(message, "additional_kwargs", None) or {}).get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        yield sse("reasoning", {"text": reasoning, "subagent": subagent})
                    for call in getattr(message, "tool_call_chunks", None) or []:
                        yield sse("tool_call_delta", {
                            "index": call.get("index"),
                            "id": call.get("id"),
                            "name": call.get("name"),
                            "args": call.get("args"),
                            "subagent": subagent,
                        })
                    usage = getattr(message, "usage_metadata", None)
                    if usage:
                        yield sse("usage", {**usage, "subagent": subagent})
                elif mode == "tools":
                    event = data.get("event") if isinstance(data, dict) else None
                    payload = data.get("data") if isinstance(data, dict) else None
                    call_id = (data or {}).get("toolCallId") or (data or {}).get("run_id")
                    name = (data or {}).get("name")
                    if event == "on_tool_start":
                        yield sse("tool_start", {"id": call_id, "name": name, "input": (payload or {}).get("input", data.get("input") if isinstance(data, dict) else None), "subagent": subagent})
                    elif event == "on_tool_end":
                        result = (payload or {}).get("output", (data or {}).get("output") if isinstance(data, dict) else None)
                        yield sse("tool_end", {"id": call_id, "name": name, "output": text_of(result)[:20_000], "subagent": subagent})
                    elif event == "on_tool_error":
                        error = (payload or {}).get("error", (data or {}).get("error") if isinstance(data, dict) else None)
                        yield sse("tool_error", {"id": call_id, "name": name, "error": str(getattr(error, "message", error)), "subagent": subagent})
                elif mode == "custom":
                    yield sse("custom", {"data": data, "subagent": subagent})
                elif mode == "updates" and not namespace:
                    for key, update in (data or {}).items():
                        pending = interrupts_of(data) if key == "__interrupt__" else pending
                        if isinstance(update, dict):
                            if update.get("structured_response") is not None:
                                structured = jsonable(update["structured_response"])
                            for message in update.get("messages") or []:
                                if type_of(message) == "ai" and not getattr(message, "tool_calls", None):
                                    output = text_of(message)
            if structured is not None:
                yield sse("structured", structured)
            if pending is not None:
                yield sse("interrupt", {"value": pending})
            yield sse("done", {"thread_id": thread_id, "output": output})
        except Exception as err:  # noqa: BLE001
            print(err)
            yield sse("error", {"error": "The agent failed. See the server logs."})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Thread-Id": thread_id})


@router.post("/events")
async def raw_events(body: ChatRequest, request: Request) -> StreamingResponse:
    if not body.message and not body.messages:
        raise HTTPException(status_code=400, detail="Send a message (or a messages array).")
    thread_id = body.thread_id or str(uuid.uuid4())

    async def events():
        stream = graph.astream(
            input_for(body),
            config_for(thread_id, body.user_id),
            stream_mode=["values", "updates", "messages", "tools", "tasks", "checkpoints", "custom"],
            subgraphs=True,
        )
        async for chunk in stream:
            namespace, mode, data = unpack(chunk)
            yield sse(mode, {"namespace": list(namespace), "data": data})
        yield sse("end", {"thread_id": thread_id})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Thread-Id": thread_id})


@router.get("/threads/{thread_id}")
async def thread(thread_id: str) -> dict:
    state = await graph.aget_state(config_for(thread_id))
    messages = (state.values or {}).get("messages") or []
    return {
        "thread_id": thread_id,
        "messages": [{"role": type_of(m), "content": text_of(m)} for m in messages],
        "pending": list(state.next),
    }


# Continue a run that paused for approval. For tool approvals send
# { "resume": { "decisions": [{ "type": "approve" }] } }; for a Human
# Approval step send { "resume": "yes" } or { "resume": "no" }.
@router.post("/resume")
async def resume(body: ResumeRequest) -> dict:
    result = await graph.ainvoke(Command(resume=body.resume), config_for(body.thread_id))
    return summarize(result, body.thread_id)


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
