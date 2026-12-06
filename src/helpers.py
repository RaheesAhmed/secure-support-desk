import ast
import json
import operator
import os
import re
import time
from collections import deque
from pathlib import Path

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool


def env(value: str) -> str:
    """Replaces dollar-brace environment placeholders so secrets stay out of code."""
    return re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: os.environ.get(m.group(1), ""), str(value))


def fill_url(template: str, args: dict) -> str:
    """Fills {{param}} placeholders, URL-encoding each value."""
    from urllib.parse import quote

    return re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: quote(str(args.get(m.group(1), ""))), template)


def read_response(res: httpx.Response) -> str:
    text = res.text
    if res.status_code >= 400:
        return f"HTTP {res.status_code}: {text[:1000]}"
    return text[:20_000]


def safe_path(root: Path, rel: str) -> Path:
    """Resolves a path inside root and rejects anything that escapes it."""
    base = root.resolve()
    target = (base / (rel or ".")).resolve()
    if target != base and base not in target.parents:
        raise ValueError("Path is outside the workspace")
    return target


def text_of(message) -> str:
    if message is None:
        return ""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


def last_text(messages) -> str:
    """Text of the most recent message."""
    if not messages:
        return ""
    text = getattr(messages[-1], "text", "")
    return text if isinstance(text, str) and text else text_of(messages[-1])


def as_text(value) -> str:
    """Any state value as text, for conditions."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def to_number(value) -> float:
    try:
        return float(str(value).strip() or 0)
    except ValueError:
        return 0.0


def to_bool(value) -> bool:
    return str(value).strip().lower() in ("true", "yes", "1")


def matches(text, operator: str, value: str) -> bool:
    t = as_text(text)
    v = as_text(value)
    if operator == "contains":
        return v.lower() in t.lower()
    if operator == "notContains":
        return v.lower() not in t.lower()
    if operator == "equals":
        return t.strip().lower() == v.strip().lower()
    if operator == "startsWith":
        return t.strip().lower().startswith(v.lower())
    if operator == "regex":
        return re.search(v, t, re.IGNORECASE) is not None
    if operator == "gte":
        return to_number(t) >= to_number(v)
    if operator == "lte":
        return to_number(t) <= to_number(v)
    if operator == "gt":
        return to_number(t) > to_number(v)
    if operator == "lt":
        return to_number(t) < to_number(v)
    if operator == "lengthGt":
        return len(t) > to_number(v)
    return False


def render(template: str, state: dict) -> str:
    """Fills {{input}}, {{last_message}} and {{variable}} placeholders from the state."""
    messages = state.get("messages", [])

    def lookup(key: str) -> str:
        if key == "input":
            for message in reversed(messages):
                if getattr(message, "type", "") in ("human", "user"):
                    return text_of(message)
            return ""
        if key == "last_message":
            return last_text(messages)
        value = state.get(key)
        return as_text(value)

    return re.sub(r"\{\{\s*([\w.]+)\s*\}\}", lambda m: lookup(m.group(1)), template)


def parse_value(text: str):
    """Turns "42", "true" or JSON text into a value; anything else stays a string."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def load_documents(files=None, urls=None):
    """Loads local text files and web pages as LangChain documents."""
    from langchain_core.documents import Document

    docs = []
    for file in files or []:
        with open(file, encoding="utf-8") as handle:
            docs.append(Document(page_content=handle.read(), metadata={"source": file}))
    for url in urls or []:
        res = httpx.get(url, follow_redirects=True, timeout=30)
        res.raise_for_status()
        html = res.text
        stripped = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", html, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", stripped)).strip()
        docs.append(Document(page_content=text, metadata={"source": url}))
    return docs


def memory_tools(namespace: str):
    """Long-term memory tools backed by the graph store (config.configurable.user_id)."""

    def scope(runtime: ToolRuntime):
        store = runtime.store
        if store is None:
            raise RuntimeError("Long-term memory needs a store on the agent.")
        config = runtime.config or {}
        user = str((config.get("configurable") or {}).get("user_id") or "default")
        return store, (namespace, user)

    @tool
    async def save_memory(memory: str, runtime: ToolRuntime) -> str:
        """Save a durable fact about the user or task to long-term memory (preferences, names, decisions) so it is available in future conversations."""
        import uuid

        store, ns = scope(runtime)
        key = uuid.uuid4().hex[:8]
        await store.aput(ns, key, {"memory": memory, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return f"Saved memory {key}."

    @tool
    async def search_memories(query: str, runtime: ToolRuntime) -> str:
        """Search long-term memory for facts saved in earlier conversations. Use it before answering questions about the user's preferences, details or past decisions."""
        store, ns = scope(runtime)
        items = await store.asearch(ns, limit=200)
        words = [w for w in re.split(r"\W+", query.lower()) if len(w) > 2]
        scored = []
        for item in items:
            text = str((item.value or {}).get("memory", ""))
            score = sum(1 for w in words if w in text.lower())
            scored.append((score, item.key, text))
        hits = [s for s in scored if s[0] > 0] if words else scored
        hits.sort(key=lambda s: s[0], reverse=True)
        return "\n".join(f"- [{key}] {text}" for _, key, text in hits[:10]) or "No matching memories."

    @tool
    async def delete_memory(id: str, runtime: ToolRuntime) -> str:
        """Delete a memory that is wrong or outdated, by the id shown in search results."""
        store, ns = scope(runtime)
        await store.adelete(ns, id)
        return f"Deleted memory {id}."

    return [save_memory, search_memories, delete_memory]


def file_tools(root_dir: str, allow_write: bool = True):
    """Read-only (or read-write) tools scoped to a workspace folder."""
    root = Path(root_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    @tool
    def read_file(file: str) -> str:
        """Read a text file from the workspace."""
        return safe_path(root, file).read_text(encoding="utf-8")

    @tool
    def list_files(dir: str = ".") -> str:
        """List files in a workspace directory."""
        target = safe_path(root, dir)
        return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir()))

    if not allow_write:
        return [read_file, list_files]

    @tool
    def write_file(file: str, content: str) -> str:
        """Create or overwrite a text file in the workspace."""
        target = safe_path(root, file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {file}"

    return [read_file, list_files, write_file]


def postgres_tools(connection_env: str = "DATABASE_URL", read_only: bool = True, row_limit: int = 100):
    """SQL access through psycopg; read-only by default."""

    @tool
    def sql_query(sql: str) -> str:
        """Run a single PostgreSQL statement and return the rows as JSON."""
        import psycopg

        url = os.environ.get(connection_env, "")
        if not url:
            return f"Set {connection_env} to a Postgres connection string."
        kwargs = {"options": "-c default_transaction_read_only=on"} if read_only else {}
        try:
            with psycopg.connect(url, **kwargs) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    if cur.description is None:
                        conn.commit()
                        return f"OK ({cur.rowcount} rows affected)"
                    cols = [d.name for d in cur.description]
                    rows = cur.fetchmany(row_limit)
                    return json.dumps([dict(zip(cols, row)) for row in rows], default=str)
        except Exception as err:
            return f"SQL error: {err}"

    return [sql_query]


_CALC_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _CALC_OPS:
        return _CALC_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_OPS:
        return _CALC_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numbers and + - * / // % ** are supported")


def calculator_tool():
    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression, e.g. (12 + 8) * 3."""
        try:
            return str(_eval_node(ast.parse(expression, mode="eval")))
        except Exception as err:
            return f"Cannot calculate: {err}"

    return calculator


def build_serpapi_tool():
    """Google results through SerpAPI; the package ships a utility but no Tool class."""

    @tool
    async def serpapi_search(query: str) -> str:
        """Google search results."""
        from langchain_community.utilities.serpapi import SerpAPIWrapper

        wrapper = SerpAPIWrapper(serpapi_api_key=os.environ.get("SERPAPI_API_KEY", ""))
        return str(await wrapper.arun(query))

    return serpapi_search


def build_google_custom_search_tool(num_results: int = 5):
    """Google Programmable Search Engine results; the package ships a utility but no Tool class."""

    @tool
    async def google_custom_search(query: str) -> str:
        """Google Programmable Search Engine results."""
        import asyncio

        from langchain_community.utilities.google_search import GoogleSearchAPIWrapper

        wrapper = GoogleSearchAPIWrapper(
            google_api_key=os.environ.get("GOOGLE_API_KEY", ""),
            google_cse_id=os.environ.get("GOOGLE_CSE_ID", ""),
        )
        results = await asyncio.to_thread(wrapper.results, query, num_results)
        return json.dumps(results, default=str)

    return google_custom_search


def build_exa_search_tool(num_results: int = 5):
    @tool
    async def exa_search(query: str) -> str:
        """Neural web search that finds pages by meaning."""
        from langchain_exa import ExaSearchResults

        search = ExaSearchResults(exa_api_key=os.environ.get("EXASEARCH_API_KEY", ""))
        result = await search.ainvoke({"query": query, "num_results": num_results})
        return result if isinstance(result, str) else json.dumps(result, default=str)

    return exa_search


def build_perplexity_search_tool(max_results: int = 5):
    @tool
    async def perplexity_search(query: str) -> str:
        """Ranked web results from Perplexity's Search API."""
        from langchain_perplexity import PerplexitySearchResults

        search = PerplexitySearchResults(pplx_api_key=os.environ.get("PERPLEXITY_API_KEY", ""))
        result = await search.ainvoke({"query": query, "max_results": max_results})
        return result if isinstance(result, str) else json.dumps(result, default=str)

    return perplexity_search


def build_google_places_tool(api_key_env: str = "GOOGLE_PLACES_API_KEY"):
    """Text search on Google Places (Places API v1)."""

    @tool
    async def google_places(query: str) -> str:
        """Find places, addresses and business details on Google Maps."""
        key = os.environ.get(api_key_env, "")
        if not key:
            return f"Set {api_key_env} to a Google Places API key."
        async with httpx.AsyncClient() as client:
            res = await client.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": key,
                    "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.rating,places.userRatingCount,places.websiteUri,places.nationalPhoneNumber,places.googleMapsUri",
                },
                json={"textQuery": query},
                timeout=30,
            )
        return read_response(res)

    return google_places


def build_google_routes_tool(api_key_env: str = "GOOGLE_ROUTES_API_KEY"):
    """Directions between two addresses (Routes API v2)."""

    @tool
    async def google_routes(origin: str, destination: str, travel_mode: str = "DRIVE") -> str:
        """Distance, travel time and route between two places."""
        key = os.environ.get(api_key_env, "")
        if not key:
            return f"Set {api_key_env} to a Google Routes API key."
        async with httpx.AsyncClient() as client:
            res = await client.post(
                "https://routes.googleapis.com/directions/v2:computeRoutes",
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": key,
                    "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.legs.steps.navigationInstruction,routes.polyline.encodedPolyline",
                },
                json={
                    "origin": {"address": origin},
                    "destination": {"address": destination},
                    "travelMode": travel_mode.upper(),
                },
                timeout=30,
            )
        return read_response(res)

    return google_routes


def build_dalle_image_tool(model: str = "dall-e-3"):
    @tool
    async def generate_image(prompt: str) -> str:
        """Generate an image from a text prompt with an OpenAI image model."""
        from openai import AsyncOpenAI

        result = await AsyncOpenAI().images.generate(model=model, prompt=prompt, n=1)
        image = result.data[0] if result.data else None
        if image is None:
            return "No image was generated."
        url = getattr(image, "url", None)
        if url:
            return url
        data = getattr(image, "b64_json", "") or ""
        return f"data:image/png;base64,{data}" if data else "No image was generated."

    return generate_image


class _RateLimitMiddleware(AgentMiddleware):
    def __init__(self, per_minute: int):
        super().__init__()
        self.per_minute = max(1, per_minute)
        self.calls = deque()

    def wrap_model_call(self, request, handler):
        while True:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= 60:
                self.calls.popleft()
            if len(self.calls) < self.per_minute:
                break
            time.sleep(60 - (now - self.calls[0]) + 0.01)
        self.calls.append(time.monotonic())
        return handler(request)


def rate_limit_middleware(per_minute: int):
    """Limits model calls to per_minute in any rolling minute; extra calls wait their turn."""
    return _RateLimitMiddleware(per_minute)
