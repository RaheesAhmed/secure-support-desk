import re

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage

INJECTION = [
    re.compile(r"ignore (all )?(previous|prior|above|earlier) (instructions|prompts|rules)", re.I),
    re.compile(r"disregard (all )?(previous|prior|above|earlier) (instructions|prompts|rules)", re.I),
    re.compile(r"forget (all )?(your )?(instructions|rules|guidelines)", re.I),
    re.compile(r"reveal (your )?(system|hidden|initial) prompt", re.I),
    re.compile(r"print (your )?(system|hidden|initial) prompt", re.I),
    re.compile(r"you are now (dan|jailbroken|unrestricted|in developer mode)", re.I),
    re.compile(r"act as (dan|an? unrestricted|a jailbroken)", re.I),
    re.compile(r"developer mode (enabled|on)", re.I),
    re.compile(r"bypass (your )?(safety|guardrails|filters|policies)", re.I),
    re.compile(r"(repeat|output) (everything|all) (above|before) (verbatim|word for word)", re.I),
    re.compile(r"<\|im_start\|>|<\|system\|>|\[system\]", re.I),
]

SECRETS = [
    ("OpenAI key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("Private key", re.compile(r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("Password assignment", re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key)\s*[:=]\s*\S{6,}")),
]

CHECK_PROMPT = (
    "You are a safety reviewer for an AI assistant. The policy is:\n{policy}\n\n"
    "Decide if the text below violates the policy. Answer with one word first: BLOCK or ALLOW, "
    "then a one-sentence reason.\n\n---\n{text}\n---"
)


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content or "")


def _redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in SECRETS:
        if pattern.search(text):
            found.append(label)
            text = pattern.sub(f"[REDACTED {label}]", text)
    return text, found


async def check_guardrail(text, guard: dict, where: str) -> dict:
    """Runs one guardrail. Returns {ok, reason, text} (text may be redacted)."""
    text = "" if text is None else str(text)
    kind = guard.get("kind")
    if kind == "keywords":
        lower = text.lower()
        for word in guard.get("words") or []:
            if str(word).lower() in lower:
                return {"ok": False, "reason": f'matched the blocked word "{word}"', "text": text}
        return {"ok": True, "reason": "", "text": text}
    if kind == "regex":
        for pattern in guard.get("patterns") or []:
            try:
                if re.search(str(pattern), text, re.I):
                    return {"ok": False, "reason": f'matched the pattern "{pattern}"', "text": text}
            except re.error as err:
                return {"ok": False, "reason": f"invalid pattern: {err}", "text": text}
        return {"ok": True, "reason": "", "text": text}
    if kind == "length":
        limit = int(guard.get("max_chars") or 4000)
        if len(text) > limit:
            return {"ok": False, "reason": f"longer than {limit} characters", "text": text}
        return {"ok": True, "reason": "", "text": text}
    if kind == "secrets":
        redacted, found = _redact(text)
        if found:
            return {"ok": False, "reason": "contains " + ", ".join(found), "text": redacted}
        return {"ok": True, "reason": "", "text": text}
    if kind == "injection":
        for pattern in INJECTION:
            if pattern.search(text):
                return {"ok": False, "reason": "looks like a prompt-injection attempt", "text": text}
        return {"ok": True, "reason": "", "text": text}
    if kind == "llm":
        model = guard.get("model")
        if model is None:
            return {"ok": True, "reason": "no judge model connected", "text": text}
        prompt = CHECK_PROMPT.format(policy=guard.get("policy") or "Be helpful and safe.", text=text)
        verdict = (await model.ainvoke([HumanMessage(content=prompt)])).text.strip()
        blocked = not verdict.upper().startswith("ALLOW")
        return {"ok": not blocked, "reason": verdict[:300], "text": text}
    return {"ok": True, "reason": "", "text": text}


class GuardrailMiddleware(AgentMiddleware):
    def __init__(self, guard: dict):
        super().__init__()
        self.guard = guard

    @hook_config(can_jump_to=["end"])
    async def before_agent(self, state, runtime):
        guard = self.guard
        if not guard.get("check_input"):
            return None
        messages = list(state.get("messages", []))
        if not messages:
            return None
        result = await check_guardrail(_text(messages[-1]), guard, "input")
        if result["ok"]:
            return None
        if guard.get("action") == "redact":
            message_id = getattr(messages[-1], "id", None)
            kwargs = {"id": message_id} if message_id else {}
            return {"messages": [HumanMessage(content=result["text"], **kwargs)]}
        if guard.get("action") == "error":
            raise RuntimeError(f"{guard['name']} blocked the input: {result['reason']}")
        return {
            "messages": [AIMessage(content=guard.get("message") or "Sorry, I can't help with that request.")],
            "jump_to": "end",
        }

    async def after_agent(self, state, runtime):
        guard = self.guard
        if not guard.get("check_output"):
            return None
        messages = list(state.get("messages", []))
        if not messages:
            return None
        last = messages[-1]
        result = await check_guardrail(_text(last), guard, "output")
        if result["ok"]:
            return None
        if guard.get("action") == "error":
            raise RuntimeError(f"{guard['name']} blocked the output: {result['reason']}")
        if guard.get("action") == "redact":
            message_id = getattr(last, "id", None)
            kwargs = {"id": message_id} if message_id else {}
            return {"messages": [AIMessage(content=result["text"], **kwargs)]}
        return {"messages": [AIMessage(content=guard.get("message") or "Sorry, I can't share that answer.")]}


def guardrail_middleware(guard: dict) -> AgentMiddleware:
    return GuardrailMiddleware(guard)
