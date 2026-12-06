from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, PIIMiddleware, ToolCallLimitMiddleware, ToolRetryMiddleware
from pydantic import BaseModel, Field
from src.guardrails import guardrail_middleware
from src import models
from src import tools

class billing_agent_output(BaseModel):
    refund_amount: float = Field(description="Refund in USD, 0 if none")
    summary: str = Field(description="One-line case summary")

# Billing Specialist
billing_agent = create_agent(
    model=models.groq_gpt_oss_120b_model,
    tools=[tools.lookup_order, tools.service_status],
    system_prompt="You resolve billing issues. Look up the order first, explain what happened, and propose a refund amount when it's justified. Never repeat card numbers.",
    middleware=[
        ToolCallLimitMiddleware(run_limit=6),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=true, apply_to_output=true, apply_to_tool_results=true),
        PIIMiddleware("email", strategy="redact", apply_to_input=true, apply_to_output=false, apply_to_tool_results=true),
        guardrail_middleware({
            "name": "Secrets Guardrail",
            "kind": "secrets",
            "check_input": True,
            "check_output": True,
            "action": "redact",
            "message": "Sorry, I can't help with that request.",
        }),
        guardrail_middleware({
            "name": "Hide Charge IDs",
            "kind": "regex",
            "check_input": True,
            "check_output": True,
            "action": "redact",
            "message": "Sorry, I can't help with that request.",
            "patterns": ["ch_\\w+"],
        }),
        guardrail_middleware({
            "name": "Support Policy Judge",
            "kind": "llm",
            "check_input": False,
            "check_output": True,
            "action": "block",
            "message": "Sorry, I can't help with that request.",
            "policy": "Never promise refunds above 100 USD. Never share another customer's data. Stay polite.",
            "model": models.groq_gpt_oss_20b_model,
        }),
        ToolRetryMiddleware(max_retries=2, initial_delay=1.000, backoff_factor=2),
    ],
    response_format=billing_agent_output,
)

# Tech Specialist
tech_agent = create_agent(
    model=models.groq_gpt_oss_120b_model,
    tools=[tools.stack_exchange_tool, tools.wikipedia_tool],
    system_prompt="You are a senior support engineer. Search Stack Exchange and Wikipedia, then give exact steps.",
    middleware=[
        ModelCallLimitMiddleware(run_limit=10, exit_behavior="end"),
    ],
)
