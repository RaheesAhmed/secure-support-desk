```mermaid
graph TD
  %% Secure Support Desk
  input["Input (logic.input)"]
  input --> screen_input
  screen_input["Screen Input (logic.guardrail)"]
  screen_input -->|Pass| route_ticket
  screen_input -->|Blocked| rejected
  rejected["Rejected (logic.output)"]
  route_ticket["Route Ticket (logic.router)"]
  route_ticket -->|billing| billing_agent
  route_ticket -->|technical| tech_agent
  billing_agent["Billing Specialist (agent.toolCalling)"]
  billing_agent --> refund_needed
  tech_agent["Tech Specialist (agent.react)"]
  tech_agent --> answered
  refund_needed["Refund Needed? (logic.ifElse)"]
  refund_needed -->|True| manager_approval
  refund_needed -->|False| resolved
  manager_approval["Manager Approval (logic.approval)"]
  manager_approval -->|Approved| resolved
  manager_approval -->|Rejected| refund_declined
  resolved["Resolved (logic.output)"]
  refund_declined["Refund Declined (logic.output)"]
  answered["Answered (logic.output)"]
```

Open the diagram in [Mermaid Live](https://mermaid.live) or run `uv run python -m src.visualize` to print the graph LangGraph compiled (it includes the internal tool nodes).
