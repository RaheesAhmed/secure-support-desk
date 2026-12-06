import os

import pytest

# Placeholder keys so the graph can be built without real credentials.
for name in ["GROQ_API_KEY"]:
    os.environ.setdefault(name, "test-placeholder")

def test_builds_the_graph_with_every_step():
    from src.graph import graph

    names = set(graph.get_graph().nodes)
    for expected in ["input","screen_input","rejected","route_ticket","billing_agent","tech_agent","refund_needed","manager_approval","resolved","refund_declined","answered"]:
        assert expected in names

@pytest.mark.skipif(not os.environ.get("RUN_E2E"), reason="set RUN_E2E=1 to call the real models")
async def test_answers_the_sample_input():
    from src.graph import graph
    from src.helpers import last_text

    result = await graph.ainvoke({"messages": [{"role": "user", "content": "Hi, I was charged twice for order 1042 — my card is 4242 4242 4242 4242. Please refund the duplicate."}]}, {"configurable": {"thread_id": "test"}})
    assert len(last_text(result["messages"][-1:])) > 0
