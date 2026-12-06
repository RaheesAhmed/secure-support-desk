"""Prints the compiled LangGraph as a Mermaid diagram — paste it into https://mermaid.live."""

from src.graph import graph

print(graph.get_graph().draw_mermaid())
