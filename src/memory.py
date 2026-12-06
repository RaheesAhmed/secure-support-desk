from langgraph.checkpoint.memory import InMemorySaver
import os

# Conversation / checkpoint memory (in-process). Swap for PostgresSaver in production.
checkpointer = InMemorySaver()

DEFAULT_THREAD_ID = "support"
