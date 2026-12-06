import os
from langchain.chat_models import init_chat_model

# Credentials are read from environment variables by each provider package.
# Groq · gpt-oss-120b
groq_gpt_oss_120b_model = init_chat_model("groq:openai/gpt-oss-120b", max_retries=6)

# Groq · gpt-oss-20b
groq_gpt_oss_20b_model = init_chat_model("groq:openai/gpt-oss-20b", max_retries=6)
