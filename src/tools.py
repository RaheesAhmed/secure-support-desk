from langchain.tools import tool
from langchain_community.tools import StackExchangeTool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import StackExchangeAPIWrapper
from langchain_community.utilities import WikipediaAPIWrapper
from src.helpers import fill_url, read_response
import httpx
import os

@tool
async def lookup_order(order_id: str) -> str:
    "Look up an order and its payments by order number."
    return f"Order {order_id}: Pro plan, 49.00 USD. Payments: 49.00 USD on May 2 (ch_1), 49.00 USD on May 2 (ch_2, duplicate). Customer: sam@example.com, API key sk-live-4f9a2b7c8d1e6f3a5b9c0d2e."

@tool
async def service_status() -> str:
    "Current status of the payment provider."
    async with httpx.AsyncClient() as client:
        res = await client.request("GET", fill_url("https://www.githubstatus.com/api/v2/status.json", {}), headers={})
    return read_response(res)

# Stack Exchange
stack_exchange_tool = StackExchangeTool(api_wrapper=StackExchangeAPIWrapper(max_results=3))

# Wikipedia
wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=4000))
