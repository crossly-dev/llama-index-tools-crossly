<p align="center">
  <a href="https://crossly.net"><img src="https://crossly.net/logo.png" alt="Crossly" height="64"></a>
</p>
<h1 align="center">llama-index-tools-crossly</h1>
<p align="center">LlamaIndex tools for Crossly: let an agent search, crosspost and delist listings, manage inventory, ship orders and answer offers.</p>
<p align="center">
  <a href="https://crossly.net"><img src="https://raw.githubusercontent.com/crossly-dev/.github/main/badges/official-integration.svg" alt="Official Crossly integration" height="28"></a><br>
  <a href="https://pypi.org/project/llama-index-tools-crossly/"><img src="https://img.shields.io/pypi/v/llama-index-tools-crossly" alt="PyPI"></a>
  <a href="https://pypi.org/project/llama-index-tools-crossly/"><img src="https://img.shields.io/pypi/dm/llama-index-tools-crossly" alt="PyPI downloads"></a>
  <a href="https://github.com/crossly-dev/llama-index-tools-crossly/actions/workflows/ci.yml"><img src="https://github.com/crossly-dev/llama-index-tools-crossly/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/crossly-dev/llama-index-tools-crossly/blob/main/LICENSE"><img src="https://img.shields.io/github/license/crossly-dev/llama-index-tools-crossly" alt="License"></a>
</p>
<p align="center">
  <a href="https://crossly.net/docs">Docs</a> ·
  <a href="https://crossly.net/docs/api-ai">Guide</a> ·
  <a href="https://crossly.net/register">Free account</a> ·
  <a href="https://github.com/crossly-dev">All Crossly repos</a>
</p>

## Quick start

### Install

```bash
pip install -U llama-index-tools-crossly
```

Python 3.10 or newer, `llama-index-core` 0.13 or 0.14.

### Credentials

The tools authenticate with a Crossly **Personal Access Token** (it starts with `crossly_pat_`). Create one in
Crossly under **Settings → API & developers → Personal Access Tokens** ([create a free account](https://crossly.net/register)), then set it as
`CROSSLY_API_KEY`:

```bash
export CROSSLY_API_KEY="crossly_pat_..."
```

or pass it in code: `CrosslyToolSpec(api_key="crossly_pat_...")`. The token's scopes limit what the tools can do;
a read-only token is enough for the read-only tool set below.

`CROSSLY_BASE_URL` (default `https://crossly.net/api`), or the `base_url` argument, points the tools at another
server, for example the [Crossly mock API](https://github.com/crossly-dev/crossly-mock) in tests.

### Use it in an agent

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.anthropic import Anthropic
from llama_index.tools.crossly import CrosslyToolSpec

tool_spec = CrosslyToolSpec(include_destructive=False)

agent = FunctionAgent(
    tools=tool_spec.to_tool_list(),
    llm=Anthropic(model="claude-sonnet-4-5"),
    system_prompt="You help a reseller run their Crossly store. Prices are in dollars.",
)


async def main() -> None:
    answer = await agent.run("Which of my eBay listings have been up longest? Drop the oldest one by 10%.")
    print(answer)


asyncio.run(main())
```

Any LLM with tool calling works; install its LlamaIndex package (here `llama-index-llms-anthropic`).

## Overview

LlamaIndex tools for [Crossly](https://crossly.net), the crosslisting platform for resellers. With them an agent
can work a seller's Crossly account: find and price listings, crosspost them to eBay, Poshmark, Mercari, Depop,
Etsy and other marketplaces, delist, keep stock counts right, ship orders, answer offers and read the sales
numbers.

## Tools

| Tool | What it does |
| --- | --- |
| `crossly_search` | Search inventory, listings, orders, sales, customers and offers at once (SKU, order number, URL, title…) |
| `crossly_list_listings` | List listings across marketplaces, filtered by status, marketplace or SKU |
| `crossly_get_listing` | One listing with every marketplace copy, its status, URL and any publish error |
| `crossly_create_draft_listing` | Save an item to inventory as an unlisted draft |
| `crossly_update_listing_price` | Change a price on every marketplace, or only the ones named |
| `crossly_crosspost_listing` | Publish a listing or a draft item to one or more marketplaces |
| `crossly_delist_listing` | **Destructive.** End a listing everywhere, or on the marketplaces named |
| `crossly_list_inventory` | List inventory items with quantities and where each is listed |
| `crossly_adjust_inventory_quantity` | Change available stock by a delta or to a count, with a reason |
| `crossly_list_orders` | List orders with prices, fees, buyer and shipping status |
| `crossly_get_order` | One order with line items, address and tracking |
| `crossly_mark_order_shipped` | Mark an order shipped and upload tracking to the marketplace |
| `crossly_list_offers` | Offers on Crossly Shop listings, or marketplace conversations waiting on a reply |
| `crossly_respond_to_offer` | **Destructive.** Accept, decline or counter an offer |
| `crossly_get_sales_summary` | Sales, units, revenue, fees, net sales and net profit for the last N days |

Every tool returns the API's JSON response as a string. Invalid arguments and API errors (a missing token, an
unknown id, a marketplace that isn't connected) come back as text starting with `Error:`, so the agent can fix
its arguments or tell the user.

**Money.** Every price or cost you pass (`price`, `cost`, `counter_price`) is in decimal dollars, for example
`24.99`, never cents. In responses, a field whose name ends in `Cents` is integer cents;
other price fields are decimal dollars.

### Choosing tools

```python
# Only tools that read data: nothing is listed, repriced, shipped or answered.
CrosslyToolSpec(read_only=True).to_tool_list()

# Everything except the destructive tools (delist, respond to offer).
CrosslyToolSpec(include_destructive=False).to_tool_list()

# A hand-picked set.
CrosslyToolSpec(selected_tools=["crossly_list_orders", "crossly_mark_order_shipped"]).to_tool_list()
```

`CrosslyToolSpec.destructive_functions` names the destructive tools, so you can put them behind a human approval
step.

### Calling a tool directly

Each tool is also a method on the spec, with an async twin prefixed `a`:

```python
spec = CrosslyToolSpec()
print(spec.crossly_list_listings(status="active", platform="ebay", sort_by="days_listed", sort_order="desc", limit=5))
print(await spec.acrossly_get_sales_summary(days=7))
```

### Prefer MCP?

Crossly also runs a hosted MCP server with the full API at `https://crossly.net/mcp`
([crossly-mcp](https://github.com/crossly-dev/crossly-mcp)). Use it with `llama-index-tools-mcp` when you want
every endpoint rather than this focused tool set.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . --group test
ruff check .
pytest tests          # mocked HTTP, no live calls
```

## Links

- Crossly docs: https://crossly.net/docs
- Crossly API quickstart: https://crossly.net/docs/api-quickstart
- Python SDK: https://github.com/crossly-dev/crossly-python
- LangChain tools: https://github.com/crossly-dev/langchain-crossly
- CrewAI tools: https://github.com/crossly-dev/crewai-crossly
- Issues: https://github.com/crossly-dev/llama-index-tools-crossly/issues

MIT licensed.

---

<p align="center">
  <a href="https://crossly.net"><img src="https://raw.githubusercontent.com/crossly-dev/.github/main/badges/crossly.svg" alt="Crossly"></a>
</p>
<p align="center">
  <b>Crossly</b>: list once, sell everywhere.<br>
  <a href="https://crossly.net">Website</a> · <a href="https://crossly.net/docs">API docs</a> · <a href="https://github.com/crossly-dev/crossly-sdk">SDK</a> · <a href="https://github.com/crossly-dev/crossly-cli">CLI</a> · <a href="https://github.com/crossly-dev/crossly-mcp">MCP</a> · <a href="https://github.com/crossly-dev">All repos</a>
</p>
