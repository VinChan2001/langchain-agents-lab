# ReAct Agent with Function Calling (LangGraph)

A ReAct-style agent built as a LangGraph `StateGraph`. The LLM decides when to call tools; the graph loops between reasoning and tool execution until the model answers without a tool call.

![flow](flow.png)

## Files

- `react.py` – tools (`TavilySearch`, `triple`) and `gpt-4o-mini` bound to them via `bind_tools`
- `nodes.py` – `agent_reason` node (LLM call with system prompt) and `act` node (`ToolNode`)
- `main.py` – builds the graph: `agent_reason → act → agent_reason` until no tool calls, then `END`; writes `flow.png`

## Run

```bash
uv sync
uv run main.py
```

`.env` needs `OPENAI_API_KEY` and `TAVILY_API_KEY` (optional: `LANGSMITH_API_KEY` for tracing).
