# LangChain Documentation Helper

A RAG assistant that answers questions about the LangChain Python docs, with citations.

1. **Ingestion** (`ingestion.py`) — finds every Python docs page, extracts the content with Tavily, splits it into chunks, embeds them, and stores them in Pinecone.
2. **Retrieval agent** (`backend/core.py`) — a LangChain agent with one tool, `retrieve_context`, that searches Pinecone and answers with source URLs.
3. **Chat UI** (`main.py`) — a Streamlit chat app on top of `run_llm`, with a collapsible source list under each answer.

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
source .venv/bin/activate
```

Create `.env`:

```
OPENAI_API_KEY=...
TAVILY_API_KEY=...
PINECONE_API_KEY=...
LANGSMITH_API_KEY=...        # optional, for tracing
LANGSMITH_TRACING_V2=true    # optional
LANGSMITH_PROJECT=...        # optional
```

## Usage

```bash
python create_index.py   # one time: creates the Pinecone index "langchain-docs" (1536 dims, cosine, aws/us-east-1)
python ingestion.py      # crawl, chunk, embed, upsert
python -m backend.core   # ask a sample question ("what are deep agents?")
streamlit run main.py    # chat UI
```

From code:

```python
from backend.core import run_llm

result = run_llm("How do I create an agent?")
result["answer"]   # model answer with cited sources
result["context"]  # retrieved Documents (metadata["source"] = page URL)
```

## How ingestion works

| Step | What it does |
|---|---|
| URL discovery | Reads `https://docs.langchain.com/llms.txt`, follows the "Build / Python" index, keeps the `/oss/python/` `.md` pages. No crawling needed. |
| Extraction | Sends URLs to `TavilyExtract` in batches of 20. Batches run concurrently with `asyncio.gather(return_exceptions=True)`, so one failed batch does not stop the others. Empty pages are skipped. |
| Chunking | `RecursiveCharacterTextSplitter`, 4000 characters, 200 overlap. The `source` URL stays in metadata for citations. |
| Indexing | `text-embedding-3-small` → Pinecone, in batches of 500, **sequentially** (parallel batches only hit OpenAI's tokens-per-minute limit and return 429s). The embedding client retries up to 10 times. |

Design notes:

- **Idempotent re-runs.** Each chunk ID is `sha256(source + content)`, so running ingestion again overwrites existing vectors instead of making duplicates.
- **SSL fix.** `SSL_CERT_FILE` is set to the `certifi` bundle *before* `langchain_tavily` is imported. aiohttp builds its SSL context at import time, so setting it later has no effect.
- **Tavily errors.** `langchain_tavily` returns `{"error": ...}` instead of raising. `extract_batch` raises it, so the batch is logged as failed.
- `Chroma` (local store) is imported as an alternative to Pinecone; switch the commented `vectorstore` line in `ingestion.py` to use it.

## How the agent works

- `retrieve_context` uses `response_format="content_and_artifact"`. The model gets the serialized text (source + content). The raw `Document` objects travel as the `ToolMessage` artifact.
- `run_llm` builds the agent with `create_agent` (LangGraph under the hood), invokes it, and returns the last message as `answer` and all tool artifacts as `context`.
- The system prompt tells the model to cite sources and to say so when the docs do not contain the answer.

## How the UI works

- Chat history lives in `st.session_state.messages`. Streamlit reruns the whole script on every interaction, and the history is re-rendered from that list. Stored answers are not regenerated.
- Each new question calls `run_llm(prompt)`. Source URLs come from `metadata["source"]` of the returned Documents and show in a "Sources" expander.
- **No conversation memory.** Only the current question goes to the agent, so follow-ups like "tell me more" have no context.
- "Clear chat" in the sidebar resets the history.

## Files

```
ingestion.py                  # ingestion pipeline
create_index.py               # one-time Pinecone index setup
backend/core.py               # retrieval tool + agent (run_llm)
main.py                       # Streamlit chat UI
logger.py                     # colored console logging
Tavily*Tutorial.ipynb         # Tavily Extract / Map / Crawl demos
```
