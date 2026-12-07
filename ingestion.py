import asyncio
import hashlib
import os
import re
from typing import Any, Dict, List

import certifi

# Must run BEFORE langchain_tavily is imported: aiohttp builds its SSL context
# at import time, so setting this later has no effect on Tavily's async calls.
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma ##for local vector storage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore #for cloud vector storage
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=True,
    chunk_size=50, #here chunk size is the batch size for processing documents through the embedding model api
    retry_min_seconds=10, #minimum time to wait before retrying a failed API request
    max_retries=10, #default is 2; 429s on the TPM limit need more room to back off
)
# vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)
tavily_extract = TavilyExtract() #extract content from the URLs
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000) #discover URLs on the website
tavily_crawl = TavilyCrawl() #crawl the website and extract content from the pages

LLMS_TXT = "https://docs.langchain.com/llms.txt"

# ============================================================
# STEP 1: Discover all LangChain Python documentation URLs
# ============================================================

def get_documentation_urls() -> List[str]:
    """Find every LangChain Python docs page through the site's llms.txt."""

    # llms.txt is a documentation index that contains links
    # to different sections of the LangChain documentation.
    # .text extracts the response body as a Python string.
    llms_txt = requests.get(LLMS_TXT, timeout=30).text

    # Split the text into individual lines.
    # next() returns the first line containing "Build / Python".
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line)

    # Extract the .txt URL from the matching line using regex.
    # re.search() finds the first match.
    # group(1) returns only the captured URL, excluding parentheses.
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)

    # Send another HTTP request to the extracted URL.
    # This index contains links to individual documentation pages.
    index = requests.get(python_index, timeout=30).text

    # re.findall() extracts ALL matching .md URLs into a list.
    # Unlike re.search(), it returns all matches, not just the first.
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)

    # Keep only URLs belonging to the Python documentation.
    # At this stage, we have URLs, NOT the actual website content.
    return [url for url in urls if "/oss/python/" in url]


# ============================================================
# STEP 2: Divide URLs into batches for TavilyExtract
# ============================================================

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""

    # Instead of sending every URL in a separate API request,
    # group multiple URLs together and send one request per batch.
    #
    # range(0, len(urls), chunk_size) generates starting indices.
    # For 53 URLs with chunk_size=20:
    # Starting indices: 0, 20, 40
    # Slices: urls[0:20], urls[20:40], urls[40:60]
    #
    # Python slicing automatically handles the smaller final batch.
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]

# Example output: List[List[str]]
# [
#     ["url1", "url2", ..., "url20"],
#     ["url21", ..., "url40"],
#     ["url41", ..., "url53"]
# ]


# ============================================================
# STEP 3: Extract website content from ONE batch of URLs
# ============================================================

# async def defines a coroutine function.
#
# Calling a regular function immediately executes its body.
# Calling an async function creates a coroutine object instead.
# Its body does not execute merely because we called it.
#
# A coroutine can be executed using:
#   1. asyncio.run() from synchronous code
#   2. await inside another async function
#   3. Scheduling it using asyncio.gather() or create_task()
#
# Async programming is useful here because API requests involve
# waiting for external servers rather than continuous computation.

async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract."""

    log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")

    # invoke()  -> synchronous (blocking invocation)
    # ainvoke() -> asynchronous invocation
    #
    # await waits for the Tavily API response before continuing
    # THIS coroutine.
    #
    # While waiting for the response, this coroutine can suspend,
    # allowing the event loop to execute other scheduled coroutines.
    #
    # Once the response is available, execution resumes here.
    response = await tavily_extract.ainvoke(input={"urls": urls})

    # langchain_tavily returns {"error": ...} instead of raising.
    # Raise it so gather() records this batch as failed.
    if "error" in response:
        raise RuntimeError(response["error"])

    # Tavily returns a dictionary containing extracted pages
    # and other information, such as failed_results.
    #
    # Extract only the "results" list.
    # If the key does not exist, return an empty list instead
    # of raising a KeyError.
    results = response.get("results", [])

    log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")

    # Return the extracted content of ONE batch.
    #
    # Example return value: List[Dict[str, Any]]
    # [
    #     {"url": "url1", "raw_content": "Content A"},
    #     {"url": "url2", "raw_content": "Content B"}
    # ]
    return results


# ============================================================
# STEP 4: Execute ALL extraction batches concurrently
# ============================================================

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""

    log_header("DOCUMENT EXTRACTION PHASE")

    # Create one coroutine object for each batch of URLs.
    # enumerate() provides both the index and the batch itself.
    # i + 1 makes batch numbering start from 1 instead of 0.
    #
    # Equivalent to:
    # tasks = [
    #     extract_batch(batch1, 1),
    #     extract_batch(batch2, 2),
    #     extract_batch(batch3, 3)
    # ]
    #
    # IMPORTANT: These are coroutine objects, not API responses.
    # No extraction requests have started executing yet.
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]

    # *tasks unpacks the list into individual positional arguments.
    #
    # asyncio.gather(*tasks) is equivalent to:
    # asyncio.gather(tasks[0], tasks[1], tasks[2], ...)
    #
    # gather() schedules all these coroutines concurrently.
    # While one coroutine waits for its Tavily response,
    # the event loop can execute another coroutine.
    #
    # await ensures async_extract() waits until all gathered
    # coroutines have finished before proceeding.
    #
    # return_exceptions=True:
    # If a batch fails, its exception is stored in the results list
    # instead of being raised by gather().
    # This allows us to retain the other successful batch results.
    #
    # Results are returned in the original input order,
    # regardless of which batch finishes first.
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Example structure of results:
    # [
    #     [dict1, dict2, ...],       # Batch 1: successful
    #     TimeoutError(...),        # Batch 2: failed
    #     [dict41, dict42, ...]     # Batch 3: successful
    # ]
    #
    # Each successful batch contains a list of page dictionaries.
    # We now need to flatten these nested lists and convert
    # the dictionaries into LangChain Document objects.

    all_docs = []

    # OUTER LOOP: Iterate through the results of each batch.
    # start=1 makes batch numbering begin at 1.
    for batch_num, batch_results in enumerate(results, start=1):

        # Check whether the current batch returned an exception
        # instead of a list of extracted pages.
        #
        # isinstance(object, class) checks whether an object
        # belongs to that class or one of its subclasses.
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed - {batch_results}")

            # Skip the entire failed batch and move to the next batch.
            continue

        # INNER LOOP: Iterate through individual extracted pages
        # within the current successful batch.
        # Each result is a dictionary representing one website page.
        for result in batch_results:

            # Check whether the extracted content is missing or empty.
            # None and empty strings evaluate to False in Python.
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")

                # Skip only this individual page, NOT the entire batch.
                continue

            # Convert the Tavily dictionary into a LangChain Document.
            #
            # page_content -> actual text extracted from the website.
            # metadata     -> additional information about the text.
            #
            # Preserve the source URL so that our future RAG system
            # can identify where retrieved information came from
            # and provide citations.
            #
            # append() adds each Document to a single flat list,
            # regardless of which batch it originally belonged to.
            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]},
                )
            )

    log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")

    # Return a flat list of LangChain Document objects containing
    # all successfully extracted website pages.
    #
    # List[Document]
    # [
    #     Document(page_content="Content A", metadata={...}),
    #     Document(page_content="Content B", metadata={...}),
    #     ...
    # ]
    #
    # These documents are ready for text splitting, embedding,
    # and storage in the Pinecone vector database.
    return all_docs   


async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Sequential, not concurrent: the bottleneck is OpenAI's tokens-per-minute
    # limit, so parallel batches only trigger 429s. Any failure (after the
    # embedding client's retries) raises and stops the pipeline.
    for batch_num, batch in enumerate(batches, start=1):
        # Deterministic IDs: re-running upserts (overwrites) instead of duplicating.
        ids = [
            hashlib.sha256(f"{d.metadata['source']}\n{d.page_content}".encode()).hexdigest()
            for d in batch
        ]
        await asyncio.to_thread(vectorstore.add_documents, batch, ids=ids)
        log_success(
            f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
        )


async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(f"📄 llms.txt: Reading the documentation index from {LLMS_TXT}", Colors.PURPLE)
    urls = get_documentation_urls()
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20)
    all_docs = await async_extract(url_batches)

    # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200) # each chunk has 4000 characters/tokens with 200 characters/tokens of overlap
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=500) #500 here is the number of documents(each document is a chunk) to process in each batch

    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())