# this is all the reasoning logic which we will use in our graph

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()


@tool
def triple(num: float) -> float:
    """
    param num: a number to triple
    returns: the triple of the input number
    """
    return float(num) * 3


# TavilySearch description is predefined in the library
tools = [
    TavilySearch(max_results=1),
    triple,
]  # TavilySearch is used for web search, triple is a custom tool, both are passed to the LLM for reasoning

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(
    tools
)  # bind the tools to the LLM for reasoning
