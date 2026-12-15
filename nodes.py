from dotenv import load_dotenv
from langgraph.graph import MessagesState

# tool node is basically a wrapper around the tools that allows them to be used in the graph
from langgraph.prebuilt import ToolNode

from react import llm, tools  # import the LLM and tools defined in the react module

load_dotenv()


SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
"""
# When LangGraph inspects this annotation, it understands that updates to documents should be processed using operator.add.
# MessagesState has its reducer defined to handle updates to the messages list using operator.add.
# we can also define custom reducers for other types of state updates if needed.
# This ensures that the state updates are handled correctly within the graph execution.


def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning node.
    """
    response = llm.invoke(
        [{"role": "system", "content": SYSTEM_MESSAGE}, *state["messages"]]
    )  # state is a dictionary containing the current messages as key "messages" in the conversation
    return {"messages": [response]}


tool_node = ToolNode(
    tools
)  # create a tool node that wraps the tools for use in the graph,
# tool_node is also a function that can be called with the current state to execute the tools

# if we were to create manual tool node it would look like this:
# from langchain_core.messages import ToolMessage


# tools_dict = {
#     t.name: t
#     for t in tools
# }
# def manual_tool_node(state: MessagesState):
#     tool_calls = state["messages"][-1].tool_calls
#     for tool_call in tool_calls:
#         tool = tools_dict[tool_call.name]
#         result = tool.run(tool_call.args)
#         state["messages"].append(ToolMessage(content=result))
#     return {"messages": state["messages"]}
# This manual approach demonstrates how to create a tool node without using the prebuilt ToolNode class.
# It shows the underlying mechanism of how tools are invoked and how their results are added to the state.
