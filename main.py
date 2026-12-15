from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END

from nodes import run_agent_reasoning, tool_node

load_dotenv()

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1

# If the message has requested tools, the routing function returns ACT.

# Otherwise, it returns END.
def should_continue(state: MessagesState) -> str:
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT


# MessagesState is simply a predefined state schema provided by LangGraph.

# Conceptually, its definition is:
# class MessagesState(TypedDict):
#     messages: list[Message]

flow = StateGraph(
    MessagesState
)  # Construct a graph whose execution state follows this schema (MessagesState)

flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)

# the dictionary passed to add_conditional_edges defines the possible next states and their corresponding actions
# here {END:END, ACT:ACT} defines that if the action is END, go to the END state, and if the action is ACT, go to the ACT state
# to further understand the if should_continue returns ACT, the graph will transition to the ACT state,
# otherwise it will transition to the END state
# ACT state represents the action to be taken by the agent, such as using a tool
# end state represents the termination of the agent's reasoning process

flow.add_conditional_edges(
    AGENT_REASON, should_continue, {END: END, ACT: ACT} #output of should_continue: END or "act" (ACT) ***
)  # this is the dotted line in the graph representing the conditional edge from AGENT_REASON to ACT

flow.add_edge(ACT, AGENT_REASON)
# this is the solid line in the graph representing the edge from ACT back to AGENT_REASON

app = (
    flow.compile()
)  # compile() checks the graph and turns it into a runnable app with .invoke, .stream and the rest.
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

# where did we pass the initial state to the app.invoke method, which starts the execution of the
# graph from the entry point (AGENT_REASON). In this case, the initial state is passed as a dictionary
# with the key "messages" containing the initial human message.
# LangGraph passes the current state into the function when it schedules the node for execution.
# This allows the agent to access and update the state as it progresses through the graph.

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    res = app.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What is the temperature in Tokyo? List it and then triple it"
                )
            ]
        }
    )
    print(res["messages"][LAST].content)
