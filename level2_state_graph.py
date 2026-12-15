"""Level 2: the same loop, built by hand with LangGraph.

State: the list of messages. Nodes: Python functions that return updates to the state.
Edges: which node runs next. A conditional edge decides at run time.

    START -> model --(tool calls?)--> tools -> model -> ... --(no tool calls)--> END

Run: uv run level2_state_graph.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

MODEL = "anthropic:claude-sonnet-5-5"


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


tools = [add]
# bind_tools tells the model which tools exist; it doesn't run them. ToolNode does that.
llm = init_chat_model(MODEL).bind_tools(tools)


def call_model(state: MessagesState):
    system = SystemMessage("You are a math helper. Always use the add tool for sums.")
    response = llm.invoke([system, *state["messages"]])
    # MessagesState appends returned messages instead of replacing the list.
    return {"messages": [response]}


def should_continue(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END


builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue, ["tools", END])
builder.add_edge("tools", "model")
graph = builder.compile()

if __name__ == "__main__":
    # Mermaid text: paste it into https://mermaid.live to see the graph as a diagram.
    print(graph.get_graph().draw_mermaid())

    result = graph.invoke({"messages": [{"role": "user", "content": "What is 1234 + 5678 + 91?"}]})
    for message in result["messages"]:
        message.pretty_print()

# Try next:
# - Add a "review" node between the model's final answer and END that checks the answer.
# - Write your own State (a TypedDict) with extra fields, such as a step counter.
