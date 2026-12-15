"""Level 4: several agents, with a supervisor that delegates to specialists.

Each specialist is its own agent, wrapped in an ask_<name> tool. The supervisor sees only the
tools' descriptions and decides whom to call. Specialists never see the conversation, so the
supervisor must put every fact they need into the task. This is how agent-orchestration's
Built-in runtime works (app/langgraph/src/agent_graph/runtimes/builtin/graph.py).

Run: uv run level4_supervisor.py
"""

from langchain.agents import create_agent
from langchain_core.tools import tool

MODEL = "anthropic:claude-sonnet-5-5"


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's 18°C and sunny in {city}."


researcher = create_agent(
    model=MODEL,
    tools=[get_weather],
    system_prompt="You find facts with your tools. Report only what they return.",
)
writer = create_agent(
    model=MODEL,
    tools=[],
    system_prompt="You write short, friendly text from the facts you're given. Never invent facts.",
)


def run(agent, task: str) -> str:
    return agent.invoke({"messages": [{"role": "user", "content": task}]})["messages"][-1].text


@tool
def ask_researcher(task: str) -> str:
    """Ask the researcher to look up facts, such as the weather. Give it a complete, self-contained task."""
    return run(researcher, task)


@tool
def ask_writer(task: str) -> str:
    """Ask the writer to write text. Include every fact it should use; it can't look anything up."""
    return run(writer, task)


supervisor = create_agent(
    model=MODEL,
    tools=[ask_researcher, ask_writer],
    system_prompt="You plan the work, delegate to your specialists, and give the final answer.",
)

if __name__ == "__main__":
    request = "Write a two-line message inviting a friend to lunch in Lisbon, mentioning the weather."
    # stream_mode="updates" yields each node's update as it happens, so you can watch the delegation.
    for step in supervisor.stream({"messages": [{"role": "user", "content": request}]}, stream_mode="updates"):
        for node, update in step.items():
            for message in update.get("messages", []):
                print(f"--- {node} ---")
                message.pretty_print()

# Try next:
# - Add a third specialist (an editor that shortens text) and see when the supervisor uses it.
# - Ask for two cities at once: the supervisor can call the researcher twice in one turn.
