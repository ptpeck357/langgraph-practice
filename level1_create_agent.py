"""Level 1: an agent in a few lines.

create_agent builds the whole loop for you: model -> tool -> model -> ... -> answer.
Run: uv run level1_create_agent.py
"""

from langchain.agents import create_agent
from langchain_core.tools import tool

MODEL = "anthropic:claude-sonnet-5-5"


# The model picks a tool by reading its name, docstring and type hints, so write them carefully.
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's 18°C and sunny in {city}."  # fake data, to start


agent = create_agent(
    model=MODEL,
    tools=[get_weather],
    system_prompt="You are a helpful assistant. Use tools when they help.",
)

if __name__ == "__main__":
    result = agent.invoke({"messages": [{"role": "user", "content": "What's the weather in Lisbon?"}]})
    # Print every message to see the loop: your question, the tool call, the tool's result, the answer.
    for message in result["messages"]:
        message.pretty_print()

# Try next:
# - Ask something that needs no tool ("What's 2 + 2?") and see that it skips the tool.
# - Add a second tool, such as get_time(city), and ask a question that needs both.
