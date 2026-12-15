"""Level 3: memory between turns.

A checkpointer saves the graph's state after every step, under a thread_id. Calls that share a
thread_id continue the same conversation; a new thread_id starts fresh.

Run: uv run level3_memory.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

MODEL = "anthropic:claude-sonnet-5-5"

# InMemorySaver forgets everything when the program exits. A real app uses a database one,
# such as langgraph-checkpoint-postgres.
agent = create_agent(model=MODEL, tools=[], checkpointer=InMemorySaver())


def ask(text: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    return result["messages"][-1].text


if __name__ == "__main__":
    print("chat-1:", ask("Hi, my name is Sam.", "chat-1"))
    print("chat-1:", ask("What's my name?", "chat-1"))  # remembers
    print("chat-2:", ask("What's my name?", "chat-2"))  # a new thread: doesn't know

# Try next:
# - Turn this into a loop that reads input() so you can chat with it.
# - Print agent.get_state({"configurable": {"thread_id": "chat-1"}}) to see what was saved.
