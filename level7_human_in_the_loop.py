"""Level 7: human in the loop. The graph pauses to ask you, then carries on with your answer.

interrupt(value) stops the graph and hands `value` to whoever called it. The checkpointer saves the
state, so the run can wait as long as it needs: seconds here, days in a real app. To continue, call
the graph again with Command(resume=answer) and the same thread_id; interrupt() then returns the answer.

    START -> write -> ask_human --("yes")--> send -> END
               ^          |
               +----------+ (anything else: rewrite with your changes)

This is how agent-orchestration's runs pause in the Inbox for you and continue when you answer.

One rule to remember: on resume, the node that called interrupt() runs again FROM ITS START.
So don't do anything before interrupt() in that node that mustn't happen twice (sending email,
charging money). Put such work in its own node, after the approval, like `send` here.

Run: uv run level7_human_in_the_loop.py
"""

from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

MODEL = "anthropic:claude-sonnet-5-5"


class State(TypedDict, total=False):
    request: str
    draft: str
    answer: str
    sent: bool


writer = init_chat_model(MODEL)


def write(state: State) -> State:
    prompt = f"Write a short, polite email for this request. Reply with the email only.\n\nRequest: {state['request']}"
    if state.get("answer"):
        prompt += f"\n\nYour last draft:\n{state['draft']}\n\nThe person asked for these changes:\n{state['answer']}"
    return {"draft": writer.invoke(prompt).text}


def ask_human(state: State) -> State:
    answer = interrupt({"draft": state["draft"], "question": "Send it? Type 'yes', or say what to change."})
    return {"answer": answer}


def after_answer(state: State) -> str:
    return "send" if state["answer"].strip().lower() in ("yes", "y") else "write"


def send(state: State) -> State:
    print("\n(Pretending to send the email. A real app would call an email API here.)")
    return {"sent": True}


builder = StateGraph(State)
builder.add_node("write", write)
builder.add_node("ask_human", ask_human)
builder.add_node("send", send)
builder.add_edge(START, "write")
builder.add_edge("write", "ask_human")
builder.add_conditional_edges("ask_human", after_answer, ["send", "write"])
builder.add_edge("send", END)
# interrupt() needs a checkpointer: the paused state has to be saved somewhere.
graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "email-1"}}
    result = graph.invoke({"request": "Ask Dana at Bluefin Bakery to move Thursday's call to Friday at 10am."}, config)

    # While the graph is paused, the result carries the interrupt's value under "__interrupt__".
    while "__interrupt__" in result:
        pending = result["__interrupt__"][0].value
        print(f"\n--- Draft ---\n{pending['draft']}\n")
        print("Paused before:", graph.get_state(config).next)
        answer = input(f"{pending['question']}\n> ")
        result = graph.invoke(Command(resume=answer), config)

    print("Sent." if result.get("sent") else "Not sent.")

# Try next:
# - Add a "no" answer that ends the run without sending (a third route from ask_human to END).
# - Stop the program while it's waiting, and notice the draft is lost: InMemorySaver lives in memory.
#   A database checkpointer (langgraph-checkpoint-sqlite or -postgres) would let you resume in a new run.
# - Put the interrupt inside a tool instead, so an agent from Level 1 can ask you a question mid-task.
