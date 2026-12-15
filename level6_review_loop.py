"""Level 6: a pipeline with your own state and a review loop.

Instead of the message list, the state is a TypedDict with the fields this job needs. A writer
drafts, a reviewer checks the draft against rules (with structured output, from Level 5), and a
conditional edge sends it back for another try, up to MAX_ATTEMPTS.

    START -> write -> review --(approved, or out of tries)--> END
               ^         |
               +---------+ (not approved: try again with the feedback)

This is the shape of agent-orchestration's card pipelines: do the work, adversarial review, fix.
Run: uv run level6_review_loop.py
"""

from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

MODEL = "anthropic:claude-sonnet-5-5"
MAX_ATTEMPTS = 3

RULES = """- At most 50 words.
- Names one concrete benefit to the customer.
- No exclamation marks.
- No words like "revolutionary", "game-changing" or "best-in-class"."""


class State(TypedDict, total=False):
    # total=False: a node returns only the fields it changes, and the rest stay as they were.
    topic: str
    draft: str
    feedback: str
    attempts: int
    approved: bool


class Review(BaseModel):
    approved: bool = Field(description="True only if the draft follows every rule")
    feedback: str = Field(description="Exactly what to fix, rule by rule. Empty if approved.")


writer = init_chat_model(MODEL)
reviewer = init_chat_model(MODEL).with_structured_output(Review, method="json_schema")  # see Level 5


def write(state: State) -> State:
    prompt = f"Write a short product blurb about: {state['topic']}\n\nRules:\n{RULES}\n\nReply with the blurb only."
    if state.get("feedback"):
        prompt += f"\n\nYour last draft:\n{state['draft']}\n\nA reviewer asked for these fixes:\n{state['feedback']}"
    draft = writer.invoke(prompt).text
    return {"draft": draft, "attempts": state.get("attempts", 0) + 1}


def review(state: State) -> State:
    # A strict, separate reviewer: it sees only the rules and the draft, not how the writer got there.
    verdict = reviewer.invoke(
        f"You are a strict editor. Check this blurb against every rule.\n\nRules:\n{RULES}\n\nBlurb:\n{state['draft']}"
    )
    return {"approved": verdict.approved, "feedback": verdict.feedback}


def after_review(state: State) -> str:
    if state["approved"] or state["attempts"] >= MAX_ATTEMPTS:
        return END
    return "write"


builder = StateGraph(State)
builder.add_node("write", write)
builder.add_node("review", review)
builder.add_edge(START, "write")
builder.add_edge("write", "review")
builder.add_conditional_edges("review", after_review, ["write", END])
graph = builder.compile()


if __name__ == "__main__":
    inputs: State = {"topic": "a website speed check for small bakeries"}
    # Stream each node's update, so you can watch every draft and verdict go by.
    for step in graph.stream(inputs, stream_mode="updates"):
        for node, update in step.items():
            print(f"--- {node} ---")
            for key, value in update.items():
                print(f"{key}: {value}")
            print()

    final = graph.invoke(inputs)
    status = "approved" if final["approved"] else f"not approved after {MAX_ATTEMPTS} tries"
    print(f"Final ({status}, {final['attempts']} attempt(s)):\n{final['draft']}")

# Try next:
# - The word limit is something code can check for certain. Add a `check` node in plain Python that counts
#   words before the model reviewer runs, and send the draft straight back if it's too long.
# - Give the reviewer a different, cheaper model, e.g. "anthropic:claude-haiku-5-5". Does it miss more?
# - The block above runs the whole pipeline twice (stream, then invoke). Keep the last update from the
#   stream instead, so it only runs once.
