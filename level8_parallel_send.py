"""Level 8: parallel fan-out with Send. Check several pages at once, then merge the results.

In the graphs you built by hand so far, each node ran once per step, on the one shared state. Send
lets a conditional edge start the same node many times at once, each copy with its own small input.
(You've used it already without seeing it: when the model in Levels 1, 4 and 5 made several tool
calls at once, create_agent sent one Send per call, and that's how they ran in parallel.)

                       +--> check_page(url 1) --+
    START --(Send x N)-+--> check_page(url 2) --+--> report -> END
                       +--> check_page(url 3) --+

The copies run in parallel, and `report` runs once, after every copy has finished. This shape is
called map-reduce: check_page maps over the URLs, report reduces the results to one answer.

Two pieces make it work:
- Send("check_page", {"url": ...}) hands each copy its own input instead of the graph's state.
  The number of copies is decided at run time, from the data, not when you build the graph.
- A reducer on `results`. In Level 2, MessagesState appended new messages instead of replacing
  the list; that was a reducer too. Here several copies write `results` in the same step, and
  without a reducer LangGraph can't know whose value to keep, so it raises an error instead.

Run: uv run level8_parallel_send.py
"""

import operator
import time
from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

MODEL = "anthropic:claude-sonnet-5-5"

# Stand-in pages, so this level is only about the graph. Level 9 fetches real ones.
FAKE_PAGES = {
    "https://bluefin.example": "Bluefin Bakery. Sourdough, croissants and custom cakes. Open 7am-3pm, closed Mondays.",
    "https://bluefin.example/menu": "Menu: country sourdough $9, almond croissant $4.50, seasonal fruit tart $6.",
    "https://bluefin.example/contact": "Find us at 12 Harbor Street. Call 555-0142 or email hello@bluefin.example.",
}


class State(TypedDict, total=False):
    urls: list[str]
    # Each copy returns {"results": [its one result]}, and operator.add joins the lists together.
    results: Annotated[list[dict], operator.add]
    report: str


class PageInput(TypedDict):
    # What one copy of check_page receives: just its URL, not the whole State.
    url: str


llm = init_chat_model(MODEL)


def fake_fetch(url: str) -> str:
    time.sleep(1)  # a slow network, so you can see the copies overlap: 4 fetches take ~1s together, not ~4s
    if url not in FAKE_PAGES:
        raise ConnectionError(f"could not reach {url}")
    return FAKE_PAGES[url]


def fan_out(state: State) -> list[Send]:
    return [Send("check_page", {"url": url}) for url in state["urls"]]


def check_page(page: PageInput) -> State:
    # If one copy raised, the whole step would fail and the good pages would be lost with it. So any
    # failure comes back as data, from the fetch or from the model (a rate limit that outlasts the
    # client's retries, say), and report decides what to say about it.
    try:
        text = fake_fetch(page["url"])
        summary = llm.invoke(f"Summarize this web page in one sentence:\n\n{text}").text
    except Exception as error:
        return {"results": [{"url": page["url"], "ok": False, "error": f"{type(error).__name__}: {error}"}]}
    return {"results": [{"url": page["url"], "ok": True, "summary": summary}]}


def report(state: State) -> State:
    # Copies finish in any order. In practice LangGraph merges their writes in the order they were
    # sent, but each result carries its own URL, so nothing here depends on that.
    notes = "\n".join(
        f"- {r['url']}: {r['summary']}" if r["ok"] else f"- {r['url']}: FAILED ({r['error']})"
        for r in state["results"]
    )
    prompt = (
        "These are notes on each page of a small business's website. Write a short report: "
        "what the business is, the key facts a customer needs, and which pages failed to load.\n\n"
        f"{notes}"
    )
    return {"report": llm.invoke(prompt).text}


builder = StateGraph(State)
builder.add_node("check_page", check_page)
builder.add_node("report", report)
# The list tells LangGraph which nodes fan_out may send to, so it can draw the graph.
builder.add_conditional_edges(START, fan_out, ["check_page"])
builder.add_edge("check_page", "report")
builder.add_edge("report", END)
graph = builder.compile()


if __name__ == "__main__":
    urls = [*FAKE_PAGES, "https://bluefin.example/blog"]  # the last one isn't in FAKE_PAGES, so it fails

    # max_concurrency caps how many copies run at once. Without it, invoke() runs as many as Python's
    # default thread pool allows (up to 32). Set it to be polite to the servers you fetch from and to
    # stay under your API rate limit.
    config = {"max_concurrency": 4}

    started = time.perf_counter()
    # stream_mode="values" yields the whole state after each step. That lets us time the fan-out
    # step on its own, before the report's model call adds its time.
    for state in graph.stream({"urls": urls}, config, stream_mode="values"):
        if state.get("results") and "report" not in state:
            print(f"Checked {len(state['results'])} pages in {time.perf_counter() - started:.1f}s")
        final = state
    print(f"Wrote the report: {time.perf_counter() - started:.1f}s in all\n")

    for result in final["results"]:
        print(f"{'ok ' if result['ok'] else 'ERR'} {result['url']}")
    print(f"\n--- Report ---\n{final['report']}")

# Try next:
# - Set max_concurrency to 1 and compare the "Checked" time: the same graph, one page at a time.
# - Change `results` to a plain `list[dict]` (no reducer) and run it. Read the InvalidUpdateError: that's
#   the conflict a reducer settles. (It comes after the summaries, so those model calls are still billed.)
# - Give each result a typed check: a PageCheck model with has_prices and has_contact_info, from
#   with_structured_output(PageCheck, method="json_schema") as in Level 5, stored as result["check"].
#   Then have report list the pages missing either.
