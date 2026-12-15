# LangGraph practice

Small scripts for learning to build agents in Python with LangGraph and Claude, one idea per level, from
a single agent to multi-agent graphs that loop, pause for you and fan out in parallel.

| File | What it teaches |
|------|-----------------|
| `level1_create_agent.py` | An agent and a tool, with `create_agent` |
| `level2_state_graph.py` | The same loop built by hand: state, nodes, edges, a conditional edge |
| `level3_memory.py` | Remembering a conversation with a checkpointer and a `thread_id` |
| `level4_supervisor.py` | A supervisor that delegates to specialist agents, with streaming |
| `level5_structured_output.py` | Typed answers (Pydantic) instead of free text, from one call and from an agent |
| `level6_review_loop.py` | Your own state, and a write → review → rewrite loop with a limit on tries |
| `level7_human_in_the_loop.py` | Pausing with `interrupt()` to ask you, then resuming with `Command(resume=...)` |
| `level8_parallel_send.py` | Fanning out with `Send` to check several pages at once, then merging the results with a reducer |

## Run

Set your Anthropic API key in your shell (never in a file you commit), then run a level:

```bash
export ANTHROPIC_API_KEY=...
uv run level1_create_agent.py
```

Each file ends with "Try next" ideas. To use another model, change `MODEL` at the top of a file.

## Coming next

- **Level 9: a real tool.** Fetch a web page with `httpx`, with timeouts and a size cap on what goes back to
  the model, in place of Level 8's `fake_fetch`. Its error handling must catch `httpx`'s own errors
  (`httpx.HTTPError`, timeouts), which aren't `ConnectionError`. To decide first: `httpx` is installed only
  because `langchain-core` needs it. Rely on that, or list it in `pyproject.toml`?
- **Level 10: testing graphs without an API key,** with fake models and pytest (not installed yet).
