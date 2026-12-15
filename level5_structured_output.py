"""Level 5: structured output. The model returns a typed object instead of free text.

Free text is fine for people to read, but code needs fields it can trust: a bool to branch on,
a list to loop over. You describe the shape as a Pydantic model; the field descriptions are
instructions the model reads.

Part A: one model call, with_structured_output.
Part B: an agent that uses tools, then answers in a fixed shape, with create_agent's response_format.

Run: uv run level5_structured_output.py
"""

from typing import Literal

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from pydantic import BaseModel, Field

MODEL = "anthropic:claude-sonnet-5-5"


# --- Part A: pull fields out of messy text -------------------------------------------------------


class Lead(BaseModel):
    name: str = Field(description="The sender's full name")
    email: str | None = Field(default=None, description="Their email address, if they gave one")
    company: str | None = Field(default=None, description="Their company, if they named one")
    wants: str = Field(description="What they're asking for, in one sentence")
    urgency: Literal["low", "medium", "high"] = Field(description="How soon they need it")


# method="json_schema" uses Claude's native structured output. The default, a forced tool call,
# isn't supported on newer Claude models such as claude-sonnet-5-5.
extractor = init_chat_model(MODEL).with_structured_output(Lead, method="json_schema")

EMAIL = """Hi there, I'm Dana Ortiz from Bluefin Bakery. Our website is really slow on phones and
we're launching a new menu on Friday, so we'd love someone to look at it this week.
You can reach me at dana@bluefin.example. Thanks!"""


# --- Part B: an agent with a tool, answering in a fixed shape ------------------------------------


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's 18°C and sunny in {city}."


class LunchAdvice(BaseModel):
    city: str
    temperature_c: float
    conditions: str
    eat_outside: bool = Field(description="True if the weather is good for eating outdoors")


advisor = create_agent(
    model=MODEL,
    tools=[get_weather],
    system_prompt="You advise on whether to eat lunch outside. Check the weather first.",
    response_format=LunchAdvice,
)


if __name__ == "__main__":
    lead = extractor.invoke(f"Extract the lead from this email:\n\n{EMAIL}")
    print("Part A:", lead)
    # It's a real Python object, so code can act on it:
    if lead.urgency == "high":
        print(f"  -> flag {lead.name} for a reply today")

    result = advisor.invoke({"messages": [{"role": "user", "content": "Should I eat outside in Porto today?"}]})
    advice: LunchAdvice = result["structured_response"]
    print("Part B:", advice)
    print("  -> pack a picnic" if advice.eat_outside else "  -> find a table indoors")

# Try next:
# - Add a field `services: list[Literal["speed", "seo", "design", "other"]]` to Lead and see how it fills it.
# - Feed Part A an email with no name in it. What does it do with a required field? Make it optional.
# - Print result["messages"] in Part B to see the tool call that came before the structured answer.
