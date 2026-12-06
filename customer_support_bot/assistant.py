"""Building blocks shared by every graph: the LLM, the assistant node and tool nodes."""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.prebuilt import ToolNode

from .tools import fetch_user_flight_information
from .tools.common import passenger_id

DEFAULT_MODEL = "claude-sonnet-5-5"


def make_llm(model: str = DEFAULT_MODEL) -> ChatAnthropic:
    # Fixed: claude-3-sonnet-20240229 is retired, and the API now rejects
    # sampling parameters such as temperature, so none are sent.
    return ChatAnthropic(model=model, max_tokens=16000)


def has_output(result) -> bool:
    """Whether the model returned a tool call or some visible text.

    Fixed: the notebook only looked at content[0]. Current models usually start
    with a thinking block, so a normal text reply looked empty and was re-prompted forever.
    """
    if result.tool_calls:
        return True
    if isinstance(result.content, str):
        return bool(result.content.strip())
    return any(
        isinstance(block, dict)
        and block.get("type") == "text"
        and block.get("text", "").strip()
        for block in result.content
    )


class Assistant:
    def __init__(self, runnable: Runnable, inject_passenger_id: bool = False):
        self.runnable = runnable
        # Part 1 has no fetch_user_info node, so the passenger ID goes into the prompt
        self.inject_passenger_id = inject_passenger_id

    def __call__(self, state: dict, config: RunnableConfig):
        if self.inject_passenger_id:
            state = {**state, "user_info": passenger_id(config)}
        for _ in range(3):
            result = self.runnable.invoke(state)
            # If the LLM happens to return an empty response, we will re-prompt it
            # for an actual response.
            if has_output(result):
                break
            messages = state["messages"] + [("user", "Respond with a real output.")]
            state = {**state, "messages": messages}
        return {"messages": result}


def fetch_user_info(state: dict):
    """Graph node that loads the user's flights into the state before the assistant runs."""
    return {"user_info": fetch_user_flight_information.invoke({})}


def handle_tool_error(state) -> dict:
    error = state.get("error")
    tool_calls = state["messages"][-1].tool_calls
    return {
        "messages": [
            ToolMessage(
                content=f"Error: {repr(error)}\n please fix your mistakes.",
                tool_call_id=tc["id"],
            )
            for tc in tool_calls
        ]
    }


def create_tool_node_with_fallback(tools: list) -> dict:
    return ToolNode(tools).with_fallbacks(
        [RunnableLambda(handle_tool_error)], exception_key="error"
    )
