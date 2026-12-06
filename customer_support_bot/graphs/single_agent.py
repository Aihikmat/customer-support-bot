"""Parts 1-3 of the tutorial: one assistant with every tool."""

from typing import Annotated

from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import tools_condition
from typing_extensions import TypedDict

from ..assistant import Assistant, create_tool_node_with_fallback, fetch_user_info
from ..prompts import assistant_prompt
from ..tools import SAFE_TOOLS, SENSITIVE_TOOLS, web_search_tools


class Part1State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str


def build_part_1(llm: ChatAnthropic):
    """Zero-shot agent: every tool runs without confirmation."""
    tools = web_search_tools() + SAFE_TOOLS + SENSITIVE_TOOLS
    runnable = assistant_prompt | llm.bind_tools(tools)

    builder = StateGraph(Part1State)
    builder.add_node("assistant", Assistant(runnable, inject_passenger_id=True))
    builder.add_node("tools", create_tool_node_with_fallback(tools))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile(checkpointer=InMemorySaver())


def build_part_2(llm: ChatAnthropic):
    """Pause before every tool call so the user can approve it."""
    tools = web_search_tools() + SAFE_TOOLS + SENSITIVE_TOOLS
    runnable = assistant_prompt | llm.bind_tools(tools)

    builder = StateGraph(State)
    # The fetch_user_info node runs first, so the assistant sees the user's
    # flight information without having to take an action
    builder.add_node("fetch_user_info", fetch_user_info)
    builder.add_edge(START, "fetch_user_info")
    builder.add_node("assistant", Assistant(runnable))
    builder.add_node("tools", create_tool_node_with_fallback(tools))
    builder.add_edge("fetch_user_info", "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile(checkpointer=InMemorySaver(), interrupt_before=["tools"])


def build_part_3(llm: ChatAnthropic):
    """Only pause before tools that change a booking."""
    safe_tools = web_search_tools() + SAFE_TOOLS
    sensitive_tool_names = {t.name for t in SENSITIVE_TOOLS}
    # The router below looks at a single tool call, so parallel calls are turned off.
    # Our LLM doesn't have to know which nodes it has to route to. In its 'mind', it's just invoking functions.
    runnable = assistant_prompt | llm.bind_tools(
        safe_tools + SENSITIVE_TOOLS, parallel_tool_calls=False
    )

    builder = StateGraph(State)
    builder.add_node("fetch_user_info", fetch_user_info)
    builder.add_edge(START, "fetch_user_info")
    builder.add_node("assistant", Assistant(runnable))
    builder.add_node("safe_tools", create_tool_node_with_fallback(safe_tools))
    builder.add_node("sensitive_tools", create_tool_node_with_fallback(SENSITIVE_TOOLS))
    builder.add_edge("fetch_user_info", "assistant")

    def route_tools(state: State):
        next_node = tools_condition(state)
        # If no tools are invoked, return to the user
        if next_node == END:
            return END
        first_tool_call = state["messages"][-1].tool_calls[0]
        if first_tool_call["name"] in sensitive_tool_names:
            return "sensitive_tools"
        return "safe_tools"

    builder.add_conditional_edges(
        "assistant", route_tools, ["safe_tools", "sensitive_tools", END]
    )
    builder.add_edge("safe_tools", "assistant")
    builder.add_edge("sensitive_tools", "assistant")
    return builder.compile(
        checkpointer=InMemorySaver(), interrupt_before=["sensitive_tools"]
    )
