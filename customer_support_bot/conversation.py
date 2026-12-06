"""Helpers for driving a conversation with a graph, shared by the CLI and the web UI."""

import uuid

from langchain_core.messages import ToolMessage

DEFAULT_PASSENGER = "3442 587242"


def new_config(passenger_id: str = DEFAULT_PASSENGER) -> dict:
    return {
        "configurable": {
            # The passenger_id is used in our flight tools to
            # fetch the user's flight information
            "passenger_id": passenger_id,
            # Checkpoints are accessed by thread_id
            "thread_id": str(uuid.uuid4()),
        }
    }


def pending_tool_calls(graph, config: dict) -> list[dict]:
    """Tool calls waiting for approval, or [] if the graph isn't interrupted."""
    snapshot = graph.get_state(config)
    if not snapshot.next:
        return []
    return snapshot.values["messages"][-1].tool_calls


def denial_input(tool_calls: list[dict], reason: str) -> dict:
    """Graph input that refuses the pending tool calls.

    Satisfies the tool invocation by providing instructions on the requested
    changes / change of mind. Fixed: answers every pending tool call, not only the first one.
    """
    return {
        "messages": [
            ToolMessage(
                tool_call_id=tc["id"],
                content=f"API call denied by user. Reasoning: '{reason}'. Continue assisting, accounting for the user's input.",
            )
            for tc in tool_calls
        ]
    }
