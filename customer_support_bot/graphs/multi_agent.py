"""Part 4 of the tutorial: a primary assistant delegating to specialized assistants."""

from typing import Annotated, Callable, Literal, Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import ToolMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import tools_condition
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

from .. import prompts
from ..assistant import Assistant, create_tool_node_with_fallback, fetch_user_info
from ..tools import (
    book_car_rental,
    book_excursion,
    book_hotel,
    cancel_car_rental,
    cancel_excursion,
    cancel_hotel,
    cancel_ticket,
    lookup_policy,
    search_car_rentals,
    search_flights,
    search_hotels,
    search_trip_recommendations,
    update_car_rental,
    update_excursion,
    update_hotel,
    update_ticket_to_new_flight,
    web_search_tools,
)


def update_dialog_stack(left: list[str], right: Optional[str]) -> list[str]:
    """Push or pop the state."""
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return left + [right]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str
    dialog_state: Annotated[
        list[
            Literal[
                "assistant",
                "update_flight",
                "book_car_rental",
                "book_hotel",
                "book_excursion",
            ]
        ],
        update_dialog_stack,
    ]


class CompleteOrEscalate(BaseModel):
    """A tool to mark the current task as completed and/or to escalate control of the dialog to the main assistant,
    who can re-route the dialog based on the user's needs."""

    cancel: bool = True
    reason: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "cancel": True,
                "reason": "User changed their mind about the current task.",
            },
            "example 2": {
                "cancel": True,
                "reason": "I have fully completed the task.",
            },
            "example 3": {
                "cancel": False,
                "reason": "I need to search the user's emails or calendar for more information.",
            },
        }
    )


class ToFlightBookingAssistant(BaseModel):
    """Transfers work to a specialized assistant to handle flight updates and cancellations."""

    request: str = Field(
        description="Any necessary followup questions the update flight assistant should clarify before proceeding."
    )


class ToBookCarRental(BaseModel):
    """Transfers work to a specialized assistant to handle car rental bookings."""

    location: str = Field(
        description="The location where the user wants to rent a car."
    )
    start_date: str = Field(description="The start date of the car rental.")
    end_date: str = Field(description="The end date of the car rental.")
    request: str = Field(
        description="Any additional information or requests from the user regarding the car rental."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "location": "Basel",
                "start_date": "2023-07-01",
                "end_date": "2023-07-05",
                "request": "I need a compact car with automatic transmission.",
            }
        }
    )


class ToHotelBookingAssistant(BaseModel):
    """Transfer work to a specialized assistant to handle hotel bookings."""

    location: str = Field(
        description="The location where the user wants to book a hotel."
    )
    checkin_date: str = Field(description="The check-in date for the hotel.")
    checkout_date: str = Field(description="The check-out date for the hotel.")
    request: str = Field(
        description="Any additional information or requests from the user regarding the hotel booking."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "location": "Zurich",
                "checkin_date": "2023-08-15",
                "checkout_date": "2023-08-20",
                "request": "I prefer a hotel near the city center with a room that has a view.",
            }
        }
    )


class ToBookExcursion(BaseModel):
    """Transfers work to a specialized assistant to handle trip recommendation and other excursion bookings."""

    location: str = Field(
        description="The location where the user wants to book a recommended trip."
    )
    request: str = Field(
        description="Any additional information or requests from the user regarding the trip recommendation."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "location": "Lucerne",
                "request": "The user is interested in outdoor activities and scenic views.",
            }
        }
    )


# name, display name, prompt, safe tools, sensitive tools
SPECIALISTS = [
    (
        "update_flight",
        "Flight Updates & Booking Assistant",
        prompts.flight_booking_prompt,
        [search_flights],
        [update_ticket_to_new_flight, cancel_ticket],
    ),
    (
        "book_car_rental",
        "Car Rental Assistant",
        prompts.book_car_rental_prompt,
        [search_car_rentals],
        [book_car_rental, update_car_rental, cancel_car_rental],
    ),
    (
        "book_hotel",
        "Hotel Booking Assistant",
        prompts.book_hotel_prompt,
        [search_hotels],
        [book_hotel, update_hotel, cancel_hotel],
    ),
    (
        "book_excursion",
        "Trip Recommendation Assistant",
        prompts.book_excursion_prompt,
        [search_trip_recommendations],
        [book_excursion, update_excursion, cancel_excursion],
    ),
]

# Transfer tool -> entry node of the specialist it hands off to
TRANSFERS = {
    ToFlightBookingAssistant.__name__: "enter_update_flight",
    ToBookCarRental.__name__: "enter_book_car_rental",
    ToHotelBookingAssistant.__name__: "enter_book_hotel",
    ToBookExcursion.__name__: "enter_book_excursion",
}


def create_entry_node(assistant_name: str, new_dialog_state: str) -> Callable:
    def entry_node(state: State) -> dict:
        tool_calls = state["messages"][-1].tool_calls
        messages = [
            ToolMessage(
                content=f"The assistant is now the {assistant_name}. Reflect on the above conversation between the host assistant and the user."
                f" The user's intent is unsatisfied. Use the provided tools to assist the user. Remember, you are {assistant_name},"
                " and the booking, update, other other action is not complete until after you have successfully invoked the appropriate tool."
                " If the user changes their mind or needs help for other tasks, call the CompleteOrEscalate function to let the primary host assistant take control."
                " Do not mention who you are - just act as the proxy for the assistant.",
                tool_call_id=tool_calls[0]["id"],
            )
        ]
        # Fixed: every tool call needs a result, or the next API call fails
        messages += [
            ToolMessage(content="Not executed: control was transferred.", tool_call_id=tc["id"])
            for tc in tool_calls[1:]
        ]
        return {"messages": messages, "dialog_state": new_dialog_state}

    return entry_node


# This node is shared for exiting all specialized assistants
def pop_dialog_state(state: State) -> dict:
    """Pop the dialog stack and return to the main assistant.

    This lets the full graph explicitly track the dialog flow and delegate control
    to specific sub-graphs.
    """
    messages = [
        ToolMessage(
            content="Resuming dialog with the host assistant. Please reflect on the past conversation and assist the user as needed.",
            tool_call_id=tc["id"],
        )
        for tc in state["messages"][-1].tool_calls
    ]
    return {
        "dialog_state": "pop",
        "messages": messages,
    }


def _add_specialist(
    builder: StateGraph,
    name: str,
    assistant_name: str,
    runnable: Runnable,
    safe_tools: list,
    sensitive_tools: list,
) -> None:
    """Add entry node, assistant, tool nodes and routing for one specialized assistant.

    The notebook repeats this block once per assistant; it's identical apart from names.
    """
    builder.add_node(f"enter_{name}", create_entry_node(assistant_name, name))
    builder.add_node(name, Assistant(runnable))
    builder.add_edge(f"enter_{name}", name)
    builder.add_node(f"{name}_safe_tools", create_tool_node_with_fallback(safe_tools))
    builder.add_node(f"{name}_sensitive_tools", create_tool_node_with_fallback(sensitive_tools))
    safe_toolnames = {t.name for t in safe_tools}

    def route(state: State):
        route = tools_condition(state)
        if route == END:
            return END
        tool_calls = state["messages"][-1].tool_calls
        did_cancel = any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls)
        if did_cancel:
            return "leave_skill"
        if all(tc["name"] in safe_toolnames for tc in tool_calls):
            return f"{name}_safe_tools"
        return f"{name}_sensitive_tools"

    builder.add_edge(f"{name}_sensitive_tools", name)
    builder.add_edge(f"{name}_safe_tools", name)
    builder.add_conditional_edges(
        name,
        route,
        [f"{name}_safe_tools", f"{name}_sensitive_tools", "leave_skill", END],
    )


def route_primary_assistant(state: State):
    route = tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    if tool_calls:
        return TRANSFERS.get(tool_calls[0]["name"], "primary_assistant_tools")
    raise ValueError("Invalid route")


# Each delegated workflow can directly respond to the user
# When the user responds, we want to return to the currently active workflow
def route_to_workflow(
    state: State,
) -> Literal[
    "primary_assistant",
    "update_flight",
    "book_car_rental",
    "book_hotel",
    "book_excursion",
]:
    """If we are in a delegated state, route directly to the appropriate assistant."""
    dialog_state = state.get("dialog_state")
    if not dialog_state:
        return "primary_assistant"
    return dialog_state[-1]


def build_part_4(llm: ChatAnthropic):
    """A primary assistant that delegates to specialized assistants."""

    def bind(prompt, tools):
        # Routing assumes one tool call per turn, so parallel calls are turned off
        return prompt | llm.bind_tools(tools, parallel_tool_calls=False)

    builder = StateGraph(State)
    builder.add_node("fetch_user_info", fetch_user_info)
    builder.add_edge(START, "fetch_user_info")

    for name, assistant_name, prompt, safe_tools, sensitive_tools in SPECIALISTS:
        runnable = bind(prompt, safe_tools + sensitive_tools + [CompleteOrEscalate])
        _add_specialist(builder, name, assistant_name, runnable, safe_tools, sensitive_tools)

    builder.add_node("leave_skill", pop_dialog_state)
    builder.add_edge("leave_skill", "primary_assistant")

    # The top-level assistant performs general Q&A and delegates specialized tasks to other assistants.
    # The task delegation is a simple form of semantic routing / does simple intent detection
    primary_assistant_tools = web_search_tools() + [search_flights, lookup_policy]
    assistant_runnable = bind(
        prompts.primary_assistant_prompt,
        primary_assistant_tools
        + [ToFlightBookingAssistant, ToBookCarRental, ToHotelBookingAssistant, ToBookExcursion],
    )
    builder.add_node("primary_assistant", Assistant(assistant_runnable))
    builder.add_node(
        "primary_assistant_tools", create_tool_node_with_fallback(primary_assistant_tools)
    )

    # The assistant can route to one of the delegated assistants,
    # directly use a tool, or directly respond to the user
    builder.add_conditional_edges(
        "primary_assistant",
        route_primary_assistant,
        [*TRANSFERS.values(), "primary_assistant_tools", END],
    )
    builder.add_edge("primary_assistant_tools", "primary_assistant")
    builder.add_conditional_edges("fetch_user_info", route_to_workflow)

    return builder.compile(
        checkpointer=InMemorySaver(),
        # Let the user approve or deny the use of sensitive tools
        interrupt_before=[f"{name}_sensitive_tools" for name, *_ in SPECIALISTS],
    )
