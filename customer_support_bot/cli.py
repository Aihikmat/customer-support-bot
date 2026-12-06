"""Command-line entry point: run a conversation against one of the graphs.

Usage:
    support-bot                 # interactive chat, Part 4 graph
    support-bot --demo --yes    # replay the tutorial questions, auto-approving actions
    support-bot --part 3        # use the Part 3 graph
    support-bot --reset         # restore the DB and shift dates to now

Environment:
    ANTHROPIC_API_KEY     required
    OPENAI_API_KEY        required (embeddings for the policy lookup)
    TAVILY_API_KEY        optional (web search tool is skipped without it)
    CLAUDE_MODEL          optional (default: claude-sonnet-5-5)
    SUPPORT_BOT_DATA_DIR  optional (default: ./data)
"""

import argparse
import getpass
import os
import sys
import uuid

from langchain_core.messages import ToolMessage

from .assistant import DEFAULT_MODEL, make_llm
from .db import setup_db
from .graphs import BUILDERS

DEFAULT_PASSENGER = "3442 587242"

tutorial_questions = [
    "Hi there, what time is my flight?",
    "Am i allowed to update my flight to something sooner? I want to leave later today.",
    "Update my flight to sometime next week then",
    "The next available option is great",
    "what about lodging and transportation?",
    "Yeah i think i'd like an affordable hotel for my week-long stay (7 days). And I'll want to rent a car.",
    "OK could you place a reservation for your recommended hotel? It sounds nice.",
    "yes go ahead and book anything that's moderate expense and has availability.",
    "Now for a car, what are my options?",
    "Awesome let's just get the cheapest option. Go ahead and book for 7 days",
    "Cool so now what recommendations do you have on excursions?",
    "Are they available while I'm there?",
    "interesting - i like the museums, what options are there? ",
    "OK great pick one and book it for my second day there.",
]


def print_event(event: dict, _printed: set, max_length=1500):
    current_state = event.get("dialog_state")
    if current_state:
        print("Currently in: ", current_state[-1])
    message = event.get("messages")
    if message:
        if isinstance(message, list):
            message = message[-1]
        if message.id not in _printed:
            msg_repr = message.pretty_repr()
            if len(msg_repr) > max_length:
                msg_repr = msg_repr[:max_length] + " ... (truncated)"
            print(msg_repr)
            _printed.add(message.id)


def _ask(prompt: str, default: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return default


def run_turn(graph, question: str, config: dict, _printed: set, auto_approve: bool) -> None:
    events = graph.stream({"messages": ("user", question)}, config, stream_mode="values")
    for event in events:
        print_event(event, _printed)
    snapshot = graph.get_state(config)
    while snapshot.next:
        # We have an interrupt! The agent is trying to use a tool, and the user can approve or deny it.
        # Typically you would stream the output to a UI, and the frontend would trigger
        # a new run via an API call once the user has decided.
        if auto_approve:
            user_input = "y"
            print("(auto-approved)")
        else:
            user_input = _ask(
                "Do you approve of the above actions? Type 'y' to continue;"
                " otherwise, explain your requested changed.\n\n",
                "y",
            )
        if user_input.strip() == "y":
            # Just continue
            events = graph.stream(None, config, stream_mode="values")
        else:
            # Satisfy the tool invocation by
            # providing instructions on the requested changes / change of mind.
            # Fixed: answer every pending tool call, not only the first one.
            pending = snapshot.values["messages"][-1].tool_calls
            events = graph.stream(
                {
                    "messages": [
                        ToolMessage(
                            tool_call_id=tc["id"],
                            content=f"API call denied by user. Reasoning: '{user_input}'. Continue assisting, accounting for the user's input.",
                        )
                        for tc in pending
                    ]
                },
                config,
                stream_mode="values",
            )
        for event in events:
            print_event(event, _printed)
        snapshot = graph.get_state(config)


def _require_env(var: str) -> None:
    if os.environ.get(var):
        return
    if sys.stdin.isatty():
        os.environ[var] = getpass.getpass(f"{var}: ")
    else:
        sys.exit(f"{var} is not set.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model = os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL)
    parser.add_argument("--part", type=int, choices=sorted(BUILDERS), default=4, help="tutorial graph to run (default: 4)")
    parser.add_argument("--demo", action="store_true", help="replay the tutorial questions instead of chatting")
    parser.add_argument("--yes", action="store_true", help="auto-approve sensitive actions (useful with --demo)")
    parser.add_argument("--reset", action="store_true", help="restore the database from the backup and shift dates to now")
    parser.add_argument("--passenger", default=DEFAULT_PASSENGER, help=f"passenger ID (default: {DEFAULT_PASSENGER!r})")
    parser.add_argument("--model", default=model, help=f"Claude model (default: {model})")
    args = parser.parse_args()

    _require_env("ANTHROPIC_API_KEY")
    _require_env("OPENAI_API_KEY")
    if not os.environ.get("TAVILY_API_KEY"):
        print("TAVILY_API_KEY not set: running without the web search tool.")

    setup_db(reset=args.reset)
    graph = BUILDERS[args.part](make_llm(args.model))
    config = {
        "configurable": {
            # The passenger_id is used in our flight tools to
            # fetch the user's flight information
            "passenger_id": args.passenger,
            # Checkpoints are accessed by thread_id
            "thread_id": str(uuid.uuid4()),
        }
    }
    print(f"Part {args.part}, model {args.model}, passenger {args.passenger!r}")

    _printed: set = set()
    if args.demo:
        for question in tutorial_questions:
            run_turn(graph, question, config, _printed, args.yes)
        return

    print("Type your message (Ctrl+D or 'quit' to exit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            run_turn(graph, question, config, _printed, args.yes)


if __name__ == "__main__":
    main()
