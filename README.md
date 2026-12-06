# Customer Support Bot

A customer support agent for a fictional airline, built with [LangGraph](https://github.com/langchain-ai/langgraph) and Claude. It answers policy questions, looks up flights, rebooks or cancels tickets, and books hotels, car rentals and excursions, asking for your approval before anything that changes a booking.

This is a runnable, modular version of LangGraph's [Build a Customer Support Bot](https://github.com/langchain-ai/langgraph/blob/23961cff61a42b52525f3b20b4094d8d2fba1744/docs/docs/tutorials/customer-support/customer-support.ipynb) notebook, updated for current libraries and with several bugs fixed (see [below](#changes-from-the-tutorial)).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...      # embeddings for the policy lookup
export TAVILY_API_KEY=...      # optional: web search

support-bot
```

The first run downloads the tutorial's SQLite database (~115 MB) into `./data` and shifts its dates so the flights are upcoming.

## Usage

```bash
support-bot                  # chat with the Part 4 bot
support-bot --demo --yes     # replay the tutorial conversation, auto-approving actions
support-bot --part 3         # run an earlier version of the graph
support-bot --reset          # restore the database and refresh its dates
```

`python -m customer_support_bot` works too.

| Option | Default | |
|---|---|---|
| `--part {1,2,3,4}` | `4` | Which tutorial graph to run |
| `--demo` | off | Replay the 14 tutorial questions instead of chatting |
| `--yes` | off | Approve booking changes automatically |
| `--reset` | off | Restore the database from the backup |
| `--passenger` | `3442 587242` | Passenger ID the bot acts for |
| `--model` | `claude-sonnet-5-5` | Claude model (or set `CLAUDE_MODEL`) |

Set `SUPPORT_BOT_DATA_DIR` to keep the database somewhere other than `./data`.

When the bot wants to change a booking, it pauses: type `y` to approve, or type a reason to refuse and it will continue with your feedback.

## Web UI

A Streamlit page for trying the agent out:

```bash
pip install -e ".[ui]"
support-bot-ui              # opens http://localhost:8501
```

- Chat with any of the four graphs; switch graph, model or passenger in the sidebar.
- See every tool call and its result, and which specialist assistant is active (Part 4).
- Approve or deny booking changes with buttons, or turn on auto-approve.
- Step through the tutorial conversation with **Next tutorial question**.
- The **Database view** shows the passenger's flights and bookings as they change.

API keys missing from the environment can be entered in the sidebar. The page only listens on `localhost`; pass `--server.address 0.0.0.0` to expose it on your network.

## The four parts

1. **Zero-shot agent:** one assistant with every tool, no confirmation.
2. **Confirmation:** pauses before every tool call; loads the user's flights up front.
3. **Conditional interrupt:** only pauses before tools that change a booking.
4. **Specialized workflows:** a primary assistant hands off to flight, hotel, car rental and excursion assistants, each with its own prompt and tools.

## Project layout

```
customer_support_bot/
├── cli.py              command line, chat loop, approval prompts
├── ui.py               Streamlit web UI
├── conversation.py     helpers shared by the CLI and UI (config, approvals)
├── db.py               database download, date shifting, connect()
├── assistant.py        LLM, assistant node, tool nodes with error fallback
├── prompts.py          system prompts for every assistant
├── tools/              policy, flights, cars, hotels, excursions
└── graphs/
    ├── single_agent.py Parts 1-3
    └── multi_agent.py  Part 4
tests/                  offline tests (no API calls)
```

To add a tool, write it in `tools/`, then add it to `SAFE_TOOLS` or `SENSITIVE_TOOLS` in `tools/__init__.py` (and to a specialist in `graphs/multi_agent.py` for Part 4).

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests check the tools, the graphs and the web UI (with a scripted fake model) against a temporary copy of the database, without calling any API. They need the database backup, so run the bot once first.

## Changes from the tutorial

- Uses a current Claude model; no `temperature` (the API now rejects sampling parameters).
- Web search uses `langchain-tavily` (`TavilySearchResults` is deprecated) and is optional.
- Hotel, car and excursion bookings belong to the passenger who made them; others can't change or cancel them.
- Cancelling a ticket removes the ticket, its flights and boarding passes.
- Rebooking replaces one leg of a multi-leg ticket instead of overwriting all of them, and updates the boarding pass so the flight still appears.
- Flights without a boarding pass are no longer hidden from the user's itinerary.
- Searching flights up to an end date includes that whole day.
- Fixed an endless re-prompt loop when the reply starts with a thinking block.
- Refusing an action, or handing off between assistants, answers every pending tool call, so the next API call doesn't fail.
- Date arguments are converted to the database's format (no deprecated `sqlite3` adapters).
- Database setup is done in SQL in about 10 seconds, without pandas.

## Note

The database and policy FAQ are the tutorial's sample data for a fictional "Swiss Airlines" assistant. This project is not affiliated with any airline.
