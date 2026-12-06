# LangGraph Customer Support Bot

A customer support agent for a fictional airline, built with [LangGraph](https://github.com/langchain-ai/langgraph) and Claude. It answers policy questions, looks up flights, rebooks or cancels tickets, and books hotels, car rentals and excursions, asking for your approval before anything that changes a booking.

This is a runnable script version of LangGraph's [Build a Customer Support Bot](https://github.com/langchain-ai/langgraph/blob/23961cff61a42b52525f3b20b4094d8d2fba1744/docs/docs/tutorials/customer-support/customer-support.ipynb) tutorial, updated for current libraries and with several bugs fixed (see [below](#changes-from-the-tutorial)).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...      # embeddings for the policy lookup
export TAVILY_API_KEY=...      # optional: web search

.venv/bin/python customer_support_bot.py
```

The first run downloads the tutorial's SQLite database (~115 MB) into `data/` and shifts its dates so the flights are upcoming.

## Usage

```bash
python customer_support_bot.py                # chat with the Part 4 bot
python customer_support_bot.py --demo --yes   # replay the tutorial conversation, auto-approving actions
python customer_support_bot.py --part 3       # run an earlier version of the graph
python customer_support_bot.py --reset        # restore the database and refresh its dates
```

| Option | Default | |
|---|---|---|
| `--part {1,2,3,4}` | `4` | Which tutorial graph to run |
| `--demo` | off | Replay the 14 tutorial questions instead of chatting |
| `--yes` | off | Approve booking changes automatically |
| `--reset` | off | Restore the database from the backup |
| `--passenger` | `3442 587242` | Passenger ID the bot acts for |
| `--model` | `claude-sonnet-5-5` | Claude model (or set `CLAUDE_MODEL`) |

When the bot wants to change a booking, it pauses: type `y` to approve, or type a reason to refuse and it will continue with your feedback.

## The four parts

1. **Zero-shot agent:** one assistant with every tool, no confirmation.
2. **Confirmation:** pauses before every tool call; loads the user's flights up front.
3. **Conditional interrupt:** only pauses before tools that change a booking.
4. **Specialized workflows:** a primary assistant hands off to flight, hotel, car rental and excursion assistants, each with its own prompt and tools.

## Changes from the tutorial

- Uses a current Claude model; no `temperature` (the API now rejects sampling parameters).
- Web search uses `langchain-tavily` (`TavilySearchResults` is deprecated) and is optional.
- Hotel, car and excursion bookings belong to the passenger who made them; others can't change or cancel them.
- Cancelling a ticket removes the ticket, its flights and boarding passes.
- Rebooking replaces one leg of a multi-leg ticket instead of overwriting all of them, and updates the boarding pass so the flight still appears.
- Flights without a boarding pass are no longer hidden from the user's itinerary.
- Fixed an endless re-prompt loop when the reply starts with a thinking block.
- Refusing an action, or handing off between assistants, answers every pending tool call, so the next API call doesn't fail.
- Date arguments are converted to the database's format (no deprecated `sqlite3` adapters).
- Database setup is done in SQL in about 10 seconds, without pandas.

## Note

The database and policy FAQ are the tutorial's sample data for a fictional "Swiss Airlines" assistant. This project is not affiliated with any airline.
