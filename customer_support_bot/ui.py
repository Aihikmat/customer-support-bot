"""Web UI for testing the agent.

Run with `support-bot-ui` (or `streamlit run customer_support_bot/ui.py`).
Shows the conversation with every tool call and result, lets you approve or
deny booking changes, and shows what's in the database for the passenger.
"""

import json
import os

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from customer_support_bot.assistant import DEFAULT_MODEL, make_llm
from customer_support_bot.cli import tutorial_questions
from customer_support_bot.conversation import (
    DEFAULT_PASSENGER,
    denial_input,
    new_config,
    pending_tool_calls,
)
from customer_support_bot.db import connect, setup_db
from customer_support_bot.graphs import BUILDERS

PARTS = {
    4: "Part 4: specialized assistants",
    3: "Part 3: approve booking changes",
    2: "Part 2: approve every tool call",
    1: "Part 1: no approval",
}
KEYS = {
    "ANTHROPIC_API_KEY": "Anthropic API key",
    "OPENAI_API_KEY": "OpenAI API key (policy lookup)",
    "TAVILY_API_KEY": "Tavily API key (optional, web search)",
}

st.set_page_config(page_title="Customer Support Bot", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Preparing the database (first run downloads ~115 MB)...")
def prepare_database() -> bool:
    setup_db()
    return True


def start_conversation() -> None:
    st.session_state.config = new_config(st.session_state.passenger)
    st.session_state.next_question = 0
    st.session_state.pop("error", None)


def message_text(message: AIMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n\n".join(
        block["text"]
        for block in message.content
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
    )


def show_json(value) -> None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            st.code(value[:4000], language=None)
            return
    st.json(value, expanded=False)


def render_messages(messages: list, show_tools: bool) -> None:
    # Group each run of assistant/tool messages into one assistant bubble
    groups: list[tuple[str, list]] = []
    for message in messages:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        if groups and groups[-1][0] == role == "assistant":
            groups[-1][1].append(message)
        else:
            groups.append((role, [message]))

    for role, group in groups:
        with st.chat_message(role):
            for message in group:
                if isinstance(message, HumanMessage):
                    st.markdown(message.content)
                elif isinstance(message, AIMessage):
                    if text := message_text(message):
                        st.markdown(text)
                    if show_tools:
                        for tc in message.tool_calls:
                            with st.expander(f"🔧 Calls `{tc['name']}`"):
                                st.json(tc["args"])
                elif isinstance(message, ToolMessage) and show_tools:
                    with st.expander(f"↳ Result from `{message.name or 'handoff'}`"):
                        show_json(message.content)


def run_graph(graph, graph_input, config: dict, auto_approve: bool) -> None:
    with st.status("Working...", expanded=True) as status:
        try:
            while True:
                for update in graph.stream(graph_input, config, stream_mode="updates"):
                    for node in update:
                        if not node.startswith("__"):
                            status.write(f"→ `{node}`")
                if not (auto_approve and pending_tool_calls(graph, config)):
                    break
                status.write("Auto-approved booking change")
                graph_input = None
        except Exception as e:
            st.session_state.error = f"{type(e).__name__}: {e}"
    st.rerun()


def passenger_bookings(passenger_id: str) -> dict[str, pd.DataFrame]:
    conn = connect()
    tables = {
        "Hotels": "SELECT id, name, location, price_tier, checkin_date, checkout_date FROM hotels",
        "Car rentals": "SELECT id, name, location, price_tier, start_date, end_date FROM car_rentals",
        "Excursions": "SELECT id, name, location, details FROM trip_recommendations",
    }
    result = {
        label: pd.read_sql(f"{query} WHERE passenger_id = ? AND booked = 1", conn, params=(passenger_id,))
        for label, query in tables.items()
    }
    result["Flights"] = pd.read_sql(
        """SELECT t.ticket_no, f.flight_id, f.flight_no, f.departure_airport, f.arrival_airport,
                  f.scheduled_departure, bp.seat_no
           FROM tickets t
           JOIN ticket_flights tf ON tf.ticket_no = t.ticket_no
           JOIN flights f ON f.flight_id = tf.flight_id
           LEFT JOIN boarding_passes bp ON bp.ticket_no = t.ticket_no AND bp.flight_id = f.flight_id
           WHERE t.passenger_id = ? ORDER BY f.scheduled_departure""",
        conn,
        params=(passenger_id,),
    )
    conn.close()
    return result


# --- Sidebar: settings -----------------------------------------------------

with st.sidebar:
    st.header("Settings")
    for var, label in KEYS.items():
        if os.environ.get(var) and not st.session_state.get(f"entered_{var}"):
            st.caption(f"✓ {label} set")
        elif value := st.text_input(label, type="password", key=f"entered_{var}"):
            os.environ[var] = value

    part = st.selectbox("Graph", list(PARTS), format_func=PARTS.get)
    model = st.text_input("Model", value=os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL))
    st.text_input("Passenger ID", value=DEFAULT_PASSENGER, key="passenger")
    auto_approve = st.toggle("Auto-approve booking changes")
    show_tools = st.toggle("Show tool calls and results", value=True)

    col1, col2 = st.columns(2)
    if col1.button("New chat", width="stretch"):
        start_conversation()
    if col2.button("Reset DB", width="stretch", help="Restore the database and shift dates to now"):
        with st.spinner("Resetting database..."):
            setup_db(reset=True)
        start_conversation()

prepare_database()

# Rebuild the graph (and start over) when a setting that shapes it changes
graph_key = (part, model, st.session_state.passenger, bool(os.environ.get("TAVILY_API_KEY")))
if st.session_state.get("graph_key") != graph_key:
    st.session_state.graph = BUILDERS[part](make_llm(model))
    st.session_state.graph_key = graph_key
    start_conversation()

graph = st.session_state.graph
config = st.session_state.config
state = graph.get_state(config).values
messages = state.get("messages", [])
pending = pending_tool_calls(graph, config)

with st.sidebar:
    st.divider()
    st.subheader("Database view")
    st.caption(f"What passenger {st.session_state.passenger!r} has booked right now.")
    for label, df in passenger_bookings(st.session_state.passenger).items():
        with st.expander(f"{label} ({len(df)})", expanded=label == "Flights"):
            if df.empty:
                st.caption("None")
            else:
                st.dataframe(df, hide_index=True, width="stretch")

# --- Main: conversation ------------------------------------------------------

st.title("✈️ Customer Support Bot")
caption = f"{PARTS[part]} · {model} · passenger {st.session_state.passenger}"
if dialog_state := state.get("dialog_state"):
    caption += f" · active: **{dialog_state[-1]}**"
st.caption(caption)

if error := st.session_state.pop("error", None):
    st.error(error)

missing = [label for var, label in KEYS.items() if var != "TAVILY_API_KEY" and not os.environ.get(var)]
if missing:
    st.info(f"Enter the missing keys in the sidebar to start: {', '.join(missing)}.")
    st.stop()

if not messages:
    st.markdown("**Try one of the tutorial questions:**")
    cols = st.columns(2)
    for i, question in enumerate(tutorial_questions[:4]):
        if cols[i % 2].button(question, key=f"example_{i}", width="stretch"):
            st.session_state.next_question = i + 1
            with st.chat_message("user"):
                st.markdown(question)
            run_graph(graph, {"messages": [("user", question)]}, config, auto_approve)

render_messages(messages, show_tools)

if pending:
    with st.container(border=True):
        st.markdown("**⚠️ The assistant wants to make a change. Approve it?**")
        for tc in pending:
            st.markdown(f"`{tc['name']}`")
            st.json(tc["args"])
        col1, col2 = st.columns([1, 3])
        if col1.button("Approve", type="primary", width="stretch"):
            run_graph(graph, None, config, auto_approve)
        reason = col2.text_input("Reason for denying", placeholder="e.g. I'd rather fly on Friday")
        if col2.button("Deny", width="stretch"):
            run_graph(graph, denial_input(pending, reason or "No reason given."), config, auto_approve)

next_index = st.session_state.next_question
if messages and not pending and next_index < len(tutorial_questions):
    next_question = tutorial_questions[next_index]
    if st.button(f"Next tutorial question: “{next_question}”"):
        st.session_state.next_question = next_index + 1
        with st.chat_message("user"):
            st.markdown(next_question)
        run_graph(graph, {"messages": [("user", next_question)]}, config, auto_approve)

if prompt := st.chat_input(
    "Approve or deny the change above first" if pending else "Message the support bot",
    disabled=bool(pending),
):
    with st.chat_message("user"):
        st.markdown(prompt)
    run_graph(graph, {"messages": [("user", prompt)]}, config, auto_approve)
