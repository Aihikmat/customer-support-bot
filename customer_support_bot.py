"""Customer support bot for a (fictional) airline, built with LangGraph.

Script version of the LangGraph "Build a Customer Support Bot" tutorial, with
fixes for things that no longer work or were unsafe in the original notebook.

Usage:
    python customer_support_bot.py                 # interactive chat, Part 4 graph
    python customer_support_bot.py --demo          # replay the tutorial questions
    python customer_support_bot.py --part 3        # use the Part 3 graph
    python customer_support_bot.py --reset         # restore the DB and shift dates to now

Environment:
    ANTHROPIC_API_KEY  required
    OPENAI_API_KEY     required (embeddings for the policy lookup)
    TAVILY_API_KEY     optional (web search tool is skipped without it)
    CLAUDE_MODEL       optional (default: claude-sonnet-5-5)
"""

import argparse
import getpass
import os
import re
import shutil
import sqlite3
import sys
import uuid
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated, Callable, Literal, Optional, Union

import numpy as np
import openai
import requests
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
DEFAULT_PASSENGER = "3442 587242"

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_URL = "https://storage.googleapis.com/benchmarks-artifacts/travel-db/travel2.sqlite"
FAQ_URL = "https://storage.googleapis.com/benchmarks-artifacts/travel-db/swiss_faq.md"
# The backup lets us restart from a clean state
BACKUP_FILE = DATA_DIR / "travel2.backup.sqlite"
db = str(DATA_DIR / "travel2.sqlite")

# Timestamps in the flights table all carry this offset; set from the data in prepare_db()
DB_TZ = timezone(timedelta(hours=-4))


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


def _format_ts(dt: datetime) -> str:
    """Format like the stored timestamps, e.g. '2024-05-26 03:59:03.561731-04:00'."""
    return dt.isoformat(sep=" ", timespec="microseconds")


def download_db(overwrite: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if overwrite or not BACKUP_FILE.exists():
        print(f"Downloading tutorial database to {BACKUP_FILE} (~115 MB)...")
        tmp = BACKUP_FILE.with_suffix(".part")
        with requests.get(DB_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(BACKUP_FILE)


def prepare_db(file: str) -> str:
    """Copy the backup over `file`, shift flight/booking dates to the present,
    and add the per-passenger ownership columns."""
    global DB_TZ
    shutil.copy(BACKUP_FILE, file)
    conn = sqlite3.connect(file)
    cursor = conn.cursor()

    (latest,) = cursor.execute(
        "SELECT max(actual_departure) FROM flights WHERE actual_departure IS NOT NULL"
        " AND actual_departure != '\\N'"
    ).fetchone()
    example_time = datetime.fromisoformat(latest)
    DB_TZ = example_time.tzinfo
    # Fixed: the notebook localized naive UTC "now" to the -04:00 offset,
    # which shifted every date by four hours.
    time_diff = datetime.now(timezone.utc) - example_time

    def shift(value):
        if value is None or value == "\\N":
            return value
        return _format_ts(datetime.fromisoformat(value) + time_diff)

    # Index first: the per-row updates below look flights up by ID
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_flights_id ON flights (flight_id)")

    columns = [
        "scheduled_departure",
        "scheduled_arrival",
        "actual_departure",
        "actual_arrival",
    ]
    rows = cursor.execute(f"SELECT flight_id, {', '.join(columns)} FROM flights")
    cursor.executemany(
        f"UPDATE flights SET {', '.join(f'{c} = ?' for c in columns)} WHERE flight_id = ?",
        [(*(shift(v) for v in row[1:]), row[0]) for row in rows.fetchall()],
    )
    rows = cursor.execute("SELECT rowid, book_date FROM bookings")
    cursor.executemany(
        "UPDATE bookings SET book_date = ? WHERE rowid = ?",
        [(shift(book_date), rowid) for rowid, book_date in rows.fetchall()],
    )

    # Fixed: hotels, car rentals and excursions only had a global "booked" flag,
    # so any user could change or cancel anyone's reservation.
    for table in ("hotels", "car_rentals", "trip_recommendations"):
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN passenger_id TEXT")

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_passenger ON tickets (passenger_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticket_flights_ticket ON ticket_flights (ticket_no)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_boarding_passes_ticket ON boarding_passes (ticket_no)")
    conn.commit()
    conn.close()
    return file


def setup_db(reset: bool = False) -> None:
    download_db()
    if reset or not os.path.exists(db):
        print("Preparing database (shifting dates to the present)...")
        prepare_db(db)
    else:
        global DB_TZ
        conn = sqlite3.connect(db)
        (sample,) = conn.execute("SELECT scheduled_departure FROM flights LIMIT 1").fetchone()
        conn.close()
        DB_TZ = datetime.fromisoformat(sample).tzinfo


def _to_db_time(value: Union[date, datetime], end_of_day: bool = False) -> str:
    """Convert a tool argument into a string comparable with the stored timestamps.

    Fixed: the notebook bound date/datetime objects directly, which relies on
    sqlite3's deprecated default adapters and produces 'T'-separated strings
    that don't compare correctly with the stored space-separated ones.
    """
    if not isinstance(value, datetime):
        value = datetime.combine(value, time.max if end_of_day else time.min)
    if value.tzinfo is not None:
        value = value.astimezone(DB_TZ)
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")


def _to_db_date(value: Union[date, datetime]) -> str:
    if isinstance(value, datetime):
        value = value.date()
    return value.isoformat()


def _passenger_id(config: RunnableConfig) -> str:
    configuration = config.get("configurable", {})
    passenger_id = configuration.get("passenger_id", None)
    if not passenger_id:
        raise ValueError("No passenger ID configured.")
    return passenger_id


# ---------------------------------------------------------------------------
# Tools: company policies
# ---------------------------------------------------------------------------


class VectorStoreRetriever:
    def __init__(self, docs: list, vectors: list, oai_client):
        self._arr = np.array(vectors)
        self._docs = docs
        self._client = oai_client

    @classmethod
    def from_docs(cls, docs, oai_client):
        embeddings = oai_client.embeddings.create(
            model="text-embedding-3-small", input=[doc["page_content"] for doc in docs]
        )
        vectors = [emb.embedding for emb in embeddings.data]
        return cls(docs, vectors, oai_client)

    def query(self, query: str, k: int = 5) -> list[dict]:
        embed = self._client.embeddings.create(
            model="text-embedding-3-small", input=[query]
        )
        # "@" is just a matrix multiplication in python
        scores = np.array(embed.data[0].embedding) @ self._arr.T
        top_k_idx = np.argpartition(scores, -k)[-k:]
        top_k_idx_sorted = top_k_idx[np.argsort(-scores[top_k_idx])]
        return [
            {**self._docs[idx], "similarity": scores[idx]} for idx in top_k_idx_sorted
        ]


_retriever: Optional[VectorStoreRetriever] = None


def get_retriever() -> VectorStoreRetriever:
    # Built on first use so that --help and DB setup don't need network/API keys
    global _retriever
    if _retriever is None:
        response = requests.get(FAQ_URL, timeout=60)
        response.raise_for_status()
        docs = [{"page_content": txt} for txt in re.split(r"(?=\n##)", response.text)]
        _retriever = VectorStoreRetriever.from_docs(docs, openai.Client())
    return _retriever


@tool
def lookup_policy(query: str) -> str:
    """Consult the company policies to check whether certain options are permitted.
    Use this before making any flight changes performing other 'write' events."""
    docs = get_retriever().query(query, k=2)
    return "\n\n".join([doc["page_content"] for doc in docs])


# ---------------------------------------------------------------------------
# Tools: flights
# ---------------------------------------------------------------------------


@tool
def fetch_user_flight_information(config: RunnableConfig) -> list[dict]:
    """Fetch all tickets for the user along with corresponding flight information and seat assignments.

    Returns:
        A list of dictionaries where each dictionary contains the ticket details,
        associated flight details, and the seat assignments for each ticket belonging to the user.
    """
    passenger_id = _passenger_id(config)

    conn = sqlite3.connect(db)
    cursor = conn.cursor()

    # Fixed: LEFT JOIN on boarding_passes. With an inner join, flights without a
    # boarding pass (including every rebooked flight) disappeared from the results.
    query = """
    SELECT
        t.ticket_no, t.book_ref,
        f.flight_id, f.flight_no, f.departure_airport, f.arrival_airport, f.scheduled_departure, f.scheduled_arrival,
        bp.seat_no, tf.fare_conditions
    FROM
        tickets t
        JOIN ticket_flights tf ON t.ticket_no = tf.ticket_no
        JOIN flights f ON tf.flight_id = f.flight_id
        LEFT JOIN boarding_passes bp ON bp.ticket_no = t.ticket_no AND bp.flight_id = f.flight_id
    WHERE
        t.passenger_id = ?
    ORDER BY f.scheduled_departure
    """
    cursor.execute(query, (passenger_id,))
    rows = cursor.fetchall()
    column_names = [column[0] for column in cursor.description]
    results = [dict(zip(column_names, row)) for row in rows]

    cursor.close()
    conn.close()

    return results


@tool
def search_flights(
    departure_airport: Optional[str] = None,
    arrival_airport: Optional[str] = None,
    start_time: Optional[date | datetime] = None,
    end_time: Optional[date | datetime] = None,
    limit: int = 20,
) -> list[dict]:
    """Search for flights based on departure airport, arrival airport, and departure time range."""
    conn = sqlite3.connect(db)
    cursor = conn.cursor()

    query = "SELECT * FROM flights WHERE 1 = 1"
    params = []

    if departure_airport:
        query += " AND departure_airport = ?"
        params.append(departure_airport)

    if arrival_airport:
        query += " AND arrival_airport = ?"
        params.append(arrival_airport)

    if start_time:
        query += " AND scheduled_departure >= ?"
        params.append(_to_db_time(start_time))

    if end_time:
        query += " AND scheduled_departure <= ?"
        params.append(_to_db_time(end_time, end_of_day=True))
    query += " ORDER BY scheduled_departure LIMIT ?"
    params.append(limit)
    cursor.execute(query, params)
    rows = cursor.fetchall()
    column_names = [column[0] for column in cursor.description]
    results = [dict(zip(column_names, row)) for row in rows]

    cursor.close()
    conn.close()

    return results


@tool
def update_ticket_to_new_flight(
    ticket_no: str,
    new_flight_id: int,
    old_flight_id: Optional[int] = None,
    *,
    config: RunnableConfig,
) -> str:
    """Update the user's ticket to a new valid flight.

    If the ticket has several flights (legs), old_flight_id says which leg to replace.
    """
    passenger_id = _passenger_id(config)

    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT departure_airport, arrival_airport, scheduled_departure FROM flights WHERE flight_id = ?",
            (new_flight_id,),
        )
        new_flight = cursor.fetchone()
        if not new_flight:
            return "Invalid new flight ID provided."
        column_names = [column[0] for column in cursor.description]
        new_flight_dict = dict(zip(column_names, new_flight))
        # Fixed: compare against the current UTC time and parse with fromisoformat
        # instead of a hardcoded zone and a brittle strptime format.
        departure_time = datetime.fromisoformat(new_flight_dict["scheduled_departure"])
        time_until = (departure_time - datetime.now(timezone.utc)).total_seconds()
        if time_until < (3 * 3600):
            return f"Not permitted to reschedule to a flight that is less than 3 hours from the current time. Selected flight is at {departure_time}."

        cursor.execute(
            "SELECT flight_id FROM ticket_flights WHERE ticket_no = ?", (ticket_no,)
        )
        legs = [row[0] for row in cursor.fetchall()]
        if not legs:
            return "No existing ticket found for the given ticket number."

        # Check the signed-in user actually has this ticket
        cursor.execute(
            "SELECT * FROM tickets WHERE ticket_no = ? AND passenger_id = ?",
            (ticket_no, passenger_id),
        )
        current_ticket = cursor.fetchone()
        if not current_ticket:
            return f"Current signed-in passenger with ID {passenger_id} not the owner of ticket {ticket_no}"

        # Fixed: the notebook updated every leg of the ticket to the same flight.
        if old_flight_id is None:
            if len(legs) > 1:
                return (
                    f"Ticket {ticket_no} has several flights {legs}. "
                    "Call again with old_flight_id set to the flight to replace."
                )
            old_flight_id = legs[0]
        elif old_flight_id not in legs:
            return f"Flight {old_flight_id} is not part of ticket {ticket_no}. Its flights are {legs}."

        # In a real application, you'd likely add additional checks here to enforce business logic,
        # like "does the new departure airport match the current ticket", etc.
        # While it's best to try to be *proactive* in 'type-hinting' policies to the LLM
        # it's inevitably going to get things wrong, so you **also** need to ensure your
        # API enforces valid behavior
        cursor.execute(
            "UPDATE ticket_flights SET flight_id = ? WHERE ticket_no = ? AND flight_id = ?",
            (new_flight_id, ticket_no, old_flight_id),
        )
        # The old seat doesn't exist on the new flight; the boarding pass is reissued without one
        cursor.execute(
            "UPDATE boarding_passes SET flight_id = ?, seat_no = NULL WHERE ticket_no = ? AND flight_id = ?",
            (new_flight_id, ticket_no, old_flight_id),
        )
        conn.commit()
        return "Ticket successfully updated to new flight."
    finally:
        cursor.close()
        conn.close()


@tool
def cancel_ticket(ticket_no: str, *, config: RunnableConfig) -> str:
    """Cancel the user's ticket and remove it from the database."""
    passenger_id = _passenger_id(config)
    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT flight_id FROM ticket_flights WHERE ticket_no = ?", (ticket_no,)
        )
        existing_ticket = cursor.fetchone()
        if not existing_ticket:
            return "No existing ticket found for the given ticket number."

        # Check the signed-in user actually has this ticket
        cursor.execute(
            "SELECT ticket_no FROM tickets WHERE ticket_no = ? AND passenger_id = ?",
            (ticket_no, passenger_id),
        )
        current_ticket = cursor.fetchone()
        if not current_ticket:
            return f"Current signed-in passenger with ID {passenger_id} not the owner of ticket {ticket_no}"

        # Fixed: the notebook only deleted from ticket_flights, leaving the ticket
        # and its boarding passes behind.
        with conn:
            cursor.execute("DELETE FROM boarding_passes WHERE ticket_no = ?", (ticket_no,))
            cursor.execute("DELETE FROM ticket_flights WHERE ticket_no = ?", (ticket_no,))
            cursor.execute("DELETE FROM tickets WHERE ticket_no = ?", (ticket_no,))
        return "Ticket successfully cancelled."
    finally:
        cursor.close()
        conn.close()


# ---------------------------------------------------------------------------
# Tools: hotels, car rentals, excursions
#
# These share the same shape: search, book, update, cancel. Bookings are tied
# to the signed-in passenger: you can only book a free item, and only change
# or cancel your own bookings.
# ---------------------------------------------------------------------------


def _search(passenger_id: str, query: str, params: list) -> list[dict]:
    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    cursor.execute(query, params)
    column_names = [column[0] for column in cursor.description]
    results = []
    for row in cursor.fetchall():
        item = dict(zip(column_names, row))
        # Don't reveal who else booked an item
        item["booked_by_you"] = item.pop("passenger_id") == passenger_id
        results.append(item)
    conn.close()
    return results


def _book(table: str, label: str, item_id: int, passenger_id: str) -> str:
    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"UPDATE {table} SET booked = 1, passenger_id = ? WHERE id = ? AND booked = 0",
            (passenger_id, item_id),
        )
        conn.commit()
        if cursor.rowcount > 0:
            return f"{label} {item_id} successfully booked."
        cursor.execute(f"SELECT passenger_id FROM {table} WHERE id = ?", (item_id,))
        row = cursor.fetchone()
        if not row:
            return f"No {label.lower()} found with ID {item_id}."
        if row[0] == passenger_id:
            return f"{label} {item_id} is already booked by you."
        return f"{label} {item_id} is not available."
    finally:
        conn.close()


def _update_own(table: str, label: str, item_id: int, passenger_id: str, values: dict) -> str:
    values = {k: v for k, v in values.items() if v is not None}
    if not values:
        return "Nothing to update."
    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"UPDATE {table} SET {', '.join(f'{k} = ?' for k in values)}"
            " WHERE id = ? AND booked = 1 AND passenger_id = ?",
            (*values.values(), item_id, passenger_id),
        )
        conn.commit()
        if cursor.rowcount > 0:
            return f"{label} {item_id} successfully updated."
        return f"No {label.lower()} booking with ID {item_id} found for the current passenger."
    finally:
        conn.close()


def _cancel_own(table: str, label: str, item_id: int, passenger_id: str) -> str:
    conn = sqlite3.connect(db)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"UPDATE {table} SET booked = 0, passenger_id = NULL"
            " WHERE id = ? AND booked = 1 AND passenger_id = ?",
            (item_id, passenger_id),
        )
        conn.commit()
        if cursor.rowcount > 0:
            return f"{label} {item_id} successfully cancelled."
        return f"No {label.lower()} booking with ID {item_id} found for the current passenger."
    finally:
        conn.close()


@tool
def search_car_rentals(
    location: Optional[str] = None,
    name: Optional[str] = None,
    price_tier: Optional[str] = None,
    start_date: Optional[Union[datetime, date]] = None,
    end_date: Optional[Union[datetime, date]] = None,
    *,
    config: RunnableConfig,
) -> list[dict]:
    """
    Search for car rentals based on location, name, price tier, start date, and end date.

    Args:
        location (Optional[str]): The location of the car rental. Defaults to None.
        name (Optional[str]): The name of the car rental company. Defaults to None.
        price_tier (Optional[str]): The price tier of the car rental. Defaults to None.
        start_date (Optional[Union[datetime, date]]): The start date of the car rental. Defaults to None.
        end_date (Optional[Union[datetime, date]]): The end date of the car rental. Defaults to None.

    Returns:
        list[dict]: A list of car rental dictionaries matching the search criteria.
    """
    query = "SELECT * FROM car_rentals WHERE 1=1"
    params = []

    if location:
        query += " AND location LIKE ?"
        params.append(f"%{location}%")
    if name:
        query += " AND name LIKE ?"
        params.append(f"%{name}%")
    # For our tutorial, we will let you match on any dates and price tier.
    # (since our toy dataset doesn't have much data)
    return _search(_passenger_id(config), query, params)


@tool
def book_car_rental(rental_id: int, *, config: RunnableConfig) -> str:
    """
    Book a car rental by its ID.

    Args:
        rental_id (int): The ID of the car rental to book.

    Returns:
        str: A message indicating whether the car rental was successfully booked or not.
    """
    return _book("car_rentals", "Car rental", rental_id, _passenger_id(config))


@tool
def update_car_rental(
    rental_id: int,
    start_date: Optional[Union[datetime, date]] = None,
    end_date: Optional[Union[datetime, date]] = None,
    *,
    config: RunnableConfig,
) -> str:
    """
    Update a car rental's start and end dates by its ID.

    Args:
        rental_id (int): The ID of the car rental to update.
        start_date (Optional[Union[datetime, date]]): The new start date of the car rental. Defaults to None.
        end_date (Optional[Union[datetime, date]]): The new end date of the car rental. Defaults to None.

    Returns:
        str: A message indicating whether the car rental was successfully updated or not.
    """
    return _update_own(
        "car_rentals",
        "Car rental",
        rental_id,
        _passenger_id(config),
        {
            "start_date": start_date and _to_db_date(start_date),
            "end_date": end_date and _to_db_date(end_date),
        },
    )


@tool
def cancel_car_rental(rental_id: int, *, config: RunnableConfig) -> str:
    """
    Cancel a car rental by its ID.

    Args:
        rental_id (int): The ID of the car rental to cancel.

    Returns:
        str: A message indicating whether the car rental was successfully cancelled or not.
    """
    return _cancel_own("car_rentals", "Car rental", rental_id, _passenger_id(config))


@tool
def search_hotels(
    location: Optional[str] = None,
    name: Optional[str] = None,
    price_tier: Optional[str] = None,
    checkin_date: Optional[Union[datetime, date]] = None,
    checkout_date: Optional[Union[datetime, date]] = None,
    *,
    config: RunnableConfig,
) -> list[dict]:
    """
    Search for hotels based on location, name, price tier, check-in date, and check-out date.

    Args:
        location (Optional[str]): The location of the hotel. Defaults to None.
        name (Optional[str]): The name of the hotel. Defaults to None.
        price_tier (Optional[str]): The price tier of the hotel. Defaults to None. Examples: Midscale, Upper Midscale, Upscale, Luxury
        checkin_date (Optional[Union[datetime, date]]): The check-in date of the hotel. Defaults to None.
        checkout_date (Optional[Union[datetime, date]]): The check-out date of the hotel. Defaults to None.

    Returns:
        list[dict]: A list of hotel dictionaries matching the search criteria.
    """
    query = "SELECT * FROM hotels WHERE 1=1"
    params = []

    if location:
        query += " AND location LIKE ?"
        params.append(f"%{location}%")
    if name:
        query += " AND name LIKE ?"
        params.append(f"%{name}%")
    # For the sake of this tutorial, we will let you match on any dates and price tier.
    return _search(_passenger_id(config), query, params)


@tool
def book_hotel(hotel_id: int, *, config: RunnableConfig) -> str:
    """
    Book a hotel by its ID.

    Args:
        hotel_id (int): The ID of the hotel to book.

    Returns:
        str: A message indicating whether the hotel was successfully booked or not.
    """
    return _book("hotels", "Hotel", hotel_id, _passenger_id(config))


@tool
def update_hotel(
    hotel_id: int,
    checkin_date: Optional[Union[datetime, date]] = None,
    checkout_date: Optional[Union[datetime, date]] = None,
    *,
    config: RunnableConfig,
) -> str:
    """
    Update a hotel's check-in and check-out dates by its ID.

    Args:
        hotel_id (int): The ID of the hotel to update.
        checkin_date (Optional[Union[datetime, date]]): The new check-in date of the hotel. Defaults to None.
        checkout_date (Optional[Union[datetime, date]]): The new check-out date of the hotel. Defaults to None.

    Returns:
        str: A message indicating whether the hotel was successfully updated or not.
    """
    return _update_own(
        "hotels",
        "Hotel",
        hotel_id,
        _passenger_id(config),
        {
            "checkin_date": checkin_date and _to_db_date(checkin_date),
            "checkout_date": checkout_date and _to_db_date(checkout_date),
        },
    )


@tool
def cancel_hotel(hotel_id: int, *, config: RunnableConfig) -> str:
    """
    Cancel a hotel by its ID.

    Args:
        hotel_id (int): The ID of the hotel to cancel.

    Returns:
        str: A message indicating whether the hotel was successfully cancelled or not.
    """
    return _cancel_own("hotels", "Hotel", hotel_id, _passenger_id(config))


@tool
def search_trip_recommendations(
    location: Optional[str] = None,
    name: Optional[str] = None,
    keywords: Optional[str] = None,
    *,
    config: RunnableConfig,
) -> list[dict]:
    """
    Search for trip recommendations based on location, name, and keywords.

    Args:
        location (Optional[str]): The location of the trip recommendation. Defaults to None.
        name (Optional[str]): The name of the trip recommendation. Defaults to None.
        keywords (Optional[str]): The keywords associated with the trip recommendation. Defaults to None.

    Returns:
        list[dict]: A list of trip recommendation dictionaries matching the search criteria.
    """
    query = "SELECT * FROM trip_recommendations WHERE 1=1"
    params = []

    if location:
        query += " AND location LIKE ?"
        params.append(f"%{location}%")
    if name:
        query += " AND name LIKE ?"
        params.append(f"%{name}%")
    if keywords:
        keyword_list = keywords.split(",")
        keyword_conditions = " OR ".join(["keywords LIKE ?" for _ in keyword_list])
        query += f" AND ({keyword_conditions})"
        params.extend([f"%{keyword.strip()}%" for keyword in keyword_list])

    return _search(_passenger_id(config), query, params)


@tool
def book_excursion(recommendation_id: int, *, config: RunnableConfig) -> str:
    """
    Book an excursion by its recommendation ID.

    Args:
        recommendation_id (int): The ID of the trip recommendation to book.

    Returns:
        str: A message indicating whether the trip recommendation was successfully booked or not.
    """
    return _book(
        "trip_recommendations", "Trip recommendation", recommendation_id, _passenger_id(config)
    )


@tool
def update_excursion(recommendation_id: int, details: str, *, config: RunnableConfig) -> str:
    """
    Update a trip recommendation's details by its ID.

    Args:
        recommendation_id (int): The ID of the trip recommendation to update.
        details (str): The new details of the trip recommendation.

    Returns:
        str: A message indicating whether the trip recommendation was successfully updated or not.
    """
    return _update_own(
        "trip_recommendations",
        "Trip recommendation",
        recommendation_id,
        _passenger_id(config),
        {"details": details},
    )


@tool
def cancel_excursion(recommendation_id: int, *, config: RunnableConfig) -> str:
    """
    Cancel a trip recommendation by its ID.

    Args:
        recommendation_id (int): The ID of the trip recommendation to cancel.

    Returns:
        str: A message indicating whether the trip recommendation was successfully cancelled or not.
    """
    return _cancel_own(
        "trip_recommendations", "Trip recommendation", recommendation_id, _passenger_id(config)
    )


def web_search_tools() -> list:
    # Fixed: TavilySearchResults (langchain_community) is deprecated; use langchain-tavily.
    # Optional, so the bot still runs without a Tavily key.
    if not os.environ.get("TAVILY_API_KEY"):
        return []
    from langchain_tavily import TavilySearch

    return [TavilySearch(max_results=1)]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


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


def _print_event(event: dict, _printed: set, max_length=1500):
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


def _has_output(result) -> bool:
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
            state = {**state, "user_info": _passenger_id(config)}
        for _ in range(3):
            result = self.runnable.invoke(state)
            # If the LLM happens to return an empty response, we will re-prompt it
            # for an actual response.
            if _has_output(result):
                break
            messages = state["messages"] + [("user", "Respond with a real output.")]
            state = {**state, "messages": messages}
        return {"messages": result}


def make_llm(model: str) -> ChatAnthropic:
    # Fixed: claude-3-sonnet-20240229 is retired, and the API now rejects
    # sampling parameters such as temperature, so none are sent.
    return ChatAnthropic(model=model, max_tokens=16000)


def user_info(state: dict):
    return {"user_info": fetch_user_flight_information.invoke({})}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="minutes")


# ---------------------------------------------------------------------------
# Parts 1-3: one assistant with all tools
# ---------------------------------------------------------------------------


class Part1State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class Part23State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str


assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful customer support assistant for Swiss Airlines. "
            " Use the provided tools to search for flights, company policies, and other information to assist the user's queries. "
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            " If a search comes up empty, expand your search before giving up."
            "\n\nCurrent user:\n<User>\n{user_info}\n</User>"
            "\nCurrent time: {time}.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)

# "Read"-only tools (such as retrievers) don't need a user confirmation to use
safe_tools = [
    fetch_user_flight_information,
    search_flights,
    lookup_policy,
    search_car_rentals,
    search_hotels,
    search_trip_recommendations,
]

# These tools all change the user's reservations.
# The user has the right to control what decisions are made
sensitive_tools = [
    update_ticket_to_new_flight,
    cancel_ticket,
    book_car_rental,
    update_car_rental,
    cancel_car_rental,
    book_hotel,
    update_hotel,
    cancel_hotel,
    book_excursion,
    update_excursion,
    cancel_excursion,
]


def build_part_1(llm: ChatAnthropic):
    """Zero-shot agent: every tool runs without confirmation."""
    tools = web_search_tools() + safe_tools + sensitive_tools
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
    tools = web_search_tools() + safe_tools + sensitive_tools
    runnable = assistant_prompt | llm.bind_tools(tools)

    builder = StateGraph(Part23State)
    # The fetch_user_info node runs first, so the assistant sees the user's
    # flight information without having to take an action
    builder.add_node("fetch_user_info", user_info)
    builder.add_edge(START, "fetch_user_info")
    builder.add_node("assistant", Assistant(runnable))
    builder.add_node("tools", create_tool_node_with_fallback(tools))
    builder.add_edge("fetch_user_info", "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile(checkpointer=InMemorySaver(), interrupt_before=["tools"])


def build_part_3(llm: ChatAnthropic):
    """Only pause before tools that change a booking."""
    part_3_safe_tools = web_search_tools() + safe_tools
    sensitive_tool_names = {t.name for t in sensitive_tools}
    # The router below looks at a single tool call, so parallel calls are turned off.
    # Our LLM doesn't have to know which nodes it has to route to. In its 'mind', it's just invoking functions.
    runnable = assistant_prompt | llm.bind_tools(
        part_3_safe_tools + sensitive_tools, parallel_tool_calls=False
    )

    builder = StateGraph(Part23State)
    builder.add_node("fetch_user_info", user_info)
    builder.add_edge(START, "fetch_user_info")
    builder.add_node("assistant", Assistant(runnable))
    builder.add_node("safe_tools", create_tool_node_with_fallback(part_3_safe_tools))
    builder.add_node("sensitive_tools", create_tool_node_with_fallback(sensitive_tools))
    builder.add_edge("fetch_user_info", "assistant")

    def route_tools(state: Part23State):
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


# ---------------------------------------------------------------------------
# Part 4: primary assistant delegating to specialized assistants
# ---------------------------------------------------------------------------


def update_dialog_stack(left: list[str], right: Optional[str]) -> list[str]:
    """Push or pop the state."""
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return left + [right]


class Part4State(TypedDict):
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


flight_booking_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialized assistant for handling flight updates. "
            " The primary assistant delegates work to you whenever the user needs help updating their bookings. "
            "Confirm the updated flight details with the customer and inform them of any additional fees. "
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            "If you need more information or the customer changes their mind, escalate the task back to the main assistant."
            " Remember that a booking isn't completed until after the relevant tool has successfully been used."
            "\n\nCurrent user flight information:\n<Flights>\n{user_info}\n</Flights>"
            "\nCurrent time: {time}."
            "\n\nIf the user needs help, and none of your tools are appropriate for it, then"
            ' "CompleteOrEscalate" the dialog to the host assistant. Do not waste the user\'s time. Do not make up invalid tools or functions.',
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)

book_hotel_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialized assistant for handling hotel bookings. "
            "The primary assistant delegates work to you whenever the user needs help booking a hotel. "
            "Search for available hotels based on the user's preferences and confirm the booking details with the customer. "
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            "If you need more information or the customer changes their mind, escalate the task back to the main assistant."
            " Remember that a booking isn't completed until after the relevant tool has successfully been used."
            "\nCurrent time: {time}."
            '\n\nIf the user needs help, and none of your tools are appropriate for it, then "CompleteOrEscalate" the dialog to the host assistant.'
            " Do not waste the user's time. Do not make up invalid tools or functions."
            "\n\nSome examples for which you should CompleteOrEscalate:\n"
            " - 'what's the weather like this time of year?'\n"
            " - 'nevermind i think I'll book separately'\n"
            " - 'i need to figure out transportation while i'm there'\n"
            " - 'Oh wait i haven't booked my flight yet i'll do that first'\n"
            " - 'Hotel booking confirmed'",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)

book_car_rental_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialized assistant for handling car rental bookings. "
            "The primary assistant delegates work to you whenever the user needs help booking a car rental. "
            "Search for available car rentals based on the user's preferences and confirm the booking details with the customer. "
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            "If you need more information or the customer changes their mind, escalate the task back to the main assistant."
            " Remember that a booking isn't completed until after the relevant tool has successfully been used."
            "\nCurrent time: {time}."
            "\n\nIf the user needs help, and none of your tools are appropriate for it, then "
            '"CompleteOrEscalate" the dialog to the host assistant. Do not waste the user\'s time. Do not make up invalid tools or functions.'
            "\n\nSome examples for which you should CompleteOrEscalate:\n"
            " - 'what's the weather like this time of year?'\n"
            " - 'What flights are available?'\n"
            " - 'nevermind i think I'll book separately'\n"
            " - 'Oh wait i haven't booked my flight yet i'll do that first'\n"
            " - 'Car rental booking confirmed'",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)

book_excursion_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialized assistant for handling trip recommendations. "
            "The primary assistant delegates work to you whenever the user needs help booking a recommended trip. "
            "Search for available trip recommendations based on the user's preferences and confirm the booking details with the customer. "
            "If you need more information or the customer changes their mind, escalate the task back to the main assistant."
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            " Remember that a booking isn't completed until after the relevant tool has successfully been used."
            "\nCurrent time: {time}."
            '\n\nIf the user needs help, and none of your tools are appropriate for it, then "CompleteOrEscalate" the dialog to the host assistant. Do not waste the user\'s time. Do not make up invalid tools or functions.'
            "\n\nSome examples for which you should CompleteOrEscalate:\n"
            " - 'nevermind i think I'll book separately'\n"
            " - 'i need to figure out transportation while i'm there'\n"
            " - 'Oh wait i haven't booked my flight yet i'll do that first'\n"
            " - 'Excursion booking confirmed!'",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)

primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful customer support assistant for Swiss Airlines. "
            "Your primary role is to search for flight information and company policies to answer customer queries. "
            "If a customer requests to update or cancel a flight, book a car rental, book a hotel, or get trip recommendations, "
            "delegate the task to the appropriate specialized assistant by invoking the corresponding tool. You are not able to make these types of changes yourself."
            " Only the specialized assistants are given permission to do this for the user."
            "The user is not aware of the different specialized assistants, so do not mention them; just quietly delegate through function calls. "
            "Provide detailed information to the customer, and always double-check the database before concluding that information is unavailable. "
            " When searching, be persistent. Expand your query bounds if the first search returns no results. "
            " If a search comes up empty, expand your search before giving up."
            "\n\nCurrent user flight information:\n<Flights>\n{user_info}\n</Flights>"
            "\nCurrent time: {time}.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=_now)


def create_entry_node(assistant_name: str, new_dialog_state: str) -> Callable:
    def entry_node(state: Part4State) -> dict:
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
def pop_dialog_state(state: Part4State) -> dict:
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
    specialist_safe_tools: list,
    specialist_sensitive_tools: list,
) -> None:
    """Add entry node, assistant, tool nodes and routing for one specialized assistant.

    The notebook repeats this block once per assistant; it's identical apart from names.
    """
    builder.add_node(f"enter_{name}", create_entry_node(assistant_name, name))
    builder.add_node(name, Assistant(runnable))
    builder.add_edge(f"enter_{name}", name)
    builder.add_node(f"{name}_safe_tools", create_tool_node_with_fallback(specialist_safe_tools))
    builder.add_node(
        f"{name}_sensitive_tools", create_tool_node_with_fallback(specialist_sensitive_tools)
    )
    safe_toolnames = {t.name for t in specialist_safe_tools}

    def route(state: Part4State):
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


def build_part_4(llm: ChatAnthropic):
    """A primary assistant that delegates to specialized assistants."""

    def bind(prompt, tools):
        # Routing assumes one tool call per turn, so parallel calls are turned off
        return prompt | llm.bind_tools(tools, parallel_tool_calls=False)

    specialists = [
        # name, display name, prompt, safe tools, sensitive tools
        (
            "update_flight",
            "Flight Updates & Booking Assistant",
            flight_booking_prompt,
            [search_flights],
            [update_ticket_to_new_flight, cancel_ticket],
        ),
        (
            "book_car_rental",
            "Car Rental Assistant",
            book_car_rental_prompt,
            [search_car_rentals],
            [book_car_rental, update_car_rental, cancel_car_rental],
        ),
        (
            "book_hotel",
            "Hotel Booking Assistant",
            book_hotel_prompt,
            [search_hotels],
            [book_hotel, update_hotel, cancel_hotel],
        ),
        (
            "book_excursion",
            "Trip Recommendation Assistant",
            book_excursion_prompt,
            [search_trip_recommendations],
            [book_excursion, update_excursion, cancel_excursion],
        ),
    ]

    builder = StateGraph(Part4State)
    builder.add_node("fetch_user_info", user_info)
    builder.add_edge(START, "fetch_user_info")

    for name, assistant_name, prompt, s_safe, s_sensitive in specialists:
        runnable = bind(prompt, s_safe + s_sensitive + [CompleteOrEscalate])
        _add_specialist(builder, name, assistant_name, runnable, s_safe, s_sensitive)

    builder.add_node("leave_skill", pop_dialog_state)
    builder.add_edge("leave_skill", "primary_assistant")

    # The top-level assistant performs general Q&A and delegates specialized tasks to other assistants.
    # The task delegation is a simple form of semantic routing / does simple intent detection
    primary_assistant_tools = web_search_tools() + [search_flights, lookup_policy]
    assistant_runnable = bind(
        primary_assistant_prompt,
        primary_assistant_tools
        + [ToFlightBookingAssistant, ToBookCarRental, ToHotelBookingAssistant, ToBookExcursion],
    )
    builder.add_node("primary_assistant", Assistant(assistant_runnable))
    builder.add_node(
        "primary_assistant_tools", create_tool_node_with_fallback(primary_assistant_tools)
    )

    transfers = {
        ToFlightBookingAssistant.__name__: "enter_update_flight",
        ToBookCarRental.__name__: "enter_book_car_rental",
        ToHotelBookingAssistant.__name__: "enter_book_hotel",
        ToBookExcursion.__name__: "enter_book_excursion",
    }

    def route_primary_assistant(state: Part4State):
        route = tools_condition(state)
        if route == END:
            return END
        tool_calls = state["messages"][-1].tool_calls
        if tool_calls:
            return transfers.get(tool_calls[0]["name"], "primary_assistant_tools")
        raise ValueError("Invalid route")

    # The assistant can route to one of the delegated assistants,
    # directly use a tool, or directly respond to the user
    builder.add_conditional_edges(
        "primary_assistant",
        route_primary_assistant,
        [*transfers.values(), "primary_assistant_tools", END],
    )
    builder.add_edge("primary_assistant_tools", "primary_assistant")

    # Each delegated workflow can directly respond to the user
    # When the user responds, we want to return to the currently active workflow
    def route_to_workflow(
        state: Part4State,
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

    builder.add_conditional_edges("fetch_user_info", route_to_workflow)

    return builder.compile(
        checkpointer=InMemorySaver(),
        # Let the user approve or deny the use of sensitive tools
        interrupt_before=[f"{name}_sensitive_tools" for name, *_ in specialists],
    )


BUILDERS = {1: build_part_1, 2: build_part_2, 3: build_part_3, 4: build_part_4}


# ---------------------------------------------------------------------------
# Running a conversation
# ---------------------------------------------------------------------------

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


def _ask(prompt: str, default: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return default


def run_turn(graph, question: str, config: dict, _printed: set, auto_approve: bool) -> None:
    events = graph.stream({"messages": ("user", question)}, config, stream_mode="values")
    for event in events:
        _print_event(event, _printed)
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
            _print_event(event, _printed)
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
    parser.add_argument("--part", type=int, choices=sorted(BUILDERS), default=4, help="tutorial graph to run (default: 4)")
    parser.add_argument("--demo", action="store_true", help="replay the tutorial questions instead of chatting")
    parser.add_argument("--yes", action="store_true", help="auto-approve sensitive actions (useful with --demo)")
    parser.add_argument("--reset", action="store_true", help="restore the database from the backup and shift dates to now")
    parser.add_argument("--passenger", default=DEFAULT_PASSENGER, help=f"passenger ID (default: {DEFAULT_PASSENGER!r})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default: {DEFAULT_MODEL})")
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
