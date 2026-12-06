"""Flight tools: the user's tickets, flight search, rebooking and cancellation."""

from datetime import date, datetime, timezone
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from ..db import connect, to_db_time
from .common import passenger_id as get_passenger_id


@tool
def fetch_user_flight_information(config: RunnableConfig) -> list[dict]:
    """Fetch all tickets for the user along with corresponding flight information and seat assignments.

    Returns:
        A list of dictionaries where each dictionary contains the ticket details,
        associated flight details, and the seat assignments for each ticket belonging to the user.
    """
    passenger_id = get_passenger_id(config)

    conn = connect()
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
    conn = connect()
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
        params.append(to_db_time(start_time))

    if end_time:
        query += " AND scheduled_departure <= ?"
        params.append(to_db_time(end_time, end_of_day=True))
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
    passenger_id = get_passenger_id(config)

    conn = connect()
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
    passenger_id = get_passenger_id(config)
    conn = connect()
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
