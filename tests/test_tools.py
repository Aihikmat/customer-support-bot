from datetime import datetime, timedelta, timezone

from customer_support_bot import db
from customer_support_bot.tools import (
    book_hotel,
    cancel_hotel,
    cancel_ticket,
    fetch_user_flight_information,
    search_flights,
    search_hotels,
    update_hotel,
    update_ticket_to_new_flight,
)

ALICE = {"configurable": {"passenger_id": "3442 587242"}}
BOB = {"configurable": {"passenger_id": "8149 604011"}}


def _first_flight_after(delta: timedelta) -> int:
    start = datetime.now(timezone.utc) + delta
    return search_flights.invoke({"start_time": start.isoformat(), "limit": 1})[0]["flight_id"]


def test_dates_are_shifted_to_the_present():
    flights = fetch_user_flight_information.invoke({}, config=ALICE)
    departures = [datetime.fromisoformat(f["scheduled_departure"]) for f in flights]
    assert any(d > datetime.now(timezone.utc) for d in departures)


def test_tool_schemas_hide_config():
    assert list(book_hotel.args) == ["hotel_id"]
    assert "config" not in update_ticket_to_new_flight.args


def test_search_flights_by_date_range():
    day = (datetime.now(timezone.utc) + timedelta(days=7)).date()
    results = search_flights.invoke({"start_time": day.isoformat(), "end_time": day.isoformat()})
    assert results
    assert all(r["scheduled_departure"].startswith(day.isoformat()) for r in results)


def test_rebook_replaces_one_leg_and_keeps_it_visible():
    flights = fetch_user_flight_information.invoke({}, config=ALICE)
    ticket, old = flights[0]["ticket_no"], flights[0]["flight_id"]
    new = _first_flight_after(timedelta(days=7))

    reply = update_ticket_to_new_flight.invoke({"ticket_no": ticket, "new_flight_id": new}, config=ALICE)
    assert "several flights" in reply

    soon = _first_flight_after(timedelta(minutes=0))
    reply = update_ticket_to_new_flight.invoke(
        {"ticket_no": ticket, "new_flight_id": soon, "old_flight_id": old}, config=ALICE
    )
    assert reply.startswith("Not permitted")

    reply = update_ticket_to_new_flight.invoke(
        {"ticket_no": ticket, "new_flight_id": new, "old_flight_id": old}, config=BOB
    )
    assert "not the owner" in reply

    reply = update_ticket_to_new_flight.invoke(
        {"ticket_no": ticket, "new_flight_id": new, "old_flight_id": old}, config=ALICE
    )
    assert reply == "Ticket successfully updated to new flight."
    ids = [f["flight_id"] for f in fetch_user_flight_information.invoke({}, config=ALICE)]
    assert new in ids and old not in ids and len(ids) == len(flights)


def test_bookings_belong_to_the_passenger():
    assert book_hotel.invoke({"hotel_id": 3}, config=ALICE) == "Hotel 3 successfully booked."
    assert book_hotel.invoke({"hotel_id": 3}, config=BOB) == "Hotel 3 is not available."
    assert "No hotel booking" in cancel_hotel.invoke({"hotel_id": 3}, config=BOB)
    assert "No hotel booking" in update_hotel.invoke({"hotel_id": 3, "checkin_date": "2030-01-01"}, config=BOB)

    [hotel] = [h for h in search_hotels.invoke({}, config=BOB) if h["id"] == 3]
    assert hotel["booked"] == 1 and hotel["booked_by_you"] is False and "passenger_id" not in hotel

    assert cancel_hotel.invoke({"hotel_id": 3}, config=ALICE) == "Hotel 3 successfully cancelled."


def test_cancel_ticket_removes_all_rows():
    ticket = fetch_user_flight_information.invoke({}, config=ALICE)[0]["ticket_no"]
    assert "not the owner" in cancel_ticket.invoke({"ticket_no": ticket}, config=BOB)
    assert cancel_ticket.invoke({"ticket_no": ticket}, config=ALICE) == "Ticket successfully cancelled."

    conn = db.connect()
    for table in ("tickets", "ticket_flights", "boarding_passes"):
        (count,) = conn.execute(f"SELECT count(*) FROM {table} WHERE ticket_no = ?", (ticket,)).fetchone()
        assert count == 0, table
    conn.close()
