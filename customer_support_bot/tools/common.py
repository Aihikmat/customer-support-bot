"""Helpers shared by the tools.

Hotels, car rentals and excursions share the same shape: search, book, update,
cancel. Bookings are tied to the signed-in passenger: you can only book a free
item, and only change or cancel your own bookings.
"""

from langchain_core.runnables import RunnableConfig

from ..db import connect


def passenger_id(config: RunnableConfig) -> str:
    configuration = config.get("configurable", {})
    passenger_id = configuration.get("passenger_id", None)
    if not passenger_id:
        raise ValueError("No passenger ID configured.")
    return passenger_id


def search_items(passenger_id: str, query: str, params: list) -> list[dict]:
    conn = connect()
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


def book_item(table: str, label: str, item_id: int, passenger_id: str) -> str:
    conn = connect()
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


def update_own_item(table: str, label: str, item_id: int, passenger_id: str, values: dict) -> str:
    values = {k: v for k, v in values.items() if v is not None}
    if not values:
        return "Nothing to update."
    conn = connect()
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


def cancel_own_item(table: str, label: str, item_id: int, passenger_id: str) -> str:
    conn = connect()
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
