"""Excursion (trip recommendation) tools."""

from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from .common import book_item, cancel_own_item, passenger_id, search_items, update_own_item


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

    return search_items(passenger_id(config), query, params)


@tool
def book_excursion(recommendation_id: int, *, config: RunnableConfig) -> str:
    """
    Book an excursion by its recommendation ID.

    Args:
        recommendation_id (int): The ID of the trip recommendation to book.

    Returns:
        str: A message indicating whether the trip recommendation was successfully booked or not.
    """
    return book_item(
        "trip_recommendations", "Trip recommendation", recommendation_id, passenger_id(config)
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
    return update_own_item(
        "trip_recommendations",
        "Trip recommendation",
        recommendation_id,
        passenger_id(config),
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
    return cancel_own_item(
        "trip_recommendations", "Trip recommendation", recommendation_id, passenger_id(config)
    )
