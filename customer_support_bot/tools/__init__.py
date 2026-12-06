"""Tools the assistants can call, grouped by whether they need user approval."""

import os

from .cars import book_car_rental, cancel_car_rental, search_car_rentals, update_car_rental
from .excursions import (
    book_excursion,
    cancel_excursion,
    search_trip_recommendations,
    update_excursion,
)
from .flights import (
    cancel_ticket,
    fetch_user_flight_information,
    search_flights,
    update_ticket_to_new_flight,
)
from .hotels import book_hotel, cancel_hotel, search_hotels, update_hotel
from .policy import lookup_policy


def web_search_tools() -> list:
    # Fixed: TavilySearchResults (langchain_community) is deprecated; use langchain-tavily.
    # Optional, so the bot still runs without a Tavily key.
    if not os.environ.get("TAVILY_API_KEY"):
        return []
    from langchain_tavily import TavilySearch

    return [TavilySearch(max_results=1)]


# "Read"-only tools (such as retrievers) don't need a user confirmation to use
SAFE_TOOLS = [
    fetch_user_flight_information,
    search_flights,
    lookup_policy,
    search_car_rentals,
    search_hotels,
    search_trip_recommendations,
]

# These tools all change the user's reservations.
# The user has the right to control what decisions are made
SENSITIVE_TOOLS = [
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
