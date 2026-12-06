"""Drive the Streamlit UI headlessly with a scripted fake model (no API calls)."""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from customer_support_bot import assistant, db  # noqa: E402

UI = str(Path(assistant.__file__).with_name("ui.py"))
PASSENGER = "3442 587242"


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies: AIMessage):
    return lambda model=None: ScriptedModel(messages=iter(replies))


def tool_call(name: str, args: dict, id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def make(*replies):
        monkeypatch.setattr(assistant, "make_llm", scripted(*replies))
        at = AppTest.from_file(UI, default_timeout=60)
        at.run()
        assert not at.exception
        return at

    return make


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def hotel_owner(hotel_id: int):
    conn = db.connect()
    (owner,) = conn.execute("SELECT passenger_id FROM hotels WHERE id = ?", (hotel_id,)).fetchone()
    conn.close()
    return owner


def test_approve_booking_part_3(app):
    at = app(
        tool_call("search_hotels", {"location": "Zurich"}, "call_1"),
        tool_call("book_hotel", {"hotel_id": 5}, "call_2"),
        AIMessage(content="Your hotel is booked."),
    )
    at.selectbox[0].set_value(3).run()
    at.chat_input[0].set_value("Book me a hotel in Zurich").run()
    assert not at.exception, at.exception

    # Paused before the sensitive tool, input disabled until a decision
    assert any("wants to make a change" in m.value for m in at.markdown)
    assert at.chat_input[0].disabled
    assert hotel_owner(5) is None

    button(at, "Approve").click().run()
    assert not at.exception, at.exception
    assert hotel_owner(5) == PASSENGER
    assert any("Your hotel is booked." in m.value for m in at.markdown)
    assert not at.chat_input[0].disabled


def test_deny_booking_part_3(app):
    at = app(
        tool_call("book_hotel", {"hotel_id": 6}, "call_1"),
        AIMessage(content="No problem, I won't book it."),
    )
    at.selectbox[0].set_value(3).run()
    at.chat_input[0].set_value("Book hotel 6").run()
    reason = next(t for t in at.text_input if t.label == "Reason for denying")
    reason.set_value("Too expensive").run()
    button(at, "Deny").click().run()
    assert not at.exception, at.exception
    assert hotel_owner(6) is None
    assert any("won't book it" in m.value for m in at.markdown)


def test_part_4_handoff_shows_active_assistant(app):
    at = app(
        tool_call(
            "ToHotelBookingAssistant",
            {"location": "Basel", "checkin_date": "2030-01-01", "checkout_date": "2030-01-02", "request": ""},
            "call_1",
        ),
        AIMessage(content="Which hotel would you like?"),
    )
    at.chat_input[0].set_value("I need a hotel in Basel").run()
    assert not at.exception, at.exception
    assert any("active: **book_hotel**" in c.value for c in at.caption)
    assert any("Which hotel would you like?" in m.value for m in at.markdown)
