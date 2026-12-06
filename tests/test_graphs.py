import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage

from customer_support_bot.assistant import has_output
from customer_support_bot.graphs import BUILDERS


@pytest.mark.parametrize("part", sorted(BUILDERS))
def test_graphs_build(part):
    llm = ChatAnthropic(model="claude-sonnet-5-5", api_key="test")
    graph = BUILDERS[part](llm)
    assert graph.get_graph().nodes


def test_has_output_skips_thinking_blocks():
    thinking = {"type": "thinking", "thinking": ""}
    assert has_output(AIMessage(content=[thinking, {"type": "text", "text": "Hi"}]))
    assert not has_output(AIMessage(content=[thinking]))
    assert not has_output(AIMessage(content=""))
