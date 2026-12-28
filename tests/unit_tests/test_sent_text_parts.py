"""A text part goes out without the keys that only LangChain reads.

``create_text_block`` gives each block an ``id`` and puts any keyword it does not know
in ``extras``. LangChain builds MCP tool results with it. The tests patch only the
transport.
"""

import copy
import json
from typing import Any

import litellm
import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.content import create_text_block

from langchain_litellm.chat_models import ChatLiteLLM, ChatLiteLLMRouter
from tests.utils import (
    chat_completion_events,
    chat_completion_reply,
    claude_search_reply,
    serve_http,
    whole_reply,
)

USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
CALL = {"name": "read_file", "args": {"file_path": "/x"}, "id": "call_A"}
CLAUDE = "anthropic/claude-sonnet-4-5"


def _model(kind: str) -> ChatLiteLLM:
    if kind == "base":
        return ChatLiteLLM(model="openai/gpt-4o-mini", api_key="k")
    deployment = {"model": "openai/gpt-4o-mini", "api_key": "k"}
    router = litellm.Router(
        model_list=[{"model_name": "g", "litellm_params": deployment}]
    )
    return ChatLiteLLMRouter(router=router, model_name="g")


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
@pytest.mark.parametrize("kind", ["base", "router"])
async def test_every_role_sends_only_the_type_and_text_of_a_text_block(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str
) -> None:
    """Fireworks refuses a key that it does not know.

    langchain-openai stores a reply's text with the provider's own id, and
    langchain-google-genai stores one with a signature in ``extras``.
    """
    reply = create_text_block("Reading.", id="msg_1", signature="Eq0W")
    thread = [
        SystemMessage(content_blocks=[create_text_block("Be brief.")]),
        HumanMessage(content_blocks=[create_text_block("Read it.")]),
        AIMessage(content_blocks=[reply], tool_calls=[CALL]),
        ToolMessage(
            content_blocks=[create_text_block("contents")], tool_call_id="call_A"
        ),
    ]
    events = chat_completion_events("ok", USAGE)
    requests = serve_http(monkeypatch, chat_completion_reply("ok"), events)

    await whole_reply(_model(kind), method, thread)

    sent = json.loads(requests[-1].content)["messages"]
    assert [message["content"] for message in sent] == [
        [{"type": "text", "text": "Be brief."}],
        [{"type": "text", "text": "Read it."}],
        [{"type": "text", "text": "Reading."}],
        [{"type": "text", "text": "contents"}],
    ]


@pytest.mark.parametrize(
    ("model", "body", "breakpoint_key"),
    [
        pytest.param(
            CLAUDE,
            claude_search_reply(),
            {"cache_control": {"type": "ephemeral"}},
            id="claude",
        ),
        pytest.param(
            "openai/gpt-5.6",
            chat_completion_reply("ok"),
            {"prompt_cache_breakpoint": {"mode": "explicit"}},
            id="openai",
        ),
    ],
)
def test_a_text_block_keeps_its_cache_breakpoint(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    body: dict[str, Any],
    breakpoint_key: dict[str, Any],
) -> None:
    requests = serve_http(monkeypatch, body)
    block = {**create_text_block("Question."), **breakpoint_key}

    ChatLiteLLM(model=model, api_key="k").invoke([HumanMessage([block])])

    sent = json.loads(requests[-1].content)["messages"]
    assert sent[0]["content"] == [
        {"type": "text", "text": "Question.", **breakpoint_key}
    ]


def test_a_request_leaves_the_callers_text_blocks_as_they_were(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same history can go to Claude next, which reads ``cache_control``.

    On the OpenAI route litellm deletes that key from the parts that it is given.
    """
    message = HumanMessage(
        [
            dict(create_text_block("Question.", signature="Eq0W")),
            {
                "type": "text",
                "text": "Document.",
                "cache_control": {"type": "ephemeral"},
            },
        ]
    )
    before = copy.deepcopy(message)
    serve_http(monkeypatch, chat_completion_reply("ok"))

    _model("base").invoke([message])

    assert message == before


def test_a_saved_claude_thread_keeps_its_thinking_after_an_mcp_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The digest stored with that thinking covers the ``id`` of the tool result."""
    result = {"type": "text", "text": "contents", "id": "lc_1"}
    thinking = {
        "type": "thinking",
        "thinking": "Think.",
        "signature": "sig-1",
        "origin": "4aa6cabbbc815dc3",
        "prefix": "bd5d76ab3ce63faf",
    }
    thread = [
        HumanMessage("Question 1."),
        AIMessage("", tool_calls=[CALL]),
        ToolMessage([result], tool_call_id="call_A"),
        AIMessage("Everest.", additional_kwargs={"thinking_blocks": [thinking]}),
        HumanMessage("Question 2."),
    ]
    requests = serve_http(monkeypatch, claude_search_reply())

    ChatLiteLLM(model=CLAUDE, api_key="k", api_base="https://api.anthropic.com").invoke(
        thread
    )

    answer = json.loads(requests[-1].content)["messages"][3]
    assert answer["content"][0].get("signature") == "sig-1"
