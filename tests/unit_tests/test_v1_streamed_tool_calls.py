"""A reply streamed under ``output_version="v1"`` keeps its text and its calls apart.

langchain-core stores such a reply as numbered blocks and joins two chunks' blocks that
share a number, whatever their types. It numbers text from 0, and a provider numbers
its tool calls from 0 too. The tests patch only the transport.
"""

import json
from typing import Any

import httpx
import litellm
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai.types.chat import ChatCompletionChunk
from pydantic import TypeAdapter

from langchain_litellm.chat_models import ChatLiteLLM, ChatLiteLLMRouter
from tests.utils import (
    chat_completion_reply,
    claude_events,
    claude_search_reply,
    serve_http,
    whole_reply,
)

VALID = '{"file_path": "/x"}'
MALFORMED = '{"file_path": /x}'
LOOKING = {"type": "text", "text": "Looking."}
CALL = {"name": "read_file", "args": {"file_path": "/x"}, "id": "call_A"}
QUESTION = HumanMessage("Question 1.")
ANSWER = ToolMessage("contents", tool_call_id="call_A")
KINDS = ["base", "router"]
STREAMS = ["stream", "astream"]


def _model(kind: str, **kwargs: Any) -> ChatLiteLLM:
    if kind == "base":
        return ChatLiteLLM(model="openai/gpt-4o-mini", api_key="k", **kwargs)
    deployment = {"model": "openai/gpt-4o-mini", "api_key": "k"}
    router = litellm.Router(
        model_list=[{"model_name": "g", "litellm_params": deployment}]
    )
    return ChatLiteLLMRouter(router=router, model_name="g", **kwargs)


def _claude(**kwargs: Any) -> ChatLiteLLM:
    return ChatLiteLLM(
        model="anthropic/claude-sonnet-4-5",
        api_key="k",
        api_base="https://api.anthropic.com",
        **kwargs,
    )


def _call(number: int, call_id: str, arguments: str) -> list[dict[str, Any]]:
    """A call's deltas as OpenAI streams them: its name, then its arguments in parts."""
    named = {
        "id": call_id,
        "type": "function",
        "function": {"name": "read_file", "arguments": ""},
    }
    parts: list[dict[str, Any]] = [
        named,
        {"function": {"arguments": arguments[:9]}},
        {"function": {"arguments": arguments[9:]}},
    ]
    return [{"tool_calls": [{"index": number, **part}]} for part in parts]


def _events(*deltas: dict[str, Any]) -> list[dict[str, Any]]:
    """The deltas as Chat Completions chunks, checked by the openai SDK."""
    choices: list[dict[str, Any]] = [
        *({"index": 0, "delta": delta, "finish_reason": None} for delta in deltas),
        {"index": 0, "delta": {}, "finish_reason": "tool_calls"},
    ]
    events = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [choice],
        }
        for choice in choices
    ]
    TypeAdapter(list[ChatCompletionChunk]).validate_python(events)
    return events


def _stored(message: Any) -> list[dict[str, Any]]:
    """The stored blocks, without the numbers langchain-core joined them by."""
    return [
        {key: value for key, value in block.items() if key != "index"}
        for block in message.content
    ]


def _stored_call(call_id: str) -> dict[str, Any]:
    return {**CALL, "type": "tool_call", "id": call_id}


def _sent(requests: list[httpx.Request]) -> dict[str, Any]:
    """The reply to the first question as the last request carries it."""
    return json.loads(requests[-1].content)["messages"][1]


@pytest.mark.parametrize("method", STREAMS)
@pytest.mark.parametrize("kind", KINDS)
async def test_each_part_of_a_streamed_reply_is_stored_in_its_own_block(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str
) -> None:
    events = _events(
        {"role": "assistant", "content": None, "reasoning_content": "Read both."},
        {"content": "Looking."},
        *_call(0, "call_A", VALID),
        *_call(1, "call_B", VALID),
    )
    serve_http(monkeypatch, chat_completion_reply("ok"), events)

    reply: Any = await whole_reply(_model(kind, output_version="v1"), method)

    assert _stored(reply) == [
        {"type": "reasoning", "reasoning": "Read both."},
        LOOKING,
        _stored_call("call_A"),
        _stored_call("call_B"),
    ]
    assert [call["index"] for call in reply.tool_call_chunks] == [0, 1]


async def test_a_call_that_opens_beside_text_does_not_break_the_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One delta may carry both, and later deltas the rest of each call's arguments."""
    opening, *rest = _call(0, "call_A", VALID)
    events = _events(
        {"role": "assistant", "content": "Looking.", **opening},
        *rest,
        *_call(1, "call_B", VALID),
    )
    serve_http(monkeypatch, chat_completion_reply("ok"), events)

    reply = await whole_reply(_model("base", output_version="v1"), "stream")

    assert _stored(reply) == [LOOKING, _stored_call("call_A"), _stored_call("call_B")]


async def test_text_that_follows_several_calls_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude streams its web searches as calls, then the answer drawn from them."""
    body = claude_search_reply("height", "name")
    serve_http(monkeypatch, body, claude_events(body))

    reply = await whole_reply(_claude(output_version="v1"), "stream")

    assert reply.text == "Everest."


@pytest.mark.parametrize(
    ("text", "arguments", "parts"),
    [
        pytest.param("Looking.", VALID, [LOOKING], id="valid-call"),
        pytest.param("Looking.", MALFORMED, [LOOKING], id="malformed-call"),
        pytest.param(None, MALFORMED, [], id="malformed-call-alone"),
    ],
)
@pytest.mark.parametrize("method", STREAMS)
@pytest.mark.parametrize("kind", KINDS)
async def test_the_next_request_carries_only_the_text_of_a_v1_reply(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    method: str,
    text: str | None,
    arguments: str,
    parts: list[dict[str, Any]],
) -> None:
    """Providers refuse a block type or a key that they do not know."""
    events = _events(
        {"role": "assistant", "content": text}, *_call(0, "call_A", arguments)
    )
    requests = serve_http(monkeypatch, chat_completion_reply("ok"), events)
    llm = _model(kind, output_version="v1")

    reply = await whole_reply(llm, method, [QUESTION])
    await whole_reply(llm, method, [QUESTION, reply, ANSWER])

    assert (_sent(requests).get("content") or []) == parts


@pytest.mark.parametrize("arguments", [VALID, MALFORMED], ids=["valid", "malformed"])
@pytest.mark.parametrize("method", STREAMS)
@pytest.mark.parametrize("kind", KINDS)
async def test_a_reply_with_no_output_version_goes_back_as_plain_text(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str, arguments: str
) -> None:
    events = _events(
        {"role": "assistant", "content": "Looking."}, *_call(0, "call_A", arguments)
    )
    requests = serve_http(monkeypatch, chat_completion_reply("ok"), events)
    llm = _model(kind)

    reply = await whole_reply(llm, method, [QUESTION])
    await whole_reply(llm, method, [QUESTION, reply, ANSWER])

    assert _sent(requests)["content"] == "Looking."


async def test_a_finished_reply_with_no_output_version_shows_its_calls_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _events(
        {"role": "assistant", "content": "Looking."}, *_call(0, "call_A", VALID)
    )
    serve_http(monkeypatch, chat_completion_reply("ok"), events)

    reply = await whole_reply(_model("base"), "stream")

    assert reply.content_blocks == [LOOKING, _stored_call("call_A")]


def test_a_malformed_call_from_an_event_stream_does_not_go_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The v3 event stream stores v1 blocks, and such a call as an invalid_tool_call."""
    events = _events({"role": "assistant"}, *_call(0, "call_A", MALFORMED))
    requests = serve_http(monkeypatch, chat_completion_reply("ok"), events)
    llm = _model("base")

    reply = llm.stream_events([QUESTION], version="v3").output
    llm.invoke([QUESTION, reply, HumanMessage("Question 2.")])

    assert _sent(requests)["content"] == ""


@pytest.mark.parametrize("method", ["invoke", "ainvoke", *STREAMS])
@pytest.mark.parametrize("kind", KINDS)
async def test_a_call_saved_inside_a_text_block_does_not_go_back(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str
) -> None:
    """A checkpoint can hold a v1 reply whose text block carries a call's fields."""
    fields = {"id": "call_A", "name": "read_file", "args": VALID}
    saved = AIMessage([{**LOOKING, "index": 0, **fields}], tool_calls=[CALL])
    events = _events({"role": "assistant", "content": "ok"})
    requests = serve_http(monkeypatch, chat_completion_reply("ok"), events)

    await whole_reply(_model(kind), method, [QUESTION, saved, ANSWER])

    assert _sent(requests)["content"] == [LOOKING]


async def test_a_numbered_text_block_keeps_its_cache_breakpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached = {**LOOKING, "cache_control": {"type": "ephemeral"}}
    requests = serve_http(monkeypatch, claude_search_reply())

    await _claude().ainvoke(
        [QUESTION, AIMessage([{**cached, "index": 0}]), HumanMessage("Question 2.")]
    )

    assert _sent(requests)["content"] == [cached]


async def test_a_malformed_call_leaves_no_placeholder_beside_a_valid_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """litellm writes text of its own into a Claude turn whose content is empty."""
    malformed = {
        "type": "tool_call_chunk",
        "id": "call_B",
        "name": "read_file",
        "args": MALFORMED,
        "index": "lc_tc_1",
    }
    requests = serve_http(monkeypatch, claude_search_reply())

    await _claude().ainvoke(
        [QUESTION, AIMessage([malformed], tool_calls=[CALL]), ANSWER]
    )

    assert [block["type"] for block in _sent(requests)["content"]] == ["tool_use"]


async def test_a_saved_claude_thread_keeps_its_signed_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thinking goes back only after the history whose digest it was stored with, and
    that digest covers a v1 reply as a checkpoint holds it, block numbers included."""

    def saved(number: int, prefix: str) -> AIMessage:
        thinking = {
            "type": "thinking",
            "thinking": f"Think {number}.",
            "signature": f"sig-{number}",
            "origin": "4aa6cabbbc815dc3",
            "prefix": prefix,
        }
        return AIMessage(
            [
                {"type": "reasoning", "reasoning": f"Think {number}.", "index": 0},
                {"type": "text", "text": f"Answer {number}.", "index": 1},
            ],
            additional_kwargs={
                "reasoning_content": f"Think {number}.",
                "thinking_blocks": [thinking],
            },
        )

    requests = serve_http(monkeypatch, claude_search_reply())

    await _claude().ainvoke(
        [
            QUESTION,
            saved(1, "42160ae3e7780c5d"),
            HumanMessage("Question 2."),
            saved(2, "8f4960ae7e0169f5"),
            HumanMessage("Question 3."),
        ]
    )

    sent = json.loads(requests[-1].content)["messages"]
    assert [turn["content"][0].get("signature") for turn in (sent[1], sent[3])] == [
        "sig-1",
        "sig-2",
    ]
