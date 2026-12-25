"""A reply that LangChain saved loads again as the same reply.

litellm returns token usage, tool calls and log probabilities as its own objects.
``dumps`` writes such an object as a placeholder that ``loads`` refuses, so a reply
holds plain dicts instead. The tests patch only the transport.
"""

from typing import Any

import litellm
import pytest
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage
from litellm.types.utils import PromptTokensDetailsWrapper

from langchain_litellm.chat_models import ChatLiteLLM, ChatLiteLLMRouter
from tests.utils import (
    chat_completion_events,
    chat_completion_reply,
    serve_http,
    whole_reply,
)

USAGE: dict[str, Any] = {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "prompt_tokens_details": {"cached_tokens": 5},
}
TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
LOGPROBS = {
    "content": [
        {"token": "ok", "logprob": -0.1, "bytes": [111, 107], "top_logprobs": []}
    ],
    "refusal": None,
}


def _text() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return chat_completion_reply("ok", usage=USAGE), chat_completion_events("ok", USAGE)


def _tool_call() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The streamed call arrives in two parts, as OpenAI splits its arguments."""
    reply, events = _text()
    reply["choices"][0]["message"].update(content=None, tool_calls=[TOOL_CALL])
    opening = {
        **TOOL_CALL,
        "index": 0,
        "function": {"name": "get_weather", "arguments": '{"city": '},
    }
    rest = {"index": 0, "function": {"arguments": '"Paris"}'}}
    first, *others = events
    parts = [
        {**first, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for delta in (
            {"role": "assistant", "content": None, "tool_calls": [opening]},
            {"tool_calls": [rest]},
        )
    ]
    return reply, [*parts, *others]


def _logprobs() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reply, events = _text()
    reply["choices"][0]["logprobs"] = LOGPROBS
    events[0]["choices"][0]["logprobs"] = LOGPROBS
    return reply, events


REPLIES = {"text": _text, "tool-call": _tool_call, "logprobs": _logprobs}
KINDS = ["base", "router"]
MODES = ["invoke", "ainvoke", "stream", "astream"]


def _model(kind: str, **kwargs: Any) -> ChatLiteLLM:
    if kind == "base":
        return ChatLiteLLM(model="openai/gpt-4o-mini", api_key="k", **kwargs)
    deployment = {"model": "openai/gpt-4o-mini", "api_key": "k"}
    router = litellm.Router(
        model_list=[{"model_name": "g", "litellm_params": deployment}]
    )
    return ChatLiteLLMRouter(router=router, model_name="g", **kwargs)


@pytest.mark.parametrize("reply", REPLIES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", KINDS)
async def test_a_saved_reply_loads_back_equal(
    monkeypatch: pytest.MonkeyPatch, kind: str, mode: str, reply: str
) -> None:
    serve_http(monkeypatch, *REPLIES[reply]())

    message = await whole_reply(_model(kind), mode)

    assert loads(dumps(message), allowed_objects="all") == message


@pytest.mark.parametrize("mode", ["invoke", "ainvoke"])
@pytest.mark.parametrize("kind", KINDS)
async def test_token_usage_is_a_plain_dict(
    monkeypatch: pytest.MonkeyPatch, kind: str, mode: str
) -> None:
    """Its nested details too, which litellm's object lets nobody read by key."""
    serve_http(monkeypatch, *_text())

    message = await whole_reply(_model(kind), mode)

    usage = message.response_metadata["token_usage"]
    assert type(usage) is dict
    assert {key: usage[key] for key in USAGE if key != "prompt_tokens_details"} == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
    }
    assert usage["prompt_tokens_details"]["cached_tokens"] == 5


@pytest.mark.parametrize("kind", KINDS)
def test_a_usage_dict_that_holds_an_object_is_plain_too(kind: str) -> None:
    """A subclass may hand over a dict whose details litellm already parsed."""
    details = PromptTokensDetailsWrapper(cached_tokens=5)
    reply = {
        **chat_completion_reply("ok"),
        "usage": {**USAGE, "prompt_tokens_details": details},
    }

    llm_output = _model(kind)._create_chat_result(reply).llm_output

    assert llm_output is not None
    stored = llm_output["token_usage"]["prompt_tokens_details"]
    assert type(stored) is dict
    assert stored["cached_tokens"] == 5


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", KINDS)
async def test_raw_tool_calls_are_plain_dicts(
    monkeypatch: pytest.MonkeyPatch, kind: str, mode: str
) -> None:
    """A streamed call's parts join into one, which only dicts let langchain do."""
    serve_http(monkeypatch, *_tool_call())

    message = await whole_reply(_model(kind), mode)

    assert isinstance(message, AIMessage)
    [raw] = message.additional_kwargs["tool_calls"]
    assert type(raw) is dict
    assert (raw["id"], raw["type"]) == ("call_1", "function")
    assert raw["function"] == TOOL_CALL["function"]
    [call] = message.tool_calls
    assert (call["name"], call["args"]) == ("get_weather", {"city": "Paris"})


@pytest.mark.parametrize("mode", ["invoke", "ainvoke"])
@pytest.mark.parametrize("kind", KINDS)
async def test_logprobs_are_plain_dicts(
    monkeypatch: pytest.MonkeyPatch, kind: str, mode: str
) -> None:
    serve_http(monkeypatch, *_logprobs())

    message = await whole_reply(_model(kind), mode)

    logprobs = message.response_metadata["logprobs"]
    assert type(logprobs) is dict
    [token] = logprobs["content"]
    assert type(token) is dict
    assert (token["token"], token["logprob"]) == ("ok", -0.1)


class _SavingCache(BaseCache):
    """Keeps each reply as text, as LangChain's SQLite and Redis caches do."""

    def __init__(self) -> None:
        self.saved: dict[tuple[str, str], list[str]] = {}

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        texts = self.saved.get((prompt, llm_string))
        if texts is None:
            return None
        return [loads(text, allowed_objects="core") for text in texts]

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        self.saved[prompt, llm_string] = [dumps(item) for item in return_val]

    def clear(self, **kwargs: Any) -> None:
        self.saved.clear()


@pytest.mark.parametrize("reply", REPLIES)
@pytest.mark.parametrize("mode", ["invoke", "ainvoke"])
@pytest.mark.parametrize("kind", KINDS)
async def test_a_cache_that_saves_text_answers_the_second_call(
    monkeypatch: pytest.MonkeyPatch, kind: str, mode: str, reply: str
) -> None:
    requests = serve_http(monkeypatch, *REPLIES[reply]())
    llm = _model(kind, cache=_SavingCache())

    first = await whole_reply(llm, mode)
    second = await whole_reply(llm, mode)

    assert len(requests) == 1
    assert isinstance(first, AIMessage)
    assert isinstance(second, AIMessage)
    assert second.content == first.content
    assert second.tool_calls == first.tool_calls
    assert second.response_metadata == first.response_metadata
