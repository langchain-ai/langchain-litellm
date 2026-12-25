"""Claude's summaries of earlier turns go back to it on the next request.

Each test holds a conversation over a fake transport and reads what reaches it, since
litellm, not this package, writes a compaction block into the request.
"""

import json
import logging
from typing import Any

import litellm
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langchain_litellm.chat_models import ChatLiteLLM, ChatLiteLLMRouter
from tests.utils import (
    chat_completion_reply,
    claude_compacted_reply,
    claude_events,
    claude_search_reply,
    serve_http,
    whole_reply,
)

CLAUDE = "anthropic/claude-opus-4-6"
# What turns compaction at a token threshold on.
EDIT = {"edits": [{"type": "compact_20260112"}]}
BLOCK = {"type": "compaction", "content": "We chose Everest."}
SIGNED = {**BLOCK, "signature": "sig"}
THINKING = {"type": "thinking", "thinking": "Which peak?", "signature": "sig"}
TEXT = {"type": "text", "text": "Everest."}
CALL = {"type": "tool_use", "id": "toolu_1", "name": "climb", "input": {}}
TOOL = {"type": "function", "function": {"name": "climb", "parameters": {}}}
WEB_SEARCH = {"type": "web_search_20250305", "name": "web_search"}
OPENAI = "openai/gpt-4o"
CONVERSE = "bedrock/anthropic.claude-opus-4-6-v1"
INVOKE = "bedrock/invoke/anthropic.claude-opus-4-6-v1"


@pytest.fixture(autouse=True)
def _no_anthropic_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured base would make the endpoint something other than Anthropic's."""
    for name in ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def _router(*deployments: dict[str, Any]) -> ChatLiteLLMRouter:
    entries = [
        {"model_name": "peaks", "litellm_params": {"api_key": "k", **deployment}}
        for deployment in deployments
    ]
    router = litellm.Router(model_list=entries, num_retries=0)
    return ChatLiteLLMRouter(router=router, model_name="peaks")


def _model(kind: str, model: str = CLAUDE) -> BaseChatModel:
    if kind == "router":
        return _router({"model": model})
    return ChatLiteLLM(model=model, api_key="k", max_retries=0)


def _reply(*content: dict[str, Any]) -> dict[str, Any]:
    return {**claude_compacted_reply(), "content": [*content]}


def _held(*blocks: dict[str, Any], content: str = "Everest.") -> AIMessage:
    """A turn as this package returns it."""
    fields = {"compaction_blocks": [*blocks]}
    return AIMessage(content, additional_kwargs={"provider_specific_fields": fields})


def _sent(request: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = json.loads(request.content)["messages"]
    return messages


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(claude_compacted_reply(BLOCK), id="text"),
        pytest.param(claude_compacted_reply(BLOCK, paused=True), id="paused"),
        pytest.param(
            claude_compacted_reply({**BLOCK, "content": None}), id="no summary"
        ),
    ],
)
@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
@pytest.mark.parametrize("kind", ["model", "router"])
async def test_a_turn_goes_back_with_the_summary_claude_wrote_into_it(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str, reply: dict[str, Any]
) -> None:
    requests = serve_http(monkeypatch, reply, claude_events(reply))
    llm = _model(kind)

    turn = await whole_reply(llm, method, context_management=EDIT)
    turn = loads(dumps(turn), allowed_objects="messages")
    await llm.ainvoke(["hi", turn, "next"], context_management=EDIT)

    assert _sent(requests[-1])[1] == {"role": "assistant", "content": reply["content"]}
    assert "compact-2026-01-12" in requests[-1].headers["anthropic-beta"]


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
@pytest.mark.parametrize("kind", ["model", "router"])
async def test_every_way_to_ask_sends_the_summary_back(
    monkeypatch: pytest.MonkeyPatch, kind: str, method: str
) -> None:
    """``whole_reply`` asks with one message, so the history is bound to the model."""
    reply = _reply(TEXT)
    requests = serve_http(monkeypatch, reply, claude_events(reply))
    llm = _model(kind).bind(context_management=EDIT)
    history: list[Any] = ["hi", _held(BLOCK), "next"]

    if method == "invoke":
        llm.invoke(history)
    elif method == "ainvoke":
        await llm.ainvoke(history)
    elif method == "stream":
        list(llm.stream(history))
    else:
        [chunk async for chunk in llm.astream(history)]

    assert _sent(requests[-1])[1]["content"] == [BLOCK, TEXT]


@pytest.mark.parametrize("asks_again", [False, True])
@pytest.mark.parametrize("kind", ["model", "router"])
def test_a_signed_summary_opens_the_conversation_it_replaces(
    monkeypatch: pytest.MonkeyPatch, kind: str, asks_again: bool
) -> None:
    """Claude also needs the old summary to write the one that replaces it."""
    requests = serve_http(monkeypatch, _reply(SIGNED))
    llm = _model(kind)
    summarize: dict[str, Any] = {"compaction": {"type": "summarize"}}

    summary = llm.invoke("hi", **summarize)
    llm.invoke(
        [SystemMessage("Be brief."), summary, "next"],
        **(summarize if asks_again else {}),
    )

    assert _sent(requests[-1])[0] == {"role": "assistant", "content": [SIGNED]}
    assert "compact-2026-09-04" in requests[-1].headers["anthropic-beta"]


def test_only_a_signed_summary_goes_back_once_one_opens_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude refuses a second block of either kind."""
    requests = serve_http(monkeypatch, _reply(TEXT))
    history: list[Any] = [
        _held(SIGNED, content=""),
        "a",
        _held(BLOCK),
        "b",
        _held(SIGNED),
        "c",
    ]

    _model("model").invoke(history, context_management=EDIT)

    sent = [turn["content"] for turn in _sent(requests[-1])]
    assert [sent[0], sent[2], sent[4]] == [[SIGNED], [TEXT], [TEXT]]


@pytest.mark.parametrize(
    ("model", "block", "asked"),
    [
        pytest.param(OPENAI, BLOCK, {}, id="another provider"),
        pytest.param(OPENAI, SIGNED, {}, id="another provider, signed"),
        pytest.param(CLAUDE, BLOCK, {}, id="compaction not asked for"),
        pytest.param(
            CLAUDE,
            BLOCK,
            {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
            id="another edit",
        ),
        pytest.param(CLAUDE, SIGNED, {}, id="signed, after what it sums up"),
        pytest.param(
            CLAUDE,
            SIGNED,
            {"context_management": EDIT},
            id="signed, after what it sums up, compaction asked for",
        ),
        pytest.param(
            CLAUDE,
            BLOCK,
            {"context_management": EDIT, "fallbacks": [OPENAI]},
            id="fallback to another provider",
        ),
    ],
)
def test_a_summary_stays_out_of_a_request_that_cannot_carry_it(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model: str,
    block: dict[str, Any],
    asked: dict[str, Any],
) -> None:
    """Nothing is lost, since the turns it sums up are still there: no warning."""
    answer = chat_completion_reply("ok") if model == OPENAI else _reply(TEXT)
    requests = serve_http(monkeypatch, answer)

    with caplog.at_level(logging.WARNING, logger="langchain_litellm"):
        _model("model", model).invoke(["hi", _held(block), "next"], **asked)

    body = requests[0].content.decode()
    assert "Everest." in body
    assert "We chose" not in body
    assert "provider_specific_fields" not in body
    assert not caplog.records


def _messages_for(
    monkeypatch: pytest.MonkeyPatch, owner: Any, llm: BaseChatModel, history: list[Any]
) -> list[dict[str, Any]]:
    """What ``llm`` hands ``owner``, litellm or its Router, to send."""
    captured: dict[str, Any] = {}

    def _capture(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(owner, "completion", _capture)
    with pytest.raises(RuntimeError, match="captured"):
        llm.invoke(history)
    messages: list[dict[str, Any]] = captured["messages"]
    return messages


@pytest.mark.parametrize(
    ("other", "takes_it"),
    [
        pytest.param({"model": CLAUDE}, False, id="does not ask for compaction"),
        pytest.param(
            {"model": OPENAI, "context_management": EDIT}, False, id="not Claude"
        ),
        pytest.param(
            {"model": CONVERSE, "context_management": EDIT}, False, id="Converse"
        ),
        pytest.param({"model": INVOKE, "context_management": EDIT}, True, id="invoke"),
    ],
)
def test_a_router_sends_a_summary_only_if_every_deployment_takes_it(
    monkeypatch: pytest.MonkeyPatch, other: dict[str, Any], takes_it: bool
) -> None:
    """Whichever deployment answers, none may leave the summary out unnoticed."""
    llm = _router({"model": CLAUDE, "context_management": EDIT}, other)

    turn = _messages_for(monkeypatch, llm.router, llm, ["hi", _held(BLOCK), "next"])[1]

    fields = {"provider_specific_fields": {"compaction_blocks": [BLOCK]}}
    assert turn == {"role": "assistant", "content": "Everest."} | (
        fields if takes_it else {}
    )


@pytest.mark.parametrize("block", [BLOCK, SIGNED])
@pytest.mark.parametrize("model", [CONVERSE, CONVERSE.removeprefix("bedrock/")])
def test_bedrock_converse_gets_no_summary_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model: str,
    block: dict[str, Any],
) -> None:
    """Converse has no compaction, and litellm drops the block without a word."""
    llm = ChatLiteLLM(model=model, model_kwargs={"context_management": EDIT})

    with caplog.at_level(logging.WARNING, logger="langchain_litellm"):
        sent = _messages_for(monkeypatch, litellm, llm, [_held(block), "next"])

    assert "provider_specific_fields" not in sent[0]
    assert "Not sending the compaction block" in caplog.text


def test_the_openai_form_of_the_edit_asks_for_compaction_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """litellm turns it into Claude's."""
    requests = serve_http(monkeypatch, _reply(TEXT))
    edit = [{"type": "compaction", "compact_threshold": 100_000}]

    _model("model").invoke(["hi", _held(BLOCK), "next"], context_management=edit)

    assert _sent(requests[-1])[1]["content"] == [BLOCK, TEXT]
    assert "compact-2026-01-12" in requests[-1].headers["anthropic-beta"]


def test_a_router_reads_what_its_deployments_ask_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve_http(monkeypatch, _reply(TEXT))
    deployment = {"model": CLAUDE, "context_management": EDIT}

    _router(deployment, deployment).invoke(["hi", _held(BLOCK), "next"])

    assert _sent(requests[-1])[1]["content"] == [BLOCK, TEXT]


@pytest.mark.parametrize("block", [BLOCK, SIGNED])
def test_losing_the_summary_a_conversation_opens_with_warns(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    block: dict[str, Any],
) -> None:
    """Nothing else in the request says what came before."""
    serve_http(monkeypatch, chat_completion_reply("ok"))
    history: list[Any] = [SystemMessage("Be brief."), _held(block), "next"]

    with caplog.at_level(logging.WARNING, logger="langchain_litellm"):
        _model("model", OPENAI).invoke(history)

    (record,) = caplog.records
    assert record.getMessage() == (
        "Not sending the compaction block this conversation opens with, so the model "
        "does not see the summary of the turns before it. Claude takes the block only "
        "on a request that can reach no other provider nor Bedrock's Converse API and, "
        "unless the block is signed, that asks for compaction in context_management."
    )


def test_a_failed_compaction_has_no_summary_to_lose(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    serve_http(monkeypatch, chat_completion_reply("ok"))

    with caplog.at_level(logging.WARNING, logger="langchain_litellm"):
        _model("model", OPENAI).invoke([_held({**BLOCK, "content": None}), "next"])

    assert not caplog.records


@pytest.mark.parametrize("asks", [True, False])
def test_a_tool_turn_goes_back_with_its_thinking_only_beside_its_summary(
    monkeypatch: pytest.MonkeyPatch, asks: bool
) -> None:
    """Claude checks signed thinking against everything before it in the request."""
    reply = _reply(BLOCK, THINKING, CALL)
    requests = serve_http(monkeypatch, reply)
    llm = _model("model")
    turn = llm.invoke("hi", context_management=EDIT, tools=[TOOL])
    history = [HumanMessage("hi"), turn, ToolMessage("done", tool_call_id="toolu_1")]

    edit: dict[str, Any] = {"context_management": EDIT} if asks else {}
    llm.invoke(history, tools=[TOOL], **edit)

    content = _sent(requests[-1])[1]["content"]
    if asks:
        assert content == [BLOCK, THINKING, CALL]
    else:
        assert BLOCK not in content
        assert THINKING not in content


def test_thinking_after_a_replayed_summary_replays_only_while_it_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = serve_http(monkeypatch, _reply(THINKING, TEXT))
    llm = _model("model")
    history: list[Any] = [HumanMessage("hi"), _held(BLOCK), HumanMessage("next")]
    history += [llm.invoke(history, context_management=EDIT), HumanMessage("more")]

    llm.invoke(history, context_management=EDIT)
    llm.invoke(history)

    with_edit, without = (_sent(request)[3]["content"] for request in requests[-2:])
    assert with_edit == [THINKING, TEXT]
    assert without == [TEXT]


def test_thinking_stays_out_where_a_summary_may_have_followed_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude may compact after a server tool, and litellm does not keep the order."""
    search = claude_search_reply("highest peak")["content"][:-1]
    requests = serve_http(monkeypatch, _reply(THINKING, *search, BLOCK, TEXT))
    llm = _model("model")
    asked: dict[str, Any] = {"tools": [WEB_SEARCH], "context_management": EDIT}
    turn = llm.invoke("hi", **asked)
    assert turn.additional_kwargs["thinking_blocks"]

    llm.invoke(["hi", turn, "next"], **asked)

    kinds = [block["type"] for block in _sent(requests[-1])[1]["content"]]
    assert "compaction" in kinds
    assert "thinking" not in kinds
