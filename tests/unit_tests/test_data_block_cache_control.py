"""A prompt cache breakpoint on a data block must survive conversion."""

from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models._utils import _normalize_messages
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from langchain_litellm import ChatLiteLLM
from langchain_litellm.chat_models.litellm import _convert_message_to_dict

PNG = "iVBORw0KGgo="
PNG_URL = f"data:image/png;base64,{PNG}"
CACHE = {"type": "ephemeral", "ttl": "5m"}


def _image(**extra: object) -> dict:
    return {"type": "image", "base64": PNG, "mime_type": "image/png", **extra}


@pytest.mark.parametrize("normalize", [False, True])
def test_image_block_keeps_its_cache_control(normalize: bool) -> None:
    message: BaseMessage = HumanMessage(content=[_image(cache_control=CACHE)])
    if normalize:
        message = _normalize_messages([message])[0]
    original = deepcopy(message.content)

    assert _convert_message_to_dict(message)["content"] == [
        {"type": "image_url", "image_url": {"url": PNG_URL}, "cache_control": CACHE}
    ]
    assert message.content == original


def test_tool_result_image_keeps_its_cache_control() -> None:
    message = ToolMessage(content=[_image(cache_control=CACHE)], tool_call_id="call-1")

    assert _convert_message_to_dict(message)["content"] == [
        {"type": "image_url", "image_url": {"url": PNG_URL}, "cache_control": CACHE}
    ]


def test_cache_control_in_extras_is_kept() -> None:
    message = HumanMessage(content=[_image(extras={"cache_control": CACHE})])

    assert _convert_message_to_dict(message)["content"] == [
        {"type": "image_url", "image_url": {"url": PNG_URL}, "cache_control": CACHE}
    ]


def test_file_block_keeps_its_cache_control() -> None:
    message = HumanMessage(
        content=[
            {
                "type": "file",
                "base64": "JVBERi0=",
                "mime_type": "application/pdf",
                "filename": "a.pdf",
                "cache_control": CACHE,
            }
        ]
    )

    assert _convert_message_to_dict(message)["content"][0]["cache_control"] == CACHE


@pytest.mark.parametrize("extras", [None, {}, {"other": 1}])
def test_block_without_cache_control_gets_no_key(extras: dict | None) -> None:
    block = _image() if extras is None else _image(extras=extras)
    message = HumanMessage(content=[block])

    assert _convert_message_to_dict(message)["content"] == [
        {"type": "image_url", "image_url": {"url": PNG_URL}}
    ]


@pytest.mark.parametrize("use_async", [False, True])
async def test_invoke_sends_the_tool_result_breakpoint(use_async: bool) -> None:
    llm = ChatLiteLLM(model="bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0")
    response = {
        "choices": [
            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
    }
    method = "acompletion" if use_async else "completion"
    call = (
        AsyncMock(return_value=response)
        if use_async
        else MagicMock(return_value=response)
    )
    messages = [
        HumanMessage(content="show the chart"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "read_file", "args": {"path": "a"}}],
        ),
        ToolMessage(content=[_image(cache_control=CACHE)], tool_call_id="call-1"),
    ]
    with patch.object(llm.client, method, new=call):
        if use_async:
            await llm.ainvoke(messages)
        else:
            llm.invoke(messages)

    call.assert_called_once()
    assert call.call_args.kwargs["messages"][-1]["content"] == [
        {"type": "image_url", "image_url": {"url": PNG_URL}, "cache_control": CACHE}
    ]
