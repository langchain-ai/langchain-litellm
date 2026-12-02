"""Closing astream() early must close the upstream stream."""

from unittest.mock import AsyncMock, patch

import pytest

from langchain_litellm import ChatLiteLLM, ChatLiteLLMRouter
from tests.utils import make_router


class _Upstream:
    def __init__(self, count: int = 3) -> None:
        self.closed = False
        self._remaining = count

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._remaining == 0:
            raise StopAsyncIteration
        self._remaining -= 1
        return {
            "choices": [
                {"delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}
            ]
        }

    async def aclose(self) -> None:
        self.closed = True


def _model(router: bool):
    if router:
        return ChatLiteLLMRouter(router=make_router())
    return ChatLiteLLM(model="gpt-4o-mini", api_key="fake")


@pytest.mark.parametrize("router", [False, True])
async def test_astream_closes_upstream_when_consumer_stops_early(router):
    upstream = _Upstream()
    llm = _model(router)
    with patch.object(
        type(llm), "acompletion_with_retry", new=AsyncMock(return_value=upstream)
    ):
        stream = llm._astream([])
        await anext(stream)
        await stream.aclose()
    assert upstream.closed


@pytest.mark.parametrize("router", [False, True])
async def test_astream_closes_upstream_when_exhausted(router):
    upstream = _Upstream(count=1)
    llm = _model(router)
    with patch.object(
        type(llm), "acompletion_with_retry", new=AsyncMock(return_value=upstream)
    ):
        chunks = [c async for c in llm._astream([])]
    assert chunks
    assert upstream.closed
