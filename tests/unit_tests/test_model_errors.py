"""litellm's provider errors reach the caller as langchain-core's standard model errors.

langchain-core classifies model failures (``ModelInvalidRequestError`` for a 400,
``ContextOverflowError``, ``ModelRateLimitError`` and so on) so that middleware can
react to them whatever the provider: the context-overflow fallback of a summarization
middleware, or a retry that drops media the provider rejected. Each error is still the
litellm error it was, so code that catches litellm's own types keeps working.
"""

import pickle
from typing import Any
from unittest.mock import patch

import httpx
import litellm
import pytest
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)

from langchain_litellm.chat_models import ChatLiteLLM, ChatLiteLLMRouter
from langchain_litellm.chat_models.litellm import _as_model_error
from tests.utils import make_router

MODEL = "bedrock/claude"
PROVIDER = "bedrock"


def _bad_request() -> litellm.BadRequestError:
    return litellm.BadRequestError(
        message="Could not process image", model=MODEL, llm_provider=PROVIDER
    )


def _api_error(status: int) -> litellm.APIError:
    return litellm.APIError(
        status_code=status, message="provider error", model=MODEL, llm_provider=PROVIDER
    )


ERRORS: list[tuple[Any, type[ModelError]]] = [
    (_bad_request, ModelInvalidRequestError),
    (
        lambda: litellm.ContextWindowExceededError(
            message="too long", model=MODEL, llm_provider=PROVIDER
        ),
        ContextOverflowError,
    ),
    (
        lambda: litellm.ContentPolicyViolationError(
            message="blocked", model=MODEL, llm_provider=PROVIDER
        ),
        ModelInvalidRequestError,
    ),
    (
        lambda: litellm.UnprocessableEntityError(
            message="bad",
            response=httpx.Response(422, request=httpx.Request("POST", "https://x")),
            model=MODEL,
            llm_provider=PROVIDER,
        ),
        ModelInvalidRequestError,
    ),
    (
        lambda: litellm.AuthenticationError(
            message="no", model=MODEL, llm_provider=PROVIDER
        ),
        ModelAuthenticationError,
    ),
    (
        lambda: litellm.PermissionDeniedError(
            message="no",
            response=httpx.Response(403, request=httpx.Request("POST", "https://x")),
            model=MODEL,
            llm_provider=PROVIDER,
        ),
        ModelPermissionDeniedError,
    ),
    (
        lambda: litellm.NotFoundError(
            message="gone", model=MODEL, llm_provider=PROVIDER
        ),
        ModelNotFoundError,
    ),
    (
        lambda: litellm.RateLimitError(
            message="slow down", model=MODEL, llm_provider=PROVIDER
        ),
        ModelRateLimitError,
    ),
    (
        lambda: litellm.Timeout(message="late", model=MODEL, llm_provider=PROVIDER),
        ModelTimeoutError,
    ),
    (
        lambda: litellm.APIConnectionError(
            message="down", model=MODEL, llm_provider=PROVIDER
        ),
        ModelConnectionError,
    ),
    (
        lambda: litellm.InternalServerError(
            message="oops", model=MODEL, llm_provider=PROVIDER
        ),
        ModelAPIError,
    ),
    (
        lambda: litellm.ServiceUnavailableError(
            message="busy", model=MODEL, llm_provider=PROVIDER
        ),
        ModelAPIError,
    ),
    (
        lambda: litellm.BadGatewayError(
            message="gateway", model=MODEL, llm_provider=PROVIDER
        ),
        ModelAPIError,
    ),
    (lambda: _api_error(500), ModelAPIError),
    (lambda: _api_error(400), ModelInvalidRequestError),
    (lambda: _api_error(429), ModelRateLimitError),
]


@pytest.mark.parametrize(("make", "model_error"), ERRORS)
def test_each_litellm_error_is_its_standard_error_as_well(
    make: Any, model_error: type[ModelError]
) -> None:
    original = make()
    classified = _as_model_error(original)
    assert isinstance(classified, model_error)
    assert isinstance(classified, type(original))  # still the litellm error it was
    assert type(classified).__name__ == type(original).__name__
    assert classified.args == original.args
    assert vars(classified) == vars(original)  # status, provider, model, response


def test_a_context_overflow_is_not_an_invalid_request() -> None:
    """A retry that drops rejected media must not catch a too-long prompt."""
    error = _as_model_error(
        litellm.ContextWindowExceededError(
            message="x", model=MODEL, llm_provider=PROVIDER
        )
    )
    assert not isinstance(error, ModelInvalidRequestError)


def test_retryable_errors_say_so() -> None:
    limited = litellm.RateLimitError(message="x", model=MODEL, llm_provider=PROVIDER)
    rate_limited = _as_model_error(limited)
    rejected = _as_model_error(_bad_request())
    assert isinstance(rate_limited, ModelError) and rate_limited.is_retryable
    assert isinstance(rejected, ModelError) and not rejected.is_retryable


@pytest.mark.parametrize(
    "error",
    [
        ValueError("not a provider error"),
        litellm.BudgetExceededError(current_cost=2.0, max_budget=1.0),
        _api_error(302),
    ],
)
def test_other_errors_are_left_as_they_are(error: Exception) -> None:
    assert _as_model_error(error) is error


def test_a_classified_error_survives_pickling() -> None:
    error = _as_model_error(_bad_request())
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is type(error)
    assert isinstance(restored, ModelInvalidRequestError)
    assert isinstance(restored, litellm.BadRequestError)
    assert isinstance(error, litellm.BadRequestError)
    assert (restored.args, restored.status_code) == (error.args, error.status_code)


def test_invoke_raises_the_standard_error_chained_to_litellms() -> None:
    llm = ChatLiteLLM(model="gpt-4o", api_key="k")
    original = _bad_request()
    with (
        patch.object(llm.client, "completion", side_effect=original),
        pytest.raises(ModelInvalidRequestError) as raised,
    ):
        llm.invoke("hi")
    assert isinstance(raised.value, litellm.BadRequestError)
    assert raised.value.__cause__ is original


@pytest.mark.asyncio
async def test_ainvoke_raises_the_standard_error() -> None:
    llm = ChatLiteLLM(model="gpt-4o", api_key="k")

    async def _fail(**kwargs: Any) -> Any:
        raise _bad_request()

    with (
        patch.object(llm.client, "acompletion", side_effect=_fail),
        pytest.raises(ModelInvalidRequestError),
    ):
        await llm.ainvoke("hi")


def test_an_error_while_the_stream_is_read_is_the_standard_error() -> None:
    """A streamed call may reach the provider only when the first chunk is read."""
    llm = ChatLiteLLM(model="gpt-4o", api_key="k", streaming=True)

    def _chunks(**kwargs: Any) -> Any:
        raise _bad_request()
        yield  # a generator: the error comes on the first read

    with (
        patch.object(llm.client, "completion", side_effect=_chunks),
        pytest.raises(ModelInvalidRequestError),
    ):
        list(llm.stream("hi"))


@pytest.mark.asyncio
async def test_an_error_while_the_async_stream_is_read_is_the_standard_error() -> None:
    llm = ChatLiteLLM(model="gpt-4o", api_key="k", streaming=True)

    async def _chunks(**kwargs: Any) -> Any:
        async def _aiter() -> Any:
            raise litellm.RateLimitError(
                message="slow down", model=MODEL, llm_provider=PROVIDER
            )
            yield

        return _aiter()

    with (
        patch.object(llm.client, "acompletion", side_effect=_chunks),
        pytest.raises(ModelRateLimitError),
    ):
        async for _ in llm.astream("hi"):
            pass


def test_a_stream_that_works_is_read_as_before() -> None:
    llm = ChatLiteLLM(model="gpt-4o", api_key="k", streaming=True)

    def _chunks(**kwargs: Any) -> Any:
        for text in ("a", "b"):
            yield {
                "choices": [
                    {
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": None,
                    }
                ]
            }

    with patch.object(llm.client, "completion", side_effect=_chunks):
        assert "".join(str(chunk.content) for chunk in llm.stream("hi")) == "ab"


def test_the_router_raises_the_standard_error_too() -> None:
    llm = ChatLiteLLMRouter(router=make_router())
    with (
        patch.object(llm.router, "completion", side_effect=_bad_request()),
        pytest.raises(ModelInvalidRequestError),
    ):
        llm.invoke("hi")


@pytest.mark.asyncio
async def test_the_async_router_raises_the_standard_error_too() -> None:
    llm = ChatLiteLLMRouter(router=make_router())

    async def _fail(**kwargs: Any) -> Any:
        raise litellm.ContextWindowExceededError(
            message="too long", model=MODEL, llm_provider=PROVIDER
        )

    with (
        patch.object(llm.router, "acompletion", side_effect=_fail),
        pytest.raises(ContextOverflowError),
    ):
        await llm.ainvoke("hi")
