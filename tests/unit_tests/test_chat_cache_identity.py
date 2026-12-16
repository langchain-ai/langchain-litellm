from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any
from unittest.mock import Mock

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from langchain_litellm import ChatLiteLLM, ChatLiteLLMRouter

MODEL = "openai/gpt-4o-mini"
OTHER_MODEL = "openai/gpt-4o"


def make_router(
    model: str = MODEL,
    api_base: str = "https://one.example/v1",
    **deployment_params: Any,
) -> Mock:
    router = Mock()

    router.model_list = [
        {
            "model_name": MODEL,
            "litellm_params": {
                "model": model,
                "api_base": api_base,
                **deployment_params,
            },
        }
    ]

    router.default_litellm_params = {}
    router.fallbacks = []
    router.context_window_fallbacks = []
    router.content_policy_fallbacks = []

    router.get_model_list.side_effect = lambda model_name: [
        entry for entry in router.model_list if entry["model_name"] == model_name
    ]

    return router


@pytest.fixture(params=[ChatLiteLLM, ChatLiteLLMRouter], ids=["direct", "router"])
def model_class(request: pytest.FixtureRequest) -> type[ChatLiteLLM]:
    return request.param


def make_model(
    cls: type[ChatLiteLLM],
    cache: InMemoryCache,
    **setting: Any,
) -> ChatLiteLLM:
    options = {"model": MODEL, "api_key": "dummy-key", **setting}
    if cls is ChatLiteLLMRouter:
        options.setdefault("router", make_router())
    return cls(cache=cache, **options)


@pytest.fixture
def generations(
    monkeypatch: pytest.MonkeyPatch,
    model_class: type[ChatLiteLLM],
) -> Mock:
    calls = Mock()

    def generate(*args: Any, **kwargs: Any) -> ChatResult:
        calls()
        message = AIMessage(content=f"generation {calls.call_count}")
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def agenerate(*args: Any, **kwargs: Any) -> ChatResult:
        return generate(*args, **kwargs)

    monkeypatch.setattr(model_class, "_generate", generate)
    monkeypatch.setattr(model_class, "_agenerate", agenerate)
    return calls


@pytest.fixture(params=["invoke", "ainvoke"])
def method(request: pytest.FixtureRequest) -> str:
    return request.param


async def call(model: Any, method: str, **kwargs: Any) -> Any:
    if method == "ainvoke":
        return (await model.ainvoke("hello", **kwargs)).content
    return model.invoke("hello", **kwargs).content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_settings", "second_settings"),
    [
        ({"temperature": 0.5}, {"model_kwargs": {"temperature": 0.5}}),
        ({"model": OTHER_MODEL}, {"model_kwargs": {"model": OTHER_MODEL}}),
        (
            {
                "model_kwargs": {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "answer", "strict": True},
                    }
                }
            },
            {
                "model_kwargs": {
                    "response_format": {
                        "json_schema": {"strict": True, "name": "answer"},
                        "type": "json_schema",
                    }
                }
            },
        ),
        ({"streaming": False}, {"streaming": True}),
        ({"request_timeout": 5.0}, {"request_timeout": 30.0}),
        ({"max_retries": 0}, {"max_retries": 3}),
        ({"api_key": "dummy-a"}, {"api_key": "dummy-b"}),
        (
            {"extra_headers": {"Authorization": "dummy-a"}},
            {"extra_headers": {"Authorization": "dummy-b"}},
        ),
    ],
    ids=[
        "temperature-field-vs-kwargs",
        "model-field-vs-kwargs",
        "nested-dict-order",
        "streaming",
        "timeout",
        "retries",
        "api-key",
        "extra-headers",
    ],
)
async def test_equal_effective_settings_reuse_cached_reply(
    model_class: type[ChatLiteLLM],
    method: str,
    generations: Mock,
    first_settings: dict[str, Any],
    second_settings: dict[str, Any],
) -> None:
    cache = InMemoryCache()
    first = make_model(model_class, cache, **first_settings)
    second = make_model(model_class, cache, **second_settings)

    assert await call(first, method) == "generation 1"
    assert await call(second, method) == "generation 1"
    assert generations.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["per-call", "bound"])
async def test_override_replaces_constructor_default_in_cache_key(
    model_class: type[ChatLiteLLM],
    method: str,
    generations: Mock,
    override: str,
) -> None:
    cache = InMemoryCache()
    cold = make_model(model_class, cache, temperature=0.0)
    warm = make_model(model_class, cache, temperature=1.0)

    assert await call(cold, method) == "generation 1"
    assert await call(warm, method) == "generation 2"

    if override == "bound":
        reply = await call(cold.bind(temperature=1.0), method)
    else:
        reply = await call(cold, method, temperature=1.0)

    assert reply == "generation 2"
    assert generations.call_count == 2


@pytest.mark.parametrize("source", ["field", "model_kwargs", "per-call"])
def test_secrets_stay_out_of_cache_and_invocation_params(
    model_class: type[ChatLiteLLM],
    source: str,
) -> None:
    private = {
        "api_key": "dummy-secret-api-key",
        "extra_headers": {"Authorization": "dummy-secret-header"},
    }
    settings: dict[str, Any] = {}
    per_call: dict[str, Any] = {}

    if source == "field":
        settings = private
    elif source == "model_kwargs":
        settings = {
            "model_kwargs": {
                **private,
                "aws_secret_access_key": "dummy-secret-aws",
            }
        }
    else:
        per_call = private

    model = make_model(model_class, InMemoryCache(), **settings)
    key = model._get_llm_string(**per_call)
    invocation = json.dumps(model._get_invocation_params(**per_call))
    identifying = json.dumps(model._identifying_params)

    for output in (key, invocation, identifying):
        assert "dummy-secret" not in output
        assert '"api_key"' not in output
        assert '"extra_headers"' not in output
        assert '"aws_secret_access_key"' not in output


def test_api_key_supplied_only_in_model_kwargs_is_redacted() -> None:
    model = ChatLiteLLM(
        model=MODEL,
        model_kwargs={"api_key": "dummy-kwargs-only-secret"},
    )

    assert model._client_params["api_key"] == "dummy-kwargs-only-secret"
    assert "dummy-kwargs-only-secret" not in model._get_llm_string()
    assert "dummy-kwargs-only-secret" not in json.dumps(model._get_invocation_params())


@pytest.mark.asyncio
@pytest.mark.parametrize("model_class", [ChatLiteLLMRouter], indirect=True)
@pytest.mark.parametrize(
    ("deployment", "endpoint"),
    [
        (OTHER_MODEL, "https://one.example/v1"),
        (MODEL, "https://two.example/v1"),
    ],
    ids=["deployment-model", "deployment-endpoint"],
)
async def test_router_cache_tracks_the_called_groups_deployment(
    model_class: type[ChatLiteLLM],
    method: str,
    generations: Mock,
    deployment: str,
    endpoint: str,
) -> None:
    cache = InMemoryCache()
    first = make_model(model_class, cache, router=make_router())
    second = make_model(model_class, cache, router=make_router(deployment, endpoint))
    equivalent = make_model(
        model_class, cache, router=make_router(deployment, endpoint)
    )

    assert await call(first, method) == "generation 1"
    assert await call(second, method) == "generation 2"
    assert await call(equivalent, method) == "generation 2"
    assert generations.call_count == 2


def test_router_deployment_credentials_stay_out_of_cache_key() -> None:
    router = make_router(
        api_key="dummy-deployment-key",
        extra_headers={"Authorization": "dummy-deployment-header"},
    )
    model = make_model(ChatLiteLLMRouter, InMemoryCache(), router=router)

    key = model._get_llm_string()
    assert "dummy-deployment-key" not in key
    assert "dummy-deployment-header" not in key


def test_cache_key_is_stable_across_processes() -> None:
    script = """
from langchain_litellm import ChatLiteLLM

# Set iteration gives the dict a hash-seed-dependent insertion order.
payload = {name: name for name in {"first", "second", "third", "fourth"}}
model = ChatLiteLLM(
    model="openai/gpt-4o-mini",
    api_key="dummy-key",
    model_kwargs={"extra_body": {"options": payload}},
)
print(model._get_llm_string())
"""
    keys = []
    for seed in ("1", "2"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        keys.append(result.stdout.strip().splitlines()[-1])

    assert keys[0] == keys[1]
