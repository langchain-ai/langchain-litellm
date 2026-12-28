import importlib
import importlib.util
import inspect
import json
import sys
import types
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import MagicMock

import httpx
import litellm
import pytest
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from litellm import Router
from litellm.completion_extras import responses_api_bridge
from litellm.llms.anthropic import common_utils as anthropic_utils
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import TypeAdapter

# Newer litellm sends manual thinking to Opus 4.7 as adaptive thinking.
OPUS_4_7_THINKS_ADAPTIVELY = (
    litellm.get_optional_params(
        model="claude-opus-4-7",
        custom_llm_provider="anthropic",
        drop_params=True,
        thinking={"type": "enabled", "budget_tokens": 1024},
    ).get("thinking")
    or {}
).get("type") == "adaptive"

# litellm 1.109 and later route a Router deployment by the mode its own model_info
# pins. Earlier ones write the pin into the model map every deployment shares.
ROUTES_A_DEPLOYMENT_BY_ITS_OWN_MODE = (
    "deployment_model_info"
    in inspect.signature(litellm.main.responses_api_bridge_check).parameters
)


def _bridges_a_routed_name_its_model_map_calls_chat() -> bool:
    key = "openrouter/responses/probe-model"
    litellm.model_cost[key] = {"mode": "chat", "litellm_provider": "openrouter"}
    try:
        bridge, _ = litellm.main.responses_api_bridge_check(
            model="responses/probe-model", custom_llm_provider="openrouter"
        )
    finally:
        del litellm.model_cost[key]
    return bridge.get("mode") == "responses"


# litellm 1.109 and later send a ``responses/`` name to the Responses API whatever
# the model map says of it. Earlier ones bridge only a name the map leaves unresolved.
BRIDGES_EVERY_ROUTED_NAME = _bridges_a_routed_name_its_model_map_calls_chat()

# litellm 1.110.2 and later list a chained call's stored input first, and drop the
# instructions that repeat a system prompt stored there.
DROPS_STORED_INSTRUCTIONS = (
    importlib.util.find_spec("litellm.responses.stored_system_prompt") is not None
)


# litellm 1.112 and later refuse a completion call that continues a stored reply. Read
# from litellm rather than the connector, whose own answer the tests check.
REFUSES_PREVIOUS_RESPONSE_ID = hasattr(
    importlib.import_module(
        type(responses_api_bridge.transformation_handler).__module__
    ),
    "_PREVIOUS_RESPONSE_ID_UNSUPPORTED",
)
needs_chaining = pytest.mark.skipif(
    REFUSES_PREVIOUS_RESPONSE_ID, reason="this litellm refuses previous_response_id"
)


def refuse_previous_response_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make litellm refuse a chained completion call, as 1.112 and later do unaided."""
    if REFUSES_PREVIOUS_RESPONSE_ID:
        return
    handler = type(responses_api_bridge.transformation_handler)
    transform = handler.transform_request

    def refuse(self: Any, *args: Any, **kwargs: Any) -> Any:
        sent = kwargs.get("optional_params") or {}
        if sent.get("previous_response_id") is not None:
            raise litellm.UnsupportedParamsError(
                message="`previous_response_id` is only supported on the Responses API",
                model="gpt-4o-mini",
                llm_provider="openai",
            )
        return transform(self, *args, **kwargs)

    monkeypatch.setattr(handler, "transform_request", refuse)


# Where litellm keeps its rule for what a call's reasoning_effort drops from a deployment.
EFFORT_RULE = "_deployment_params_with_request_reasoning_override"
RUST_SHAPING = "litellm.router_rust.invoke.shaping"
RUST_EFFORT_RULE = "deployment_params_with_request_reasoning_override"
# What ChatLiteLLMRouter warns when litellm keeps the rule in neither place.
NO_EFFORT_RULE = (
    "ChatLiteLLMRouter cannot find litellm's rule for what a call's reasoning_effort "
    "drops from a Router deployment, on litellm.Router or in "
    "litellm.router_rust.invoke.shaping. It counts the deployment's own thinking "
    "beside the call's effort instead, which can keep replay off and make a forced "
    "tool_choice 'auto'. Upgrade langchain-litellm, or install an earlier litellm."
)


def keep_litellm_effort_rule(monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """Keep this litellm's own reasoning_effort rule where a litellm release keeps it:
    on ``litellm.Router``, in its Rust core's shaping module, or nowhere."""
    rule = getattr(Router, EFFORT_RULE, None) or getattr(
        importlib.import_module(RUST_SHAPING), RUST_EFFORT_RULE
    )
    kept = staticmethod(rule) if where == "router" else None
    monkeypatch.setattr(Router, EFFORT_RULE, kept, raising=False)
    shaping = types.ModuleType(RUST_SHAPING) if where == "rust-core" else None
    if shaping is not None:
        monkeypatch.setattr(shaping, RUST_EFFORT_RULE, rule, raising=False)
    monkeypatch.setitem(sys.modules, RUST_SHAPING, shaping)


def serve_http(
    monkeypatch: pytest.MonkeyPatch,
    body: dict[str, Any],
    events: Sequence[dict[str, Any]] = (),
) -> list[httpx.Request]:
    """Answer every request litellm sends with ``body``, in-process.

    A request that asks to stream gets ``events`` as server-sent events instead.
    litellm sends async calls through its own aiohttp transport, not httpx's.
    """
    requests: list[httpx.Request] = []
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()

    def _reply(_: object, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # A GET has no body to parse. Gemini asks to stream in its URL instead.
        if (
            request.content and json.loads(request.content).get("stream")
        ) or request.url.path.endswith(":streamGenerateContent"):
            return httpx.Response(
                200,
                content=stream,
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(200, json=body, request=request)

    async def _areply(transport: object, request: httpx.Request) -> httpx.Response:
        return _reply(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _reply)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", _areply)
    return requests


def responses_api_reply(*output: dict[str, Any]) -> dict[str, Any]:
    """A completed Responses API reply carrying ``output``, checked by the openai SDK."""
    reply = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1,
            # Required since openai 2.45.0; older SDKs keep it as an extra.
            "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 2,
        },
    }
    Response.model_validate(reply)
    return reply


def responses_api_events(*events: dict[str, Any]) -> list[dict[str, Any]]:
    """Responses API stream ``events`` in order, each checked by the openai SDK."""
    numbered = [
        {**event, "sequence_number": number} for number, event in enumerate(events)
    ]
    TypeAdapter(list[ResponseStreamEvent]).validate_python(numbered)
    return numbered


def message_item(*texts: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [
            {"type": "output_text", "text": text, "annotations": []} for text in texts
        ],
    }


def function_call_item(call_id: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "get_weather",
        "arguments": arguments,
    }


def web_search_call_item() -> dict[str, Any]:
    return {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "weather in Paris"},
    }


def reasoning_item(
    item_id: str, summary: str, encrypted_content: str | None = None
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "reasoning",
        "id": item_id,
        "summary": [{"type": "summary_text", "text": summary}],
    }
    if encrypted_content is not None:
        item["encrypted_content"] = encrypted_content
    return item


def _keeps_every_unstreamed_reasoning_item() -> bool:
    reply = responses_api_reply(
        reasoning_item("rs_1", "First.", "gAAAAB-1"),
        reasoning_item("rs_2", "Second.", "gAAAAB-2"),
        message_item("ok"),
    )
    with pytest.MonkeyPatch.context() as patch:
        serve_http(patch, reply)
        message = litellm.completion(
            model="openai/responses/gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="k",
        )["choices"][0]["message"]
    return len(message.get("reasoning_items") or []) == 2


# litellm 1.109 and later keep every reasoning item of an OpenAI reply they do not
# stream. Earlier ones keep only the last, as later ones still do for other providers.
KEEPS_EVERY_UNSTREAMED_REASONING_ITEM = _keeps_every_unstreamed_reasoning_item()


def chat_completion_reply(
    *contents: str, usage: dict[str, int] | None = None
) -> dict[str, Any]:
    """A Chat Completions reply with one choice per content, checked by the openai SDK."""
    reply: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": index,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
            for index, content in enumerate(contents)
        ],
    }
    if usage is not None:
        reply["usage"] = usage
    ChatCompletion.model_validate(reply)
    return reply


def chat_completion_events(content: str, usage: dict[str, int]) -> list[dict[str, Any]]:
    """``content`` streamed as Chat Completions chunks, then OpenAI's trailing usage chunk."""
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o-mini",
    }
    events = [
        {
            **chunk,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": None,
                }
            ],
        },
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": usage},
    ]
    TypeAdapter(list[ChatCompletionChunk]).validate_python(events)
    return events


def gemini_reply(text: str, grounding: dict[str, Any]) -> dict[str, Any]:
    """A Gemini reply grounded by web search; a stream sends it as its one event."""
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}], "role": "model"},
                "finishReason": "STOP",
                "groundingMetadata": grounding,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 1,
            "totalTokenCount": 2,
        },
        "responseId": "reply-1",
    }


# litellm 1.112 and later report the searches Gemini ran beside its grounding.
REPORTS_GEMINI_SEARCHES = (
    importlib.util.find_spec("litellm.llms.vertex_ai.gemini.web_search_calls")
    is not None
)

# litellm 1.110 and later list the calls Claude made to Anthropic's own tools.
REPORTS_SERVER_TOOL_CALLS = hasattr(anthropic_utils, "anthropic_server_tool_calls")


def claude_search_reply(*queries: str) -> dict[str, Any]:
    """A Claude reply that ran one web search per query before its text."""
    content: list[dict[str, Any]] = []
    for query in queries:
        tool_id = f"srvtoolu_{query}"
        content += [
            {
                "type": "server_tool_use",
                "id": tool_id,
                "name": "web_search",
                "input": {"query": query},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": tool_id,
                "content": [
                    {
                        "type": "web_search_result",
                        "url": f"https://example.com/{query}",
                        "title": query,
                        "encrypted_content": "E",
                        "page_age": None,
                    }
                ],
            },
        ]
    return _claude_reply(content, container=None)


def claude_code_reply(*commands: str, container: str | None) -> dict[str, Any]:
    """A Claude reply that ran each command in ``container`` before its text."""
    content: list[dict[str, Any]] = []
    for number, command in enumerate(commands, 1):
        tool_id = f"srvtoolu_{number}"
        content += [
            {
                "type": "server_tool_use",
                "id": tool_id,
                "name": "bash_code_execution",
                "input": {"command": command},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": tool_id,
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": f"output of {command}",
                    "stderr": "",
                    "return_code": 0,
                    "content": [],
                },
            },
        ]
    return _claude_reply(content, container)


def claude_compacted_reply(
    *blocks: dict[str, Any], paused: bool = False
) -> dict[str, Any]:
    """A Claude reply that compacted the conversation before its text, or in its place
    if ``paused``."""
    reply = _claude_reply([*blocks], container=None)
    if paused:
        reply |= {"content": [*blocks], "stop_reason": "compaction"}
    return reply


def _claude_reply(
    content: list[dict[str, Any]], container: str | None
) -> dict[str, Any]:
    """A finished Claude reply that ends in text after ``content``."""
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [*content, {"type": "text", "text": "Everest."}],
        "container": container
        and {"id": container, "expires_at": "2026-01-01T00:00:00Z"},
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def claude_events(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """The events Anthropic streams ``reply`` as, its container named only at the end."""
    unfinished: dict[str, Any] = {"content": [], "container": None, "stop_reason": None}
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**reply, **unfinished}}
    ]
    for index, block in enumerate(reply["content"]):
        opened, delta = block, None
        if block["type"] == "server_tool_use":
            opened = {**block, "input": {}}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"]),
            }
        elif block["type"] == "text":
            opened = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        elif block["type"] == "compaction" and "signature" not in block:
            opened = {**block, "content": None}
            delta = {"type": "compaction_delta", "content": block["content"]}
        events.append(
            {"type": "content_block_start", "index": index, "content_block": opened}
        )
        if delta is not None:
            events.append(
                {"type": "content_block_delta", "index": index, "delta": delta}
            )
        events.append({"type": "content_block_stop", "index": index})
    return [
        *events,
        {
            "type": "message_delta",
            "delta": {
                key: reply[key] for key in ("container", "stop_reason", "stop_sequence")
            },
            "usage": reply["usage"],
        },
        {"type": "message_stop"},
    ]


async def whole_reply(
    llm: BaseChatModel,
    method: str,
    messages: LanguageModelInput = "hi",
    **kwargs: Any,
) -> BaseMessage:
    """The reply to ``messages`` read through ``method`` with ``kwargs`` on the call,
    with a stream's chunks merged."""
    if method == "invoke":
        return llm.invoke(messages, **kwargs)
    if method == "ainvoke":
        return await llm.ainvoke(messages, **kwargs)
    if method == "stream":
        chunks = list(llm.stream(messages, **kwargs))
    else:
        chunks = [chunk async for chunk in llm.astream(messages, **kwargs)]
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged += chunk
    return merged


def make_router() -> Router:
    model_group_gpt4 = "gpt-4"
    model_group_to_test = "gpt-3.5-turbo"
    fake_model_prefix = "azure/fake-deployment-name-"
    fake_models_names = [fake_model_prefix + suffix for suffix in ["1", "2"]]
    fake_api_key = "fakekeyvalue"
    fake_api_version = "XXXX-XX-XX"
    fake_api_base = "https://faketesturl/"

    model_list = [
        {
            "model_name": model_group_gpt4,
            "litellm_params": {
                "model": fake_models_names[0],
                "api_key": fake_api_key,
                "api_version": fake_api_version,
                "api_base": fake_api_base,
            },
        },
        {
            "model_name": model_group_to_test,
            "litellm_params": {
                "model": fake_models_names[1],
                "api_key": fake_api_key,
                "api_version": fake_api_version,
                "api_base": fake_api_base,
            },
        },
    ]
    return Router(model_list)


def serve_requests(
    monkeypatch: pytest.MonkeyPatch,
    reply: Callable[[httpx.Request], httpx.Response],
) -> None:
    """Answer every request litellm sends with ``reply(request)``, in-process.

    Unlike ``serve_http``, the answer can depend on the request.
    """

    def _reply(_: object, request: httpx.Request) -> httpx.Response:
        return reply(request)

    async def _areply(_: object, request: httpx.Request) -> httpx.Response:
        return reply(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _reply)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", _areply)


def stream_reply(
    request: httpx.Request, events: Sequence[dict[str, Any]]
) -> httpx.Response:
    """``events`` as the server-sent events answering ``request``."""
    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(),
        headers={"content-type": "text/event-stream"},
        request=request,
    )


def make_embedding_router() -> Router:
    fake_api_key = "fakekeyvalue"
    model_list = [
        {
            "model_name": "openai/text-embedding-3-small",
            "litellm_params": {
                "model": "openai/text-embedding-3-small",
                "api_key": fake_api_key,
            },
        },
        {
            "model_name": "openai/text-embedding-3-small",
            "litellm_params": {
                "model": "openai/text-embedding-3-small",
                "api_key": fake_api_key,
            },
        },
    ]
    return Router(model_list)


def mock_embedding_response(texts: list[str]) -> MagicMock:
    """Create a mock litellm embedding response."""
    mock_response = MagicMock()
    mock_response.data = [
        {"embedding": [0.1, 0.2, 0.3], "index": i} for i in range(len(texts))
    ]
    return mock_response
