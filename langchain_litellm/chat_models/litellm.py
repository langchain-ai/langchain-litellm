"""LiteLLM chat model integration for LangChain."""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import logging
import os
import re
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import (
    Any,
    Literal,
    Self,
    cast,
    get_args,
)
from urllib.parse import urlsplit

import litellm
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.base import LangSmithParams
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    agenerate_from_stream,
    generate_from_stream,
)
from langchain_core.language_models.llms import create_base_retry_decorator
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    BaseMessageChunk,
    ChatMessage,
    ChatMessageChunk,
    FunctionMessage,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    InvalidToolCall,
    SystemMessage,
    SystemMessageChunk,
    ToolCall,
    ToolCallChunk,
    ToolMessage,
    content as types,
)
from langchain_core.messages.ai import (
    InputTokenDetails,
    OutputTokenDetails,
    UsageMetadata,
)
from langchain_core.messages.block_translators import register_translator
from langchain_core.messages.tool import invalid_tool_call
from langchain_core.messages.utils import (
    convert_to_openai_data_block,
    is_data_content_block,
)
from langchain_core.output_parsers import (
    JsonOutputKeyToolsParser,
    JsonOutputParser,
    PydanticOutputParser,
    PydanticToolsParser,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.utils.pydantic import TypeBaseModel, is_basemodel_subclass
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.types.utils import Delta
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import is_typeddict

from langchain_litellm._version import __version__

logger = logging.getLogger(__name__)

# Per-call kwargs that decide WHERE litellm sends the request.
_DESTINATION_KEYS = ("model", "custom_llm_provider")
# Settings that make litellm or its Router re-send a failed request elsewhere.
_FALLBACK_SETTINGS = (
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
)

# OpenAI's string tool_choice modes, which litellm maps per provider. Any other
# string names a tool.
_TOOL_CHOICE_KEYWORDS = ("auto", "none", "required")

# A provider's key lives in the field named `<provider>_api_key`, so the mapping is
# derived from the declared fields rather than restated. Only litellm provider ids
# that do NOT follow that convention need an entry here.
_PROVIDER_FIELD_ALIASES = {
    "cohere_chat": "cohere",
    "text-completion-openai": "openai",
    "azure_text": "azure",
}


def _provider_api_key_field(cls: type[BaseModel], provider: str | None) -> str | None:
    """Name the field holding this provider's key on ``cls``, or None if it has none.

    Reading ``model_fields`` off the runtime class keeps this honest and lets a
    subclass contribute a provider the base class does not declare.
    """
    if not provider:
        return None
    field = f"{_PROVIDER_FIELD_ALIASES.get(provider, provider)}_api_key"
    return field if field in cls.model_fields else None


def _get_field(source: Any, name: str) -> Any:
    """Retrieve *name* by dict lookup or attribute access.

    litellm hands a response over as a Pydantic model on one path and as the dict
    `model_dump()` produced on another, so neither access alone reaches both.
    """
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def _last_messages_with_response_id(
    messages: list[BaseMessage],
) -> tuple[list[BaseMessage], str | None]:
    """Return turns after the latest Responses API reply, retaining instructions."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage):
            response_id = message.response_metadata.get("id")
            if isinstance(response_id, str) and response_id.startswith("resp_"):
                instructions = [
                    prior
                    for prior in messages[:index]
                    if (converted := _convert_message_to_dict(prior)).get("role")
                    == "system"
                    and isinstance(converted.get("content"), str)
                ]
                return [*instructions, *messages[index + 1 :]], response_id
    return messages, None


def _response_id_metadata(response: Any) -> dict[str, Any]:
    """The reply's id as litellm returns it: the upstream ``resp_`` id from its
    Responses API bridge, a ``chatcmpl-`` id from Chat Completions."""
    response_id = _get_field(response, "id")
    return {"id": response_id} if response_id is not None else {}


# Hosts that serve Claude through litellm's Anthropic message format. An
# `anthropic/` route always does, including Anthropic-compatible endpoints like Kimi's.
_CLAUDE_HOSTS = frozenset({"bedrock", "vertex_ai", "azure_ai"})
# Anthropic's own platforms, whose signatures hold on each other and across models.
_FIRST_PARTY = frozenset({"anthropic", "bedrock", "vertex_ai"})
# The one name every first-party route shares.
_FIRST_PARTY_FAMILY = "anthropic|first-party"
# Where a stored thinking block records the endpoint that signed it.
_ORIGIN = "origin"
# Where it records the history it followed, which a replay must send unchanged.
_PREFIX = "prefix"
# A prefix no history matches, for a block streamed after its reply's text or tool
# call: litellm rebuilds a turn thinking first, so it would move the block.
_AFTER_REPLY = "after-reply"
# Settings litellm turns into the tools a request carries.
_TOOL_SETTINGS = ("tools", "web_search_options", "response_format")
# Settings a replay depends on besides the endpoint.
_REPLAY_SETTINGS = (*_TOOL_SETTINGS, "thinking", "reasoning_effort")
# Roles litellm lifts into the system prompt, wherever they sit.
_SYSTEM_ROLES = frozenset({"system", "developer"})
# Settings that never move a call elsewhere; deployment_id sends it to Azure. Any
# other setting with a value turns replay off, so an unknown one fails closed.
_NON_ROUTING_PARAMS = (
    frozenset(litellm.OPENAI_CHAT_COMPLETION_PARAMS) - {"deployment_id"}
) | {
    # Read by _endpoint_name.
    "model",
    "custom_llm_provider",
    "base_model",
    # Sampling, parameter filtering, retries and bookkeeping.
    "top_k",
    "allowed_openai_params",
    "drop_params",
    "additional_drop_params",
    "num_retries",
    "metadata",
    "extra_body",
    "stream_timeout",
    "tags",
    "litellm_session_id",
    "litellm_trace_id",
    # Request options of the Anthropic and Bedrock formats themselves.
    "context_management",
    "compaction",
    "cache_control",
    "cache_control_injection_points",
    "speed",
    "output_config",
    "guardrailConfig",
    "performanceConfig",
    "requestMetadata",
    # The Bedrock model or inference profile to call, which never changes the host.
    "model_id",
    # Load balancing between the deployments of one Router group.
    "rpm",
    "tpm",
    "itpm",
    "otpm",
    "weight",
    "order",
    "max_parallel_requests",
    # Credentials and regions of the Claude hosts, which never change the signer.
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region_name",
    "aws_profile_name",
    "aws_role_name",
    "aws_session_name",
    "aws_web_identity_token",
    "aws_sts_endpoint",
    "aws_external_id",
    "vertex_project",
    "vertex_location",
    "vertex_credentials",
    "vertex_ai_project",
    "vertex_ai_location",
    "vertex_ai_credentials",
    "azure_ad_token",
    "tenant_id",
    "client_id",
    "client_secret",
}
# Custom pricing, which only feeds litellm's cost tracking.
_PRICING_PREFIXES = (
    "input_cost_per_",
    "output_cost_per_",
    "cache_read_input_",
    "cache_creation_input_",
)


# Endpoint names other integrations use, which ChatLiteLLM would otherwise drop.
_IGNORED_ENDPOINT_NAMES = ("proxy_base_url", "openai_api_base")
# Keys litellm reads for a provider besides <PROVIDER>_API_KEY.
_KEY_ENV_VARS = {"azure": ("AZURE_OPENAI_API_KEY",)}
# Salts the digest naming who issued a reasoning item, which covers credentials.
_ISSUER_SALT = b"langchain-litellm reasoning item issuer"
# Headers that choose the account a Responses API request runs under.
_ACCOUNT_HEADERS = frozenset(
    {"authorization", "api-key", "openai-organization", "openai-project"}
)


# A bare Bedrock model id, which litellm routes to Bedrock, optionally region-prefixed.
_BEDROCK_CLAUDE_ID = re.compile(r"^([a-z]+\.)?anthropic\.claude")


def _endpoint_name(
    model: str | None,
    custom_llm_provider: str | None,
    api_base: str | None,
    base_model: str | None = None,
    *,
    legacy: bool = False,
) -> str | None:
    """Name where a request's replayed thinking signatures would be checked, if at all.

    Only an Anthropic-format route rebuilds a thinking block from a replayed
    ``thinking_blocks`` entry and checks its signature, and a signature holds only
    where it was issued: Kimi's are not Anthropic's, and one gateway URL can serve
    several models. So the name joins the provider, the base litellm sends to and
    the model. Anthropic's own platforms are the exception: the Claude API, Bedrock
    and Vertex accept each other's signatures, for any model, and drop a block a
    model can't read, so they share one name. Anything this cannot place is None,
    which leaves the request as it was. The provider comes from the model prefix,
    not ``litellm.get_llm_provider``, which authenticates some providers while it
    resolves them. ``legacy`` gives the name blocks were stored with before that
    exception, which they keep.
    """
    provider = custom_llm_provider or ""
    # litellm routes a bare model to Anthropic whatever the case of "claude".
    name = (model or "").lower()
    if not provider and "/" in name:
        provider, name = name.split("/", 1)
    if not provider and name.startswith("claude"):
        provider = "anthropic"
    elif not provider and _BEDROCK_CLAUDE_ID.match(name):
        provider = "bedrock"
    claude = "claude" in name or "claude" in (base_model or "")
    if provider != "anthropic" and not (provider in _CLAUDE_HOSTS and claude):
        return None
    base = api_base
    if not base and provider == "anthropic":
        # Where litellm itself sends an Anthropic request with no base configured.
        base = (
            getattr(litellm, "api_base", None)
            or os.environ.get("ANTHROPIC_API_BASE")
            or os.environ.get("ANTHROPIC_BASE_URL")
        )
    where = _server(base)
    if where is None:
        return None
    # Blocks stored before https://github.com/langchain-ai/langchain-litellm/pull/364
    # carry the per-route name, which ``legacy`` keeps matching.
    if not legacy and provider in _FIRST_PARTY and _first_party_server(provider, where):
        return _FIRST_PARTY_FAMILY
    return f"{provider}|{where}|{name}"


def _first_party_server(provider: str, where: str) -> bool:
    """Whether a request goes to Anthropic's own platform for ``provider``.

    A Bedrock or Vertex request with a base of its own may reach a proxy, so only the
    default counts there.
    """
    if not where:
        return True
    url = urlsplit(where)
    return provider == "anthropic" and (url.scheme, url.netloc) == (
        "https",
        "api.anthropic.com",
    )


def _server(base: str | None) -> str | None:
    """The server ``base`` names, without the credentials or query it may carry.

    None when litellm could not parse it either, since litellm rejects such a base.
    """
    try:
        url = urlsplit(base or "")
    except ValueError:
        return None
    # Neither credentials nor a query string changes which server answers.
    host = url.netloc.rpartition("@")[2].lower()
    return url._replace(netloc=host, query="", fragment="").geturl().rstrip("/")


def _signing_endpoint(
    model: str | None,
    custom_llm_provider: str | None,
    api_base: str | None,
    base_model: str | None = None,
    *,
    legacy: bool = False,
) -> str | None:
    """A digest of ``_endpoint_name``, so a stored block never carries an api_base.

    Saved histories keep it, so changing what goes into the name strands their blocks.
    """
    name = _endpoint_name(
        model, custom_llm_provider, api_base, base_model, legacy=legacy
    )
    return None if name is None else hashlib.sha256(name.encode()).hexdigest()[:16]


def _issuing_endpoint(
    model: str | None,
    custom_llm_provider: str | None,
    api_base: str | None,
    api_key: str | None,
    organization: str | None,
    extra_headers: Mapping[str, Any] | None,
) -> str | None:
    """A digest naming who could decrypt a request's Responses API reasoning items.

    OpenAI decrypts an item only for the model and the account that issued it. The
    name joins the provider, the model, every base and every credential litellm may
    read for them, whatever order it reads them in, so any change to one replays
    nothing. Only a model named ``<provider>/responses/<model>`` goes through
    litellm's bridge; others are None.
    """
    provider = custom_llm_provider or ""
    name = model or ""
    if provider and name.startswith(f"{provider}/"):
        name = name.removeprefix(f"{provider}/")
    elif not provider and "/" in name:
        provider, name = name.split("/", 1)
    if not provider or not name.startswith("responses/"):
        return None
    store = _response_store_key(
        provider, api_base, api_key, organization, extra_headers
    )
    if store is None:
        return None
    _, servers, credentials = store
    issuer = "\0".join(
        [provider, name.removeprefix("responses/").lower(), *servers, *credentials]
    )
    return _issuer_digest(issuer)


def _response_store_key(
    provider: str,
    api_base: str | None,
    api_key: str | None,
    organization: str | None,
    extra_headers: Mapping[str, Any] | None,
) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    """Identify a Responses API store without including the model name.

    The values are compared only in memory and must never be logged or included in
    errors: the credentials tuple contains secrets. Keep its sources and order in
    sync with ``_issuing_endpoint``.
    """
    env = provider.upper()
    bases = [
        api_base,
        getattr(litellm, "api_base", None),
        os.environ.get(f"{env}_BASE_URL"),
        os.environ.get(f"{env}_API_BASE"),
    ]
    resolved_servers = [_server(base) for base in bases]
    if any(server is None for server in resolved_servers):
        return None
    servers = tuple(server or "" for server in resolved_servers)
    credentials = [
        api_key,
        getattr(litellm, "api_key", None),
        getattr(litellm, f"{provider}_key", None),
        *(os.environ.get(var) for var in _KEY_ENV_VARS.get(provider, ())),
        os.environ.get(f"{env}_API_KEY"),
        organization,
        # Credentials in a base authenticate the request in place of the key.
        *(urlsplit(base).netloc.rpartition("@")[0] for base in bases if base),
        *(
            f"{header.lower()}={value}"
            for header, value in sorted((extra_headers or {}).items())
            if header.lower() in _ACCOUNT_HEADERS
        ),
    ]
    return (
        provider,
        servers,
        tuple(str(credential or "") for credential in credentials),
    )


@functools.lru_cache(maxsize=64)
def _issuer_digest(issuer: str) -> str:
    """A slow, salted digest of ``issuer``, which holds credentials.

    Saved histories keep it, and a fast hash would let their holder test guesses at
    a weak key offline. scrypt makes each guess costly; the cache pays once a process.
    """
    return hashlib.scrypt(
        issuer.encode(), salt=_ISSUER_SALT, n=2**14, r=8, p=1, dklen=8
    ).hex()


def _responses_api_gap(
    model: str, provider: str, model_info: Mapping[str, Any] | None = None
) -> str | None:
    """Why litellm does not send ``model``, as ``get_llm_provider`` names it for
    ``provider``, to that provider's Responses API, or None when it does.

    Whether litellm bridges a name hangs on its model map, and a provider without a
    Responses API is answered over its chat API instead, so litellm is asked both.
    ``model_info`` is a Router deployment's own. litellm 1.109 and later route that
    deployment by the ``mode`` it sets; earlier ones write the mode into the model map.
    """
    # litellm 1.102 and later answer a name that asks for Chat Completions there, even
    # when told to route every OpenAI call to the Responses API.
    if model.startswith("chat_completions/"):
        return "its name asks for Chat Completions"
    config = litellm.utils.ProviderConfigManager.get_provider_responses_api_config(
        provider=provider, model=model.removeprefix("responses/")
    )
    if config is None:
        return f"litellm has no Responses API for provider {provider!r}"
    check = litellm.main.responses_api_bridge_check
    # Only a litellm that routes a deployment by its own model_info takes it.
    takes_model_info = "deployment_model_info" in inspect.signature(check).parameters
    pinned: dict[str, Any] = (
        {"deployment_model_info": model_info} if takes_model_info else {}
    )
    bridge, sent = check(model=model, custom_llm_provider=provider, **pinned)
    if bridge.get("mode") != "responses":
        return "litellm sends it to Chat Completions"
    # The bridge drops 'responses/' before litellm reads the name, so a routed
    # OpenAI name can still ask for Chat Completions.
    if provider == "openai" and sent.startswith("chat_completions/"):
        return "its name asks for Chat Completions"
    return None


def _refuses_previous_response_id() -> bool:
    """Whether litellm refuses a completion call that continues a stored reply.

    litellm 1.112 and later do, before they build the request, so litellm is asked
    to build one that is never sent.
    """
    try:
        from litellm.completion_extras import responses_api_bridge

        responses_api_bridge.transformation_handler.transform_request(
            model="gpt-4o-mini",
            messages=[],
            optional_params={"previous_response_id": "resp_probe"},
            litellm_params={},
            headers={},
            litellm_logging_obj=None,
        )
    except litellm.UnsupportedParamsError:
        return True
    except Exception:  # noqa: BLE001 - the request is a stub, so other errors are not refusals
        return False
    return False


def _sends_to_responses_api(model: str, provider: str) -> bool:
    """Whether litellm sends ``model`` to ``provider``'s Responses API."""
    return _responses_api_gap(model, provider) is None


def _aliased(model: str | None) -> str | None:
    """The model litellm resolves ``model`` to through its alias map."""
    aliases = litellm.model_alias_map
    return aliases[model] if aliases and model in aliases else model


def _is_claude(model: str | None) -> bool:
    """Whether ``model`` names Claude once litellm's alias map has applied."""
    return "claude" in (_aliased(model) or "").lower()


def _resolve_deployment(
    deployment: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str | None, list[str]]:
    """A call's or deployment's params, model and provider as ``litellm.completion``
    resolves them before it picks the route, and what replaced its model.

    The named credential fills what is missing, the model alias applies, and the
    ``azure`` flag or a ``deployment_id`` forces Azure.
    """
    resolved = dict(deployment)
    litellm.utils.load_credentials_from_list(resolved)
    model: str = resolved["model"]
    provider = resolved.get("custom_llm_provider")
    replaced = []
    aliased = _aliased(model) or model
    if aliased != model:
        replaced.append(f"litellm.model_alias_map renames it {aliased!r}")
        model = aliased
    if resolved.get("azure") is True:
        replaced.append("azure=True makes it an Azure deployment")
        provider = "azure"
    if resolved.get("deployment_id") is not None:
        replaced.append(
            f"its deployment_id {resolved['deployment_id']!r} replaces the model name"
        )
        model, provider = resolved["deployment_id"], "azure"
    return resolved, model, provider, replaced


def _sent_base(params: Mapping[str, Any]) -> str | None:
    """The base litellm sends to: ``base_url`` replaces ``api_base``."""
    base_url = params.get("base_url")
    return base_url if base_url is not None else params.get("api_base")


def _only_endpoint(params: Mapping[str, Any], endpoint: str | None) -> str | None:
    """``endpoint``, unless something could answer this request from another one.

    A setting outside ``_NON_ROUTING_PARAMS``, or a litellm-wide fallback, response
    cache or proxy switch, can answer from elsewhere, so it replays nothing.
    """
    unknown = sorted(
        key
        for key, value in params.items()
        if value
        and key not in _NON_ROUTING_PARAMS
        and not key.startswith(_PRICING_PREFIXES)
    )
    if unknown and endpoint is not None:
        logger.debug("Not replaying: litellm may route on %s.", ", ".join(unknown))
    if (
        unknown
        or litellm.model_fallbacks
        or litellm.cache is not None
        or litellm.use_litellm_proxy is True
        or litellm.get_secret_bool("USE_LITELLM_PROXY") is True
    ):
        return None
    return endpoint


def _signed_thinking_blocks(blocks: Any) -> list[dict[str, Any]]:
    """Keep the thinking blocks a provider can verify, with only the keys it defined.

    A ``thinking`` block counts only with a non-empty ``signature``, which is what
    Anthropic and Bedrock check, and a ``redacted_thinking`` block with its ``data``.
    """
    if not isinstance(blocks, list):
        return []
    kept: list[dict[str, Any]] = []
    for block in blocks:
        block_type = _get_field(block, "type")
        if block_type == "thinking":
            signature = _get_field(block, "signature")
            thinking = _get_field(block, "thinking")
            if isinstance(signature, str) and signature:
                kept.append(
                    {
                        "type": "thinking",
                        "thinking": thinking if isinstance(thinking, str) else "",
                        "signature": signature,
                    }
                )
        elif block_type == "redacted_thinking":
            data = _get_field(block, "data")
            if isinstance(data, str) and data:
                kept.append({"type": "redacted_thinking", "data": data})
    return kept


def _stored_thinking_blocks(
    blocks: Any, origin: str, prefix: str
) -> list[dict[str, Any]]:
    """The signed blocks of a response, each marked with the endpoint that signed it
    and the history it followed.

    The marks go on every block, not once on the message: merging stream chunks
    joins two strings end to end but keeps list items apart.
    """
    return [
        {**block, _ORIGIN: origin, _PREFIX: prefix}
        for block in _signed_thinking_blocks(blocks)
    ]


class _ThinkingBlockAssembler:
    """Rebuild whole thinking blocks from the deltas of one stream.

    litellm streams a thinking block as unsigned text fragments and closes it with a
    signed block, which Anthropic fills with the whole text again and Bedrock
    converse leaves empty. A delta therefore contributes a block only once it is
    complete, so the summed chunks equal what a non-streaming call stores. Each call
    builds its own, so fragments from two streams never meet.
    """

    def __init__(self, origin: str, prefix: str) -> None:
        self._origin = origin
        self._prefix = prefix
        self._pending: list[str] = []
        self._replied = False

    def feed(self, blocks: Any, replied: bool = False) -> list[dict[str, Any]]:
        """Take one delta's blocks; ``replied`` says it also carried text or a tool call."""
        completed = self._completed(blocks)
        self._replied = self._replied or replied
        return completed

    def _completed(self, blocks: Any) -> list[dict[str, Any]]:
        completed: list[dict[str, Any]] = []
        if not isinstance(blocks, list):
            return completed
        for block in blocks:
            block_type = _get_field(block, "type")
            if block_type == "redacted_thinking":
                completed.extend(self._stored([block]))
                self._pending = []
            elif block_type == "thinking":
                closed = self._stored([block])
                if closed:
                    closed[0]["thinking"] = closed[0]["thinking"] or "".join(
                        self._pending
                    )
                    completed.extend(closed)
                    self._pending = []
                else:
                    thinking = _get_field(block, "thinking")
                    if isinstance(thinking, str):
                        self._pending.append(thinking)
        return completed

    def _stored(self, blocks: list[Any]) -> list[dict[str, Any]]:
        prefix = _AFTER_REPLY if self._replied else self._prefix
        return _stored_thinking_blocks(blocks, self._origin, prefix)


def _keep_thinking_blocks(
    result: ChatResult,
    response: Mapping[str, Any],
    binding: tuple[str, str] | None,
) -> ChatResult:
    """Store each choice's signed blocks on its message, marked with ``binding``.

    This runs on whatever ``_create_chat_result`` returns, so a subclass that
    overrides it keeps its signature.
    """
    if binding is None:
        return result
    kept = [
        _stored_thinking_blocks(
            _get_field(_get_field(choice, "message"), "thinking_blocks"), *binding
        )
        for choice in response["choices"]
    ]
    if not any(kept):
        return result
    if len(result.generations) != len(kept):
        logger.warning("Not keeping thinking blocks: generations and choices differ.")
        return result
    for generation, blocks in zip(result.generations, kept, strict=True):
        if blocks:
            generation.message.additional_kwargs["thinking_blocks"] = blocks
    return result


class _UndigestableError(Exception):
    """A message JSON cannot encode, so no later request could match its history."""


def _uncached(value: Any) -> Any:
    """``value`` without cache_control, which Anthropic lets move between requests."""
    if isinstance(value, Mapping):
        return {k: _uncached(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list | tuple):
        return [_uncached(v) for v in value]
    return value


def _canonical(value: Any) -> bytes:
    try:
        sent = json.dumps(
            _uncached(value), sort_keys=True, separators=(",", ":"), default=str
        )
    except (TypeError, RecursionError) as error:
        raise _UndigestableError from error
    return sent.encode()


class _HistoryDigest:
    """Digest what a turn follows as Anthropic checks it: the settings litellm turns
    into tools, every message litellm lifts into the system prompt, then the rest.
    """

    def __init__(
        self, params: Mapping[str, Any], message_dicts: Sequence[Mapping[str, Any]]
    ) -> None:
        tools = {k: params[k] for k in _TOOL_SETTINGS if params.get(k) is not None}
        # litellm adds a placeholder tool when none is bound and a turn holds a tool
        # call, and a code-execution tool for a file it uploads rather than inlines.
        if "tools" not in tools and any(
            d.get("tool_calls") is not None for d in message_dicts
        ):
            tools["dummy_tool"] = True
        if any(
            isinstance(block, Mapping)
            and block.get("type") in ("container_upload", "file")
            for d in message_dicts
            if isinstance(d.get("content"), list)
            for block in d["content"]
        ):
            tools["code_execution"] = True
        system = [d for d in message_dicts if d.get("role") in _SYSTEM_ROLES]
        self._running = hashlib.sha256(_canonical([tools, system]))

    def add(self, message_dict: Mapping[str, Any]) -> None:
        if message_dict.get("role") not in _SYSTEM_ROLES:
            self._running.update(_canonical(message_dict))

    def digest(self) -> str:
        return self._running.hexdigest()[:16]


def _with_blocks(
    message_dict: dict[str, Any], blocks: list[dict[str, Any]]
) -> dict[str, Any]:
    """The turn as replayed. An empty tool-call content goes out as ``None``: litellm
    writes placeholder text into an empty string, which would edit the signed turn."""
    replayed = {**message_dict, "thinking_blocks": blocks}
    if replayed.get("tool_calls") and replayed.get("content") == "":
        replayed["content"] = None
    return replayed


def _replayable_blocks(
    message: AIMessage,
    message_dict: Mapping[str, Any],
    origins: frozenset[str],
    prefix: str,
) -> list[dict[str, Any]]:
    """The blocks ``message`` may carry back after the history digested as ``prefix``."""
    stored = message.additional_kwargs.get("thinking_blocks")
    if not isinstance(stored, list) or not stored:
        return []
    if any(_get_field(block, _ORIGIN) not in origins for block in stored):
        logger.debug(
            "Not replaying a turn's thinking blocks: another endpoint signed them."
        )
        return []
    # Claude signed the turn with its summary in place. It compacts only before it
    # replies or after a server tool, and litellm puts every summary first.
    if _compaction_blocks(message) and (
        "provider_specific_fields" not in message_dict
        or any(
            message.additional_kwargs["provider_specific_fields"].get(name)
            for name in _REPEATED_FIELD_IDS
        )
    ):
        logger.debug(
            "Not replaying a turn's thinking blocks: its summary is held back or moved."
        )
        return []
    blocks = _signed_thinking_blocks(stored)
    # litellm rebuilds a turn as its thinking, then its text, then its tool calls. A
    # reply stops at its one tool call, so blocks before it alone keep their order.
    if any(_get_field(block, _PREFIX) == _AFTER_REPLY for block in stored) or (
        len(blocks) > 1
        and (
            message_dict.get("content") or len(message_dict.get("tool_calls") or []) > 1
        )
    ):
        logger.debug(
            "Not replaying a turn's thinking blocks: litellm would reorder them."
        )
        return []
    if any(_get_field(block, _PREFIX) != prefix for block in stored):
        logger.debug(
            "Not replaying a turn's thinking blocks: the history before them changed."
        )
        return []
    return blocks


def _replayable_turns(
    messages: Sequence[BaseMessage],
    message_dicts: list[dict[str, Any]],
    origins: frozenset[str],
    params: Mapping[str, Any],
) -> dict[int, list[dict[str, Any]]]:
    """The blocks each turn may carry back, by index.

    A turn is checked against the history before it as it would be sent, since an
    earlier turn's replayed blocks are part of it. Under modify_params, litellm drops
    requested thinking for a loop whose last tool call has none, but only when no
    turn carries any; there alone, nothing goes back unless that turn does.
    """
    litellm_may_drop_thinking = litellm.modify_params and bool(
        params.get("thinking") or params.get("reasoning_effort")
    )
    history = _HistoryDigest(params, message_dicts)
    replayable: dict[int, list[dict[str, Any]]] = {}
    last_tool_call_replays = True
    for index, message in enumerate(messages):
        message_dict = message_dicts[index]
        if isinstance(message, AIMessage):
            blocks = _replayable_blocks(
                message, message_dict, origins, history.digest()
            )
            if blocks:
                replayable[index] = blocks
                message_dict = _with_blocks(message_dict, blocks)
            if message_dict.get("tool_calls"):
                last_tool_call_replays = bool(blocks)
        history.add(message_dict)
    if litellm_may_drop_thinking and not last_tool_call_replays:
        return {}
    return replayable


def _compaction_blocks(message: BaseMessage) -> list[dict[str, Any]]:
    """The summaries Claude wrote into this turn, if any."""
    fields = message.additional_kwargs.get("provider_specific_fields")
    blocks = fields.get("compaction_blocks") if isinstance(fields, Mapping) else None
    if not isinstance(message, AIMessage) or not isinstance(blocks, list):
        return []
    return [block for block in blocks if isinstance(block, dict)]


def _asks_for_compaction(params: Mapping[str, Any]) -> bool:
    """Whether litellm sends the header Claude needs to take an unsigned block.

    It does for a compaction edit, in Anthropic's form or in OpenAI's.
    """
    edits = params.get("context_management")
    if isinstance(edits, Mapping):
        edits = edits.get("edits")
    return isinstance(edits, list) and any(
        _get_field(edit, "type") in ("compact_20260112", "compaction") for edit in edits
    )


def _drops_compaction(params: Mapping[str, Any]) -> bool:
    """Whether litellm calls Bedrock's Converse API, which has no compaction.

    It does for Claude on Bedrock unless the model name says ``invoke/``.
    """
    name = (_aliased(params.get("model")) or "").lower()
    provider = params.get("custom_llm_provider") or name.partition("/")[0]
    on_bedrock = provider == "bedrock" or _BEDROCK_CLAUDE_ID.match(name) is not None
    return on_bedrock and "invoke/" not in name


def _attach_compaction_blocks(
    messages: Sequence[BaseMessage],
    message_dicts: list[dict[str, Any]],
    endpoint_for: Callable[[bool], str | None],
) -> None:
    """Send the summaries Claude wrote back to it with the turns that hold them.

    A signed block replaces the turns it sums up, so Claude takes it only as the first
    thing in the conversation and then takes no other. An unsigned one follows the turns
    it sums up. ``endpoint_for`` names the endpoint that takes a signed block, or an
    unsigned one, if any does. A block held back costs nothing while those turns are
    still there, so only one that opens the conversation warns.
    """
    if len(messages) != len(message_dicts):
        return
    turns = [
        index
        for index, message_dict in enumerate(message_dicts)
        if message_dict.get("role") not in _SYSTEM_ROLES
    ]
    held = {index: _compaction_blocks(messages[index]) for index in turns}
    if not any(held.values()):
        return
    opening = held[turns[0]]
    signed = [block for block in opening if block.get("signature")]
    sent: dict[int, list[dict[str, Any]]] = {}
    if endpoint_for(bool(signed)) is None:
        if any(block.get("content") for block in opening):
            logger.warning(
                "Not sending the compaction block this conversation opens with, so the "
                "model does not see the summary of the turns before it. Claude takes "
                "the block only on a request that can reach no other provider nor "
                "Bedrock's Converse API and, unless the block is signed, that asks for "
                "compaction in context_management."
            )
    elif signed:
        sent = {turns[0]: signed}
    else:
        sent = {
            index: [block for block in blocks if not block.get("signature")]
            for index, blocks in held.items()
        }
    for index, blocks in sent.items():
        if blocks:
            fields = {"compaction_blocks": blocks}
            message_dict = {**message_dicts[index], "provider_specific_fields": fields}
            # litellm writes placeholder text into an empty string.
            message_dict["content"] = message_dict.get("content") or None
            message_dicts[index] = message_dict


def _attach_thinking_blocks(
    messages: Sequence[BaseMessage],
    message_dicts: list[dict[str, Any]],
    endpoint: str | None,
    params: Mapping[str, Any],
    *,
    legacy: str | None = None,
) -> tuple[str, str] | None:
    """Put back each turn's thinking blocks where Anthropic will accept them, and say
    what the reply's own blocks must be stored with.

    A turn's blocks go back only when ``endpoint``, the one endpoint this request
    reaches, signed them after exactly the history that precedes the turn now; a
    block stored under the ``legacy`` name of that endpoint counts too. Such
    turns replace their entries in ``message_dicts``. The return value is the
    endpoint and the digest of this request as sent, or None when there is no
    single endpoint or the history cannot be digested.
    """
    holds_blocks = any(
        isinstance(message, AIMessage)
        and message.additional_kwargs.get("thinking_blocks")
        for message in messages
    )
    if endpoint is None:
        if holds_blocks:
            logger.debug("Not replaying thinking blocks: no single signing endpoint.")
        return None
    try:
        replayable: dict[int, list[dict[str, Any]]] = {}
        if holds_blocks and len(messages) != len(message_dicts):
            logger.warning("Not replaying thinking blocks: messages and dicts differ.")
        elif holds_blocks:
            origins = frozenset(o for o in (endpoint, legacy) if o is not None)
            replayable = _replayable_turns(messages, message_dicts, origins, params)
        sent = [
            _with_blocks(message_dict, replayable[index])
            if index in replayable
            else message_dict
            for index, message_dict in enumerate(message_dicts)
        ]
        history = _HistoryDigest(params, sent)
        for message_dict in sent:
            history.add(message_dict)
    except _UndigestableError:
        # Such content still goes out; it just cannot be matched on a later request.
        logger.log(
            logging.WARNING if holds_blocks else logging.DEBUG,
            "Not keeping or replaying thinking blocks: the history cannot be digested.",
        )
        return None
    message_dicts[:] = sent
    return endpoint, history.digest()


def _marked_reasoning_items(items: Any, origin: str) -> list[dict[str, Any]]:
    """A reply's encrypted reasoning items, each marked with the endpoint that issued it.

    An item without encrypted content resolves only while the server keeps its
    response, which store=False and zero-retention accounts rule out. The mark goes
    on every item, so it survives the list concatenation that merges stream chunks.
    """
    if not isinstance(items, list):
        return []
    return [
        {**item, _ORIGIN: origin}
        for item in items
        if isinstance(item, Mapping) and item.get("encrypted_content")
    ]


def _keep_reasoning_items(result: ChatResult, origin: str | None) -> ChatResult:
    """Mark each reply's reasoning items with ``origin``, or drop them without one."""
    for generation in result.generations:
        kwargs = generation.message.additional_kwargs
        if "reasoning_items" not in kwargs:
            continue
        items = kwargs.pop("reasoning_items")
        marked = [] if origin is None else _marked_reasoning_items(items, origin)
        if marked:
            kwargs["reasoning_items"] = marked
    return result


def _attach_reasoning_items(
    messages: Sequence[BaseMessage],
    message_dicts: list[dict[str, Any]],
    endpoint: str | None,
) -> None:
    """Hand each turn's reasoning item back to the endpoint that issued it.

    litellm puts a turn's items ahead of its text and tool calls, which keeps the
    order of a turn with one item only, so a turn with several goes back without any.
    """
    if len(messages) != len(message_dicts):
        return
    for message, message_dict in zip(messages, message_dicts, strict=True):
        items = message.additional_kwargs.get("reasoning_items")
        if (
            not isinstance(message, AIMessage)
            or not isinstance(items, list)
            or not items
        ):
            continue
        if endpoint is None:
            logger.debug("Not replaying reasoning items: no single issuing endpoint.")
        elif len(items) > 1:
            logger.debug(
                "Not replaying a turn's reasoning items: litellm would move them."
            )
        elif any(
            not isinstance(item, Mapping) or item.get(_ORIGIN) != endpoint
            for item in items
        ):
            logger.debug("Not replaying a turn's reasoning items: issued elsewhere.")
        else:
            message_dict["reasoning_items"] = [
                {key: value for key, value in item.items() if key != _ORIGIN}
                for item in items
            ]


def _cost_metadata(response: Any) -> dict[str, Any]:
    """Name what a complete response cost, from whichever field litellm recorded it in.

    litellm settles the figure in `_hidden_params`; `usage` is the fallback.
    """
    cost = _get_field(_get_field(response, "_hidden_params"), "response_cost")
    if cost is None:
        cost = _get_field(_get_field(response, "usage"), "cost")
    return {"response_cost": cost} if cost is not None else {}


def _stream_cost_metadata(chunk: Any) -> dict[str, Any]:
    """Name what a stream cost, from the `usage` litellm puts on its usage chunk.

    A chunk's `_hidden_params` is no source: litellm leaves its cost unset, and a
    Router fallback copies in a 0.0 priced before any token arrived.
    """
    cost = _get_field(_get_field(chunk, "usage"), "cost")
    return {"response_cost": cost} if cost is not None else {}


def _stream_logprobs(choice: Any) -> dict[str, Any]:
    """Name one streamed choice's log probabilities, whose lists langchain joins.

    Together streams a bare number for each token. langchain raises on two of them,
    so they are left out.
    """
    logprobs = _plain_data(_get_field(choice, "logprobs"))
    return {"logprobs": logprobs} if isinstance(logprobs, dict) else {}


def _shifted(annotation: Any, offset: int) -> Any:
    """``annotation`` with its span moved ``offset`` characters later.

    Only litellm's Responses API bridge splits a reply, and it returns the flat shape.
    """
    if not offset or not isinstance(annotation, Mapping):
        return annotation
    moved = {
        key: annotation[key] + offset
        for key in ("start_index", "end_index")
        if isinstance(annotation.get(key), int)
    }
    return {**annotation, **moved}


def _rejoin_split_reply(choices: Sequence[Any], n: int | None) -> Sequence[Any]:
    """Rejoin one reply that litellm split across choices, unless ``n`` asked for several.

    litellm's Responses API bridge gives each text part, and the tool calls, a choice
    of their own. They are joined here as a stream joins them.
    """
    if len(choices) < 2 or (n or 1) > 1:
        return choices
    messages = [choice["message"] for choice in choices]
    message = {
        "role": messages[0]["role"],
        "content": "".join(m.get("content") or "" for m in messages),
        "tool_calls": [call for m in messages for call in m.get("tool_calls") or []],
        "reasoning_content": "".join(
            m.get("reasoning_content") or "" for m in messages
        ),
    }
    items = [item for m in messages for item in m.get("reasoning_items") or []]
    if items:
        message["reasoning_items"] = items
    annotations: list[Any] = []
    offset = 0
    for m in messages:
        annotations += [_shifted(a, offset) for a in m.get("annotations") or []]
        offset += len(m.get("content") or "")
    if annotations:
        message["annotations"] = annotations
    return [{"message": message, "finish_reason": choices[-1].get("finish_reason")}]


def _sends_manual_thinking(
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None,
    params: Mapping[str, Any],
) -> bool:
    """Ask litellm whether ``params`` reach the provider as manual thinking.

    Anthropic refuses a forced tool beside ``thinking.type == "enabled"`` but not
    beside adaptive thinking, and litellm decides per model which one a call sends.
    """
    thinking = litellm.utils.validate_and_fix_thinking_param(params.get("thinking"))
    effort = params.get("reasoning_effort")
    if thinking is None and effort is None:
        return False
    # litellm swaps an alias in before it resolves the provider.
    model = _aliased(model) or model
    try:
        bare_model, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=custom_llm_provider, api_base=api_base
        )
    except litellm.BadRequestError:
        # A routed name that litellm resolves only when the call is made.
        return False
    mapped = litellm.get_optional_params(
        model=bare_model,
        custom_llm_provider=provider,
        drop_params=True,
        thinking=thinking,
        reasoning_effort=effort,
        max_tokens=params.get("max_tokens"),
    ).get("thinking")
    return isinstance(mapped, dict) and mapped.get("type") == "enabled"


def _refuses_forced_tools(model: str | None, custom_llm_provider: str | None) -> bool:
    """Whether litellm's model map marks ``model`` as refusing a forced tool.

    The map keys a model both with and without a provider prefix, so each form is
    read by name. Never through ``litellm.get_llm_provider``, which prints a banner
    for a name it cannot route and logs in to some providers.
    """
    name = _aliased(model)
    if not name:
        return False
    prefix, _, bare = name.partition("/")
    names = [name]
    if custom_llm_provider:
        names.append(f"{custom_llm_provider}/{name}")
    if bare and prefix in litellm.provider_list:
        names.append(bare)
    return any(AnthropicModelInfo.forced_tool_use_unsupported(n) for n in names)


def _force_named_built_in_tools(
    tool_choice: dict[str, Any] | str | bool | None, tools: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any] | str | bool | None]:
    """Return the tools and choice that force the bound built-in tools a choice names.

    litellm refuses a choice such as ``{"type": "web_search"}``, so only the named tools
    go, with ``"required"``. A choice names one by its type and, for an MCP server, its
    label. A tool with a name is chosen by that name, so it never counts here, and any
    other choice comes back as given, beside every tool.
    """
    named: dict[str, Any]
    if isinstance(tool_choice, str):
        # A tool's name outranks a built-in tool's type.
        if any(tool.get("function", tool).get("name") == tool_choice for tool in tools):
            return tools, tool_choice
        named = {"type": tool_choice}
    elif isinstance(tool_choice, dict) and "type" in tool_choice:
        named = tool_choice
    else:
        return tools, tool_choice

    chosen = [
        tool
        for tool in tools
        if tool.get("type") != "function"
        and "name" not in tool
        and named.items()
        <= {key: tool[key] for key in ("type", "server_label") if key in tool}.items()
    ]
    return (chosen, "required") if chosen else (tools, tool_choice)


class ChatLiteLLMException(Exception):
    """Exception raised for errors in the LiteLLM integration."""


def _copy_containers(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Copy dicts and lists recursively, leaving anything else shared.

    Deep enough that a caller cannot mutate this model's configuration through the
    params it is handed, and shallow enough not to fail on a client object or any
    other value that cannot be copied. ``copy.copy`` rather than a fresh literal so
    a defaultdict keeps its factory, and ``memo`` so a self-referential value ends.
    """
    memo = {} if memo is None else memo
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, dict):
        copied_dict = copy.copy(value)
        memo[id(value)] = copied_dict
        for key, item in value.items():
            copied_dict[key] = _copy_containers(item, memo)
        return copied_dict
    if isinstance(value, list):
        copied_list = copy.copy(value)
        memo[id(value)] = copied_list
        for index, item in enumerate(value):
            copied_list[index] = _copy_containers(item, memo)
        return copied_list
    return value


def _create_retry_decorator(
    llm: ChatLiteLLM,
    run_manager: AsyncCallbackManagerForLLMRun | CallbackManagerForLLMRun | None = None,
) -> Callable[[Any], Any]:
    """Return a tenacity retry decorator preconfigured for LiteLLM transient errors."""

    errors = [
        litellm.Timeout,
        litellm.APIError,
        litellm.APIConnectionError,
        litellm.RateLimitError,
    ]
    return create_base_retry_decorator(
        error_types=errors, max_retries=llm.max_retries, run_manager=run_manager
    )


def _reasoning_summary(items: Any) -> str | None:
    """Join original reasoning summaries without inventing separators, as streaming does."""
    if not isinstance(items, list):
        return None
    texts = [
        text
        for item in items
        for summary in _get_field(item, "summary") or []
        if isinstance(text := _get_field(summary, "text"), str)
    ]
    return "".join(texts) if texts else None


def _convert_dict_to_message(_dict: Mapping[str, Any]) -> BaseMessage:
    role = _dict["role"]
    if role == "user":
        return HumanMessage(content=_dict["content"])
    elif role == "assistant":
        content = _dict.get("content", "") or ""

        additional_kwargs: dict[str, Any] = {}
        tool_calls = []
        invalid_tool_calls: list[InvalidToolCall] = []

        if _dict.get("function_call"):
            additional_kwargs["function_call"] = dict(_dict["function_call"])

        if _dict.get("tool_calls"):
            additional_kwargs["tool_calls"] = _plain_data(_dict["tool_calls"])

            # Populate standard tool_calls attribute
            for tc in _dict["tool_calls"]:
                # A custom tool takes one freeform string, which LangChain hands a
                # single-input tool as __arg1.
                if (custom := _get_field(tc, "custom")) is not None:
                    tool_calls.append(
                        ToolCall(
                            name=custom["name"],
                            args={"__arg1": custom["input"]},
                            id=tc["id"],
                        )
                    )
                    continue
                try:
                    # Handle both dict and object (Pydantic) access safely
                    tc_id = (
                        tc.get("id")
                        if isinstance(tc, dict)
                        else getattr(tc, "id", None)
                    )

                    func = (
                        tc.get("function")
                        if isinstance(tc, dict)
                        else getattr(tc, "function", None)
                    )
                    if func:
                        func_name = (
                            func.get("name")
                            if isinstance(func, dict)
                            else getattr(func, "name", None)
                        )
                        func_args = (
                            func.get("arguments")
                            if isinstance(func, dict)
                            else getattr(func, "arguments", None)
                        )

                        # Handle JSON String arguments (e.g., OpenAI)
                        if isinstance(func_args, str):
                            try:
                                func_args = json.loads(func_args)
                            except json.JSONDecodeError:
                                # Arguments that don't parse cannot be recovered,
                                # so report the call as invalid rather than
                                # dispatching the tool with no arguments. Matches
                                # langchain_core's default_tool_parser, which keeps
                                # the raw string for inspection.
                                invalid_tool_calls.append(
                                    invalid_tool_call(
                                        name=func_name,
                                        args=func_args,
                                        id=tc_id,
                                        error=None,
                                    )
                                )
                                continue

                        # Ensure args is a dict (e.g., already parsed Dict from Vertex)
                        if not isinstance(func_args, dict):
                            func_args = {}

                        tool_calls.append(
                            ToolCall(
                                name=func_name or "", args=func_args, id=tc_id or ""
                            )
                        )
                except Exception:  # noqa: BLE001, S110
                    # Prevent crash on malformed tool call
                    pass

        reasoning_content = _reasoning_summary(
            _dict.get("reasoning_items")
        ) or _dict.get("reasoning_content")
        if reasoning_content:
            additional_kwargs["reasoning_content"] = reasoning_content
        # Kept only once marked with their issuer: see _keep_reasoning_items.
        if _dict.get("reasoning_items"):
            additional_kwargs["reasoning_items"] = list(_dict["reasoning_items"])
        # Citations as litellm returns them; content_blocks shows them: see
        # _content_blocks_with_citations.
        if _dict.get("annotations"):
            additional_kwargs["annotations"] = list(_dict["annotations"])

        # Check standard field first, then fallback to Vertex specific field
        provider_specific_fields = _dict.get("provider_specific_fields")
        if not provider_specific_fields:
            provider_specific_fields = _dict.get("vertex_ai_grounding_metadata")

        if provider_specific_fields:
            additional_kwargs["provider_specific_fields"] = _plain_data(
                provider_specific_fields
            )

        return AIMessage(
            content=content,
            additional_kwargs=additional_kwargs,
            tool_calls=tool_calls,
            invalid_tool_calls=invalid_tool_calls,
        )

    elif role == "system":
        return SystemMessage(content=_dict["content"])
    elif role == "function":
        return FunctionMessage(content=_dict["content"], name=_dict["name"])
    elif role == "tool":
        return ToolMessage(content=_dict["content"], tool_call_id=_dict["tool_call_id"])
    else:
        return ChatMessage(content=_dict["content"], role=role)


def _url_citation(annotation: Any) -> dict[str, Any] | None:
    """A url_citation annotation as a standard citation, or None for anything else."""
    if not isinstance(annotation, Mapping) or annotation.get("type") != "url_citation":
        return None
    nested = annotation.get("url_citation")
    fields = nested if isinstance(nested, Mapping) else annotation
    url, title = fields.get("url"), fields.get("title")
    if not isinstance(url, str) or not url:
        return None
    citation: dict[str, Any] = {"type": "citation", "url": url}
    if isinstance(title, str) and title:
        citation["title"] = title
    span = [fields.get("start_index"), fields.get("end_index")]
    if all(isinstance(index, int) for index in span):
        citation["start_index"], citation["end_index"] = span
    elif any(index is not None for index in span):
        return None  # Half a span points nowhere.
    return citation


def _content_blocks_with_citations(
    message: AIMessage,
) -> list[types.ContentBlock]:
    """content_blocks with a reply's url citations on its text.

    Content stays the string litellm returned, so langchain-core's own parsing never
    sees the citations. It gets the same message with that text as a block carrying
    them, and builds everything else as it would.
    """
    annotations = message.additional_kwargs.get("annotations")
    citations = [
        citation
        for citation in map(
            _url_citation, annotations if isinstance(annotations, list) else []
        )
        if citation is not None
    ]
    if not citations or not isinstance(message.content, str):
        raise NotImplementedError
    # A reply needs text to cite, but a stream's delta can carry the citations alone:
    # core's v1 merge joins that block onto the text before it.
    if not message.content and not isinstance(message, AIMessageChunk):
        raise NotImplementedError
    # List content comes straight back here and is declined, so core parses the copy.
    cited = message.model_copy(
        update={
            "content": [
                {"type": "text", "text": message.content, "annotations": citations}
            ]
        }
    )
    return cited.content_blocks


def _chunk_content_blocks(chunk: AIMessageChunk) -> list[types.ContentBlock]:
    """A chunk's content_blocks, with its tool calls numbered apart from its text.

    A v1 stream joins blocks that share a number. A provider numbers its calls from 0,
    as langchain-core does the text, so under that number a call joins the text.
    """
    if not chunk.tool_call_chunks or chunk.chunk_position == "last":
        return _content_blocks_with_citations(chunk)
    # The copy comes straight back here with no calls, so the branch above parses it.
    rest = chunk.model_copy(update={"tool_calls": [], "tool_call_chunks": []})
    return [
        *rest.content_blocks,
        *(
            types.ToolCallChunk(
                type="tool_call_chunk",
                id=call["id"],
                name=call["name"],
                args=call["args"],
                index=f"lc_tc_{call['index']}",
            )
            for call in chunk.tool_call_chunks
        ),
    ]


register_translator("litellm", _content_blocks_with_citations, _chunk_content_blocks)


def _tool_call_chunk(raw: Any) -> ToolCallChunk:
    """A streamed tool call as a chunk; any of its fields may be missing on a delta."""
    if (custom := _get_field(raw, "custom")) is None:
        function = _get_field(raw, "function")
        name = _get_field(function, "name")
        args = _get_field(function, "arguments")
    else:
        # Core joins a call's chunks and parse_partial_json closes the result, so the
        # chunk naming the call opens the JSON and each one adds its input escaped.
        name = _get_field(custom, "name")
        opener = '{"__arg1": "' if name else ""
        args = opener + json.dumps(_get_field(custom, "input") or "")[1:-1]
    return ToolCallChunk(
        name=name, args=args, id=_get_field(raw, "id"), index=_get_field(raw, "index")
    )


def _plain_data(value: Any) -> Any:
    """``value`` with the SDK objects in it dumped: langchain cannot load them again."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Mapping):
        return {key: _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    return value


# The provider fields that repeat every entry so far, and what names each entry.
_REPEATED_FIELD_IDS = {
    "web_search_calls": "id",
    "web_search_results": "tool_use_id",
    "tool_results": "tool_use_id",
    "code_interpreter_results": "id",
    "server_tool_calls": "id",
}


def _with_whole_compactions(
    fields: Mapping[str, Any], seen: dict[tuple[str, Any], Any]
) -> Mapping[str, Any]:
    """One delta's provider fields, with each compaction block only once it is whole.

    Claude starts a block empty and sends its summary after it. litellm repeats every
    block so far with the start, and only newer releases do so with the summary too. A
    block has no id to tell those repeats by, so this puts each together from its start
    and its summary. It goes out with the first delta after them.
    """
    key = ("compaction_blocks", None)
    block = seen.pop(key, None)
    blocks = fields.get("compaction_blocks") or []
    if not block and not blocks:
        return fields
    if block and (summary := fields.get("compaction_delta")):
        blocks = []
        if (text := summary.get("content")) is not None:
            block = {**block, "content": (block.get("content") or "") + text}
    elif blocks and "compaction_start" in fields:
        blocks, block = [block] if block else [], blocks[-1]
    elif block:
        blocks, block = [block, *blocks], None
    if block:
        seen[key] = block
    others = {name: value for name, value in fields.items() if name != key[0]}
    return {**others, key[0]: blocks} if blocks else others


def _with_new_entries(
    fields: Any, seen: dict[tuple[str, Any], Any], last: bool = False
) -> Any:
    """One delta's provider fields, with only the finished entries not sent before.

    litellm repeats every entry so far in each delta, web search calls as a list for
    Gemini and by tool id for Claude, while langchain adds up what the chunks of a
    stream carry. So each goes out once, when it is done, in the list an unstreamed
    reply has. litellm names the container of a code run only as the reply ends, so a
    run waits for that name, or for the ``last`` delta if the reply names none.

    ``seen`` maps an entry's field and id to None once it went out, or to the entry
    while it waits.
    """
    if fields and not isinstance(fields, Mapping):
        return fields
    fields = _with_whole_compactions(fields or {}, seen) or None
    if last and (waiting := [run for run in seen.values() if run is not None]):
        fields = {"code_interpreter_results": waiting, **(fields or {})}
    if not fields or fields.keys().isdisjoint(_REPEATED_FIELD_IDS):
        return fields
    kept: dict[str, Any] = {}
    for field, entries in fields.items():
        if field not in _REPEATED_FIELD_IDS or not entries:
            kept[field] = entries
            continue
        new = []
        for entry in entries.values() if isinstance(entries, Mapping) else entries:
            entry_id = entry.get(_REPEATED_FIELD_IDS[field])
            running = entry.get("status") in ("in_progress", "searching")
            if running or seen.get((field, entry_id), entry) is None:
                continue
            waits = False
            if entry_id is not None:
                unnamed = entry.get("container_id") is None
                waits = field == "code_interpreter_results" and unnamed and not last
                seen[field, entry_id] = entry if waits else None
            if not waits:
                new.append(entry)
        if new:
            kept[field] = new
    return kept or None


def _convert_delta_to_message_chunk(
    delta: Delta | dict[str, Any],
    default_class: type[BaseMessageChunk],
    thinking: _ThinkingBlockAssembler | None = None,
    reasoning: str | None = None,
    seen_entries: dict[tuple[str, Any], Any] | None = None,
    last: bool = False,
) -> BaseMessageChunk:
    """``reasoning`` is the endpoint issuing this stream's reasoning items, if kept.
    ``seen_entries`` is what `_with_new_entries` keeps for this stream, and ``last``
    says that the reply ends with this delta."""
    # Handle both Delta objects and dicts
    if isinstance(delta, dict):
        role = delta.get("role")
        content = delta.get("content") or ""
        function_call = delta.get("function_call")
        raw_tool_calls = delta.get("tool_calls")
        reasoning_content = delta.get("reasoning_content")
        # Check standard field first, then fallback to Vertex specific field
        provider_specific_fields = delta.get("provider_specific_fields")
        if not provider_specific_fields:
            provider_specific_fields = delta.get("vertex_ai_grounding_metadata")
    else:
        # Safely access attributes with getattr
        role = getattr(delta, "role", None)
        content = getattr(delta, "content", "") or ""
        function_call = getattr(delta, "function_call", None)
        raw_tool_calls = getattr(delta, "tool_calls", None)
        reasoning_content = getattr(delta, "reasoning_content", None)

        # Check standard field first, then fallback to Vertex specific field
        provider_specific_fields = getattr(delta, "provider_specific_fields", None)
        if not provider_specific_fields:
            provider_specific_fields = getattr(
                delta, "vertex_ai_grounding_metadata", None
            )

    additional_kwargs: dict[str, Any] = {}
    if function_call:
        additional_kwargs["function_call"] = dict(function_call)
    if reasoning_content:
        additional_kwargs["reasoning_content"] = reasoning_content
    if thinking is not None:
        thinking_blocks = thinking.feed(
            _get_field(delta, "thinking_blocks"),
            replied=bool(content or raw_tool_calls),
        )
        if thinking_blocks:
            additional_kwargs["thinking_blocks"] = thinking_blocks
    if reasoning is not None:
        items = _marked_reasoning_items(_get_field(delta, "reasoning_items"), reasoning)
        if items:
            additional_kwargs["reasoning_items"] = items
    if annotations := _get_field(delta, "annotations"):
        additional_kwargs["annotations"] = list(annotations)

    provider_specific_fields = _with_new_entries(
        _plain_data(provider_specific_fields),
        {} if seen_entries is None else seen_entries,
        last,
    )
    if provider_specific_fields is not None:
        additional_kwargs["provider_specific_fields"] = provider_specific_fields

    tool_call_chunks = []
    if raw_tool_calls:
        additional_kwargs["tool_calls"] = _plain_data(raw_tool_calls)
        tool_call_chunks = [_tool_call_chunk(rtc) for rtc in raw_tool_calls]

    if role == "user" or default_class == HumanMessageChunk:
        return HumanMessageChunk(content=content)
    elif role == "assistant" or default_class == AIMessageChunk:
        return AIMessageChunk(
            content=content,
            additional_kwargs=additional_kwargs,
            tool_call_chunks=tool_call_chunks,
            # Only the first chunk carries the label otherwise, and without it core
            # builds this chunk's content_blocks itself: see _chunk_content_blocks.
            response_metadata=(
                {"model_provider": "litellm"}
                if tool_call_chunks or "annotations" in additional_kwargs
                else {}
            ),
        )
    elif role == "system" or default_class == SystemMessageChunk:
        return SystemMessageChunk(content=content)
    elif role == "function" or default_class == FunctionMessageChunk:
        if isinstance(delta, dict):
            func_args = function_call.get("arguments", "") if function_call else ""
            func_name = function_call.get("name", "") if function_call else ""
        else:
            func_args = function_call.arguments if function_call else ""
            func_name = function_call.name if function_call else ""
        return FunctionMessageChunk(content=func_args, name=func_name)
    elif role or default_class == ChatMessageChunk:
        return ChatMessageChunk(content=content, role=role)  # type: ignore[arg-type]
    else:
        return default_class(content=content)  # type: ignore[call-arg]


def _lc_tool_call_to_openai_tool_call(
    tool_call: ToolCall, *, custom: bool
) -> dict[str, Any]:
    if custom:
        if tool_call["args"].keys() != {"__arg1"}:
            raise ValueError(
                f"Tool call {tool_call['id']!r} calls the custom tool "
                f"{tool_call['name']!r}, which takes one string, so its args must be "
                f"{{'__arg1': <input>}}; got the keys {sorted(tool_call['args'])}."
            )
        return {
            "type": "custom",
            "id": tool_call["id"],
            "custom": {"name": tool_call["name"], "input": tool_call["args"]["__arg1"]},
        }
    return {
        "type": "function",
        "id": tool_call["id"],
        "function": {
            "name": tool_call["name"],
            "arguments": json.dumps(tool_call["args"]),
        },
    }


# "reasoning" is the standard block langchain-core's content_blocks builds from
# provider thinking; blocks it doesn't recognize it wraps as non_standard.
_SKIPPED_CONTENT_BLOCK_TYPES = frozenset(
    {"tool_use", "tool_call", "thinking", "redacted_thinking", "reasoning"}
)


def _is_skipped_content_block(block: dict[str, Any]) -> bool:
    if block.get("type") == "non_standard":
        value = block.get("value")
        return isinstance(value, dict) and _is_skipped_content_block(value)
    return block.get("type") in _SKIPPED_CONTENT_BLOCK_TYPES


def _collapse_text_only_content(content: list[Any]) -> str | list[Any]:
    """Join a list of bare strings into one string, else type each bare string.

    A bare string is not a content part, so beside other items it goes out as a
    text block; dicts and any other item pass through. An empty list joins to "".
    """
    if all(isinstance(item, str) for item in content):
        return "".join(content)
    return [
        {"type": "text", "text": item} if isinstance(item, str) else item
        for item in content
    ]


def _convert_message_to_dict(
    message: BaseMessage,
    *,
    answered_tool_call_ids: set[str] | None = None,
) -> dict[str, Any]:
    # Capture the original content from the message
    content = message.content

    # Handle multimodal content conversion if the content is a list
    if isinstance(content, list):
        new_content: list[Any] = []
        for item in content:
            if isinstance(item, dict):
                # Check for LiteLLM's native format which expects a 'file' key
                # Preserve this format exactly as-is to avoid breaking existing LiteLLM implementations
                if item.get("type") == "file" and "file" in item:
                    new_content.append(item)

                # Check for LangChain's standard multimodal format (e.g., 'media', 'image_url')
                # Convert these to the OpenAI/LiteLLM compatible format using the core utility
                elif is_data_content_block(item):
                    converted = convert_to_openai_data_block(item)
                    if isinstance(file_payload := converted.get("file"), dict):
                        # Core normalization moves nested file fields (e.g.,
                        # format and video_metadata) into file_-prefixed extras.
                        # Restore them for LiteLLM after converting back.
                        file_payload.update(
                            {
                                key.removeprefix("file_"): value
                                for key, value in (item.get("extras") or {}).items()
                                if key.startswith("file_")
                            }
                        )
                    new_content.append(converted)

                # Skip tool calls and reasoning: tool calls go out via
                # message.tool_calls, reasoning via reasoning_content, and signed
                # thinking only via thinking_blocks, where replay checks its signer.
                # DeepSeek, for one, rejects a reasoning block sent as content.
                elif _is_skipped_content_block(item):
                    continue

                # Citations are output only, and providers reject a key they do not know.
                elif item.get("type") == "text" and "annotations" in item:
                    new_content.append(
                        {
                            key: value
                            for key, value in item.items()
                            if key != "annotations"
                        }
                    )

                # Pass through standard text blocks or other unrecognized dict formats unchanged
                else:
                    new_content.append(item)
            else:
                # Append non-dict items (like strings) directly
                new_content.append(item)

        # Update content with the processed list.
        # If filtering removed all blocks, collapse to empty string so the
        # provider doesn't receive an empty list.
        content = _collapse_text_only_content(new_content)

    # Initialize the message dictionary with the processed content
    message_dict: dict[str, Any] = {"content": content}

    # Determine the role and specific attributes based on the message type
    if isinstance(message, ChatMessage):
        message_dict["role"] = message.role
    elif isinstance(message, HumanMessage):
        message_dict["role"] = "user"
    elif isinstance(message, AIMessage):
        message_dict["role"] = "assistant"
        # specific handling for function and tool calls in AI messages
        if "function_call" in message.additional_kwargs:
            message_dict["function_call"] = message.additional_kwargs["function_call"]
        if message.tool_calls:
            # Only the reply as litellm returned it records which tools are custom.
            custom_tools = {
                _get_field(custom, "name")
                for raw in message.additional_kwargs.get("tool_calls") or []
                if (custom := _get_field(raw, "custom")) is not None
            }
            message_dict["tool_calls"] = [
                _lc_tool_call_to_openai_tool_call(tc, custom=tc["name"] in custom_tools)
                for tc in message.tool_calls
            ]
        # Avoid sending raw malformed tool call arguments back to the provider.
        elif (
            "tool_calls" in message.additional_kwargs and not message.invalid_tool_calls
        ):
            message_dict["tool_calls"] = message.additional_kwargs["tool_calls"]

        # An answered invalid call must go back with its ToolMessage, or the
        # response is orphaned and the provider rejects the request. Send {}
        # rather than the malformed arguments, which litellm rejects for
        # Anthropic and Gemini; the error ToolMessage already reports the failure.
        if answered_tool_call_ids:
            for tc in message.invalid_tool_calls:
                if tc["id"] in answered_tool_call_ids:
                    message_dict.setdefault("tool_calls", []).append(
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": "{}",
                            },
                        }
                    )
        # Read by OpenAI-compatible reasoning providers and Gemini. litellm never
        # builds an Anthropic or Bedrock thinking block from it: see thinking_blocks.
        if "reasoning_content" in message.additional_kwargs:
            message_dict["reasoning_content"] = message.additional_kwargs[
                "reasoning_content"
            ]
    elif isinstance(message, SystemMessage):
        message_dict["role"] = "system"
    elif isinstance(message, FunctionMessage):
        message_dict["role"] = "function"
        message_dict["name"] = message.name
    elif isinstance(message, ToolMessage):
        message_dict["role"] = "tool"
        message_dict["tool_call_id"] = message.tool_call_id
    else:
        # ValueError, not TypeError: callers already catch this one.
        raise ValueError(f"Got unknown type {message}")  # noqa: TRY004

    # Attach the name field if it exists in additional arguments
    if "name" in message.additional_kwargs:
        message_dict["name"] = message.additional_kwargs["name"]

    return message_dict


def _drop_langchain_fields(message_dict: dict[str, Any]) -> None:
    """Drop from the content what only LangChain reads and some providers refuse.

    That is a text block's id, index and extras, the fields of a tool call that a v1
    stream joined to it, and the block of a call whose arguments do not parse.
    """
    content = message_dict.get("content")
    if not isinstance(content, list):
        return
    kept: list[Any] = []
    for block in content:
        kind = _get_field(block, "type")
        if kind == "text":
            kept.append(
                {
                    key: value
                    for key, value in block.items()
                    if key not in ("id", "index", "extras", "name", "args")
                }
            )
        elif kind not in ("tool_call_chunk", "invalid_tool_call"):
            kept.append(block)
    # None beside a tool call: litellm writes placeholder text into an empty string.
    message_dict["content"] = kept or (None if message_dict.get("tool_calls") else "")


class ChatLiteLLM(BaseChatModel):
    """Chat model that uses the LiteLLM API.

    A reply's url citations that litellm returns as ``annotations`` are kept in
    ``additional_kwargs["annotations"]``, with a split reply's later spans shifted
    onto the joined text, and ``content`` stays a string. ``content_blocks``, and
    ``output_version="v1"``, show them as standard citations on the text, streamed
    or not, in any process that imports ``langchain_litellm``. Spans are the offsets
    litellm reports, which for Gemini grounding are bytes within a part. A reply
    streamed through litellm's Responses API bridge carries none: litellm drops them.

    A call to a custom (freeform) tool reaches ``tool_calls``, streamed or not, with
    its input as ``args={"__arg1": input}``, the one argument a single-input
    LangChain ``Tool`` takes, and goes back to the provider as a custom call.
    litellm's Responses API bridge returns one as a function call instead, with the
    raw input as its arguments.
    """

    model_config = ConfigDict(hide_input_in_errors=True)
    """Keep the caller's input, credentials included, out of validation errors."""

    client: Any = None  #: :meta private:
    model: str
    """The model to call, named as litellm routes it: ``"<provider>/<model>"``.

    Any provider the installed litellm routes works as is. One it lacks raises
    litellm's own ``BadRequestError``: a new provider takes a newer litellm, not a
    change here.

    Required: there is no default, since any model picked here is one its provider
    will eventually retire. ``model_name`` given alone stands in for it.
    """
    model_name: str | None = None
    """Sent in place of ``model`` when set."""
    stream_options: dict[str, Any] | None = None
    """``stream_options`` sent when streaming, ``{"include_usage": True}`` if unset.

    A per-call ``stream_options`` wins over ``model_kwargs``, which wins over this.
    """
    openai_api_key: str | None = Field(default=None, repr=False)
    azure_api_key: str | None = Field(default=None, repr=False)
    anthropic_api_key: str | None = Field(default=None, repr=False)
    replicate_api_key: str | None = Field(default=None, repr=False)
    cohere_api_key: str | None = Field(default=None, repr=False)
    openrouter_api_key: str | None = Field(default=None, repr=False)
    huggingface_api_key: str | None = Field(default=None, repr=False)
    together_ai_api_key: str | None = Field(default=None, repr=False)
    api_key: str | None = Field(default=None, repr=False)
    streaming: bool = False
    api_base: str | None = None
    """Endpoint override for the upstream provider.

    Also accepts ``base_url`` as an alias (normalized in ``validate_environment``)
    for consistency with the rest of the LangChain ecosystem (e.g. ``ChatOpenAI``,
    ``ChatAnthropic``) and with ``init_chat_model(..., base_url=...)``. A non-None
    ``api_base`` wins; ``base_url`` fills in when ``api_base`` is unset or None,
    so a config built from ``os.getenv`` still reaches the endpoint. The alias is
    read at construction only: a per-call ``base_url`` goes to litellm as is, and
    litellm prefers it over ``api_base``."""
    organization: str | None = None
    custom_llm_provider: str | None = None
    use_responses_api: bool | None = None
    """Send calls to the provider's Responses API instead of Chat Completions.

    litellm translates each request and reply, so calls are written as usual, but
    it drops Chat Completions-only params such as ``stop`` and ``n``. The call is
    resolved as litellm resolves it, through named credentials, ``base_url``, model
    aliases and the ``azure`` flag. A model litellm cannot bridge raises
    ``ValueError``, as does a ``deployment_id``, which litellm puts in place of the
    model: name the model ``azure/<deployment>`` instead. A name litellm would send
    as another model raises it as well: litellm drops every ``responses/`` from a
    routed name, so behind a proxy ``openai/responses/gpt-4o-mini`` would arrive as
    ``openai/gpt-4o-mini``. So does an OpenAI name that asks litellm for Chat
    Completions, such as ``openai/chat_completions/<model>``. Any fallback raises too,
    since litellm sends it under its own name; to keep fallbacks, drop the flag and
    name the model and each fallback ``<provider>/responses/<model>``. ``None`` and
    ``False`` leave the route to litellm, which sends some models, such as
    ``gpt-5-pro``, there anyway. On ``ChatLiteLLMRouter`` the flag checks the
    Router's deployments rather than renaming them.

    A reply's reasoning item goes back on later turns when it carries encrypted
    content, the turn holds no other, and the model, endpoint and credentials are
    the ones that issued it, since only there can it be decrypted. Ask for the
    content with ``model_kwargs={"extra_body": {"include":
    ["reasoning.encrypted_content"]}}``, adding ``"store": False`` for stateless
    turns. Of a reply it does not stream, litellm before 1.109 keeps only the last
    item, as later releases still do for every provider but OpenAI. Calls litellm
    routes to the Responses API on its own keep none."""
    use_previous_response_id: bool = False
    """Chain Responses API calls through the latest stored response.

    Each call sends the id of the latest ``AIMessage`` whose ``response_metadata``
    holds a Responses API id (``resp_...``) as ``previous_response_id``, with only
    the turns after that message, through litellm's Responses API. String system
    messages go again as instructions, since the server never carries instructions
    over. From 1.110.2, litellm first lists the chain's stored input and strips any
    system prompt stored there from the instructions. A caller's own
    ``previous_response_id`` leaves the history as given.

    It needs litellm below 1.112. Later releases refuse the id in completion calls,
    so there every call raises ``ValueError``, the first included. Remove the option
    and pass the full message history.

    Set it on the model: a per-call or ``model_kwargs`` value raises ``ValueError``,
    as do ``store=False`` and any fallback, since a fallback may answer from a store
    that never issued the id. On ``ChatLiteLLMRouter`` it checks the deployments
    rather than renaming them, and the group must share one response store.
    """
    base_model: str | None = None
    extra_headers: dict[str, str] | None = Field(default=None, repr=False)
    request_timeout: float | tuple[float, float] | None = None
    temperature: float | None = None
    """Run inference with this temperature. Must be in the closed
       interval [0.0, 2.0]."""
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Holds any model parameters valid for API call not explicitly specified."""
    top_p: float | None = None
    """Decode using nucleus sampling: consider the smallest set of tokens whose
       probability sum is at least top_p. Must be in the closed interval [0.0, 1.0]."""
    top_k: int | None = None
    """Decode using top-k sampling: consider the set of top_k most probable tokens.
       Must be positive."""
    n: int | None = None
    """Number of chat completions to generate for each prompt. Note that the API may
       not return the full n completions if duplicates are generated. Streaming
       yields a single message, so it raises ``ValueError`` when ``n`` is above 1."""
    max_tokens: int | None = None
    """The maximum number of tokens to generate in the reply."""
    num_ctx: int | None = None
    """Context window size (e.g. for Ollama models)."""

    max_retries: int = 1

    def _thinking_refuses_forced_tools(self, overrides: Mapping[str, Any]) -> bool:
        """Answer whether the call carries manual thinking, which refuses a forced tool.

        Manual thinking in ``model_kwargs`` counts outright, which keeps models that
        refuse any forced tool working. Every other source counts as litellm sends it,
        and kwargs passed at invoke time are not known when binding.
        """
        configured = self.model_kwargs.get("thinking")
        if isinstance(configured, dict) and configured.get("type") == "enabled":
            return True
        return self._litellm_sends_manual_thinking(overrides)

    def _model_refuses_forced_tools(self, overrides: Mapping[str, Any]) -> bool:
        """Answer whether the model this call reaches refuses any forced tool."""
        model, provider = self._constructor_destination()
        return _refuses_forced_tools(
            overrides.get("model") or model or self.model,
            overrides.get("custom_llm_provider") or provider,
        )

    def _litellm_sends_manual_thinking(self, overrides: Mapping[str, Any]) -> bool:
        model, provider = self._constructor_destination()
        return _sends_manual_thinking(
            overrides.get("model") or model or self.model,
            overrides.get("custom_llm_provider") or provider,
            overrides.get("api_base") or self.api_base,
            {"max_tokens": self.max_tokens, **self.model_kwargs, **overrides},
        )

    def _is_claude_model(self) -> bool:
        model, _ = self._constructor_destination()
        return _is_claude(model)

    @property
    def _default_params(self) -> dict[str, Any]:
        """Get the default parameters for the LiteLLM completion call."""
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        params: dict[str, Any] = {
            "model": set_model_value,
            "timeout": self.request_timeout,
            "max_tokens": self.max_tokens,
            "stream": self.streaming,
            "n": self.n,
            "temperature": self.temperature,
            "custom_llm_provider": self.custom_llm_provider,
            "num_ctx": self.num_ctx,
            "base_model": self.base_model,
        }
        # litellm rejects these for watsonx on key presence, so an unset one has
        # to be absent rather than None.
        for name, value in (("top_p", self.top_p), ("top_k", self.top_k)):
            if value is not None:
                params[name] = value
        # Copy containers at every level: a caller mutating the returned params,
        # however deeply, must not reach back into this instance's model_kwargs.
        return {
            **params,
            **{
                key: _copy_containers(value) for key, value in self.model_kwargs.items()
            },
        }

    def _constructor_destination(self) -> tuple[str | None, str | None]:
        """The model and provider this instance sends to when a call overrides neither.

        ``model_kwargs`` is merged last into ``_default_params``, so an entry there
        for ``model`` or ``custom_llm_provider`` is what actually reaches litellm
        and must decide the credential too.
        """
        overrides = self.model_kwargs or {}
        model = overrides.get("model") or (
            self.model_name if self.model_name is not None else self.model
        )
        provider = overrides.get("custom_llm_provider") or self.custom_llm_provider
        return model, provider

    def _resolve_api_key(
        self,
        model: str | None = None,
        custom_llm_provider: str | None = None,
    ) -> str | None:
        """Resolve the key to send to litellm for this call.

        ``api_key`` wins when set. Otherwise fall back to the provider-specific
        field matching the provider, so a key supplied as, say,
        ``openai_api_key`` is actually used rather than silently ignored.

        ``model`` and ``custom_llm_provider`` are the EFFECTIVE values for this
        call, either of which a caller may override per call. Both decide where
        litellm sends the request, so both must decide which key travels with it.

        Returns ``None`` when the caller configured nothing, leaving every
        environment variable to litellm's own resolution.
        """
        if self.api_key:
            return self.api_key
        # A generic key supplied through model_kwargs is as provider-agnostic and as
        # explicit as the field, so it takes the same precedence rather than being
        # replaced by a provider-scoped resolution when a call redirects.
        explicit = (self.model_kwargs or {}).get("api_key")
        if explicit:
            return explicit

        # With no provider-scoped key set there is nothing to attribute, and asking
        # litellm to attribute a proxy deployment name costs a banner on stdout.
        fields = type(self).model_fields
        if not any(
            getattr(self, name, None) for name in fields if name.endswith("_api_key")
        ):
            return None

        default_model, default_provider = self._constructor_destination()
        provider = custom_llm_provider or default_provider
        if not provider:
            effective_model = model or default_model
            if not effective_model:
                return None
            try:
                _, provider, _, _ = litellm.get_llm_provider(model=effective_model)
            except litellm.BadRequestError:
                # The one expected failure: litellm cannot attribute this model, so
                # defer to its own credential resolution rather than guess.
                logger.debug(
                    "No provider attributed to %r; leaving api_key unset.",
                    effective_model,
                )
                return None

        field = _provider_api_key_field(type(self), provider)
        if field is None:
            return None
        return getattr(self, field, None) or None

    def _route_to_responses_api(self, params: Mapping[str, Any]) -> str:
        """The model to send so litellm's own bridge carries the call to a Responses
        API: the model ``params`` resolve to, named ``<provider>/responses/<model>``.

        ``params`` resolve as ``_resolve_deployment`` resolves them, since litellm
        settles the model and provider before it picks the route. litellm sends a
        fallback under its own name, so any fallback setting is refused.
        """
        previous_id = self.use_previous_response_id
        flag = "use_previous_response_id" if previous_id else "use_responses_api"
        fallback = next((key for key in _FALLBACK_SETTINGS if params.get(key)), None)
        if fallback is not None or litellm.model_fallbacks:
            fix = (
                "disable use_previous_response_id"
                if previous_id
                else "drop use_responses_api and name the model and each fallback "
                "'<provider>/responses/<model>'"
            )
            raise ValueError(
                f"{flag}=True, but {fallback or 'litellm.model_fallbacks'} is set, "
                "and only the called model is routed to the Responses API, so a "
                "fallback may reach Chat Completions. Remove that fallback setting, "
                f"or {fix}."
            )
        resolved, model, provider, _ = _resolve_deployment(params)
        if resolved.get("deployment_id") is not None:
            # litellm puts the deployment in place of the model after this rename.
            raise ValueError(
                f"{flag}=True, but litellm cannot send a call with deployment_id to "
                "a Responses API. Name the deployment in the model instead, as "
                "'azure/<deployment>'."
            )
        named, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=_sent_base(resolved)
        )
        routed = f"responses/{named.removeprefix('responses/')}"
        if not _sends_to_responses_api(routed, provider):
            fix = (
                "Chain an OpenAI or Azure Responses model, or drop "
                "use_previous_response_id to send the full history."
                if previous_id
                else "Use a model litellm sends to a Responses API, or disable "
                "use_responses_api."
            )
            raise ValueError(
                f"{flag}=True, but litellm cannot send {model!r} to a Responses API. "
                f"{fix}"
            )
        # litellm drops every "responses/" from a routed name. A name routed already
        # goes out as it would without the flag, so only the rename can change it.
        _, sent = litellm.main.responses_api_bridge_check(
            model=routed, custom_llm_provider=provider
        )
        if routed != named and sent != named:
            fix = (
                "Chain a model whose name has no 'responses/', or drop "
                "use_previous_response_id to send the full history."
                if previous_id
                else "Disable use_responses_api, or serve the model under a name "
                "without 'responses/'."
            )
            raise ValueError(
                f"{flag}=True, but litellm would send {model!r} to the Responses API "
                f"as {sent!r}, since it drops every 'responses/' from the name. {fix}"
            )
        return f"{provider}/{routed}"

    def _merge_call_params(
        self, params: dict[str, Any], kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge per-call kwargs over the client params, rescoping the destination.

        ``_client_params`` is built from constructor state, so every value in it
        that depends on WHERE the request goes — the credential, the endpoint, the
        organization, the provider-specific headers, the cost-tracking model — is
        resolved against the constructor's destination. A caller may redirect the
        request per call with ``model`` or ``custom_llm_provider``.

        Only the provider-scoped credential is INFERRED from that destination, so only
        it is re-resolved when the destination changes. ``api_base``, ``organization``
        and ``extra_headers`` exist because a caller set them, so they survive a
        redirect untouched, and a pinned ``api_base`` holds the credential with it:
        choosing an endpoint and a key together is choosing them for each other.

        A ``None`` override means "not supplied", matching how litellm reads params.

        ``use_responses_api`` is read from the call, ``model_kwargs`` or the field
        and routes the destination once it is settled. ``use_previous_response_id``
        is a model field, not a per-call LiteLLM parameter.
        """
        if "use_previous_response_id" in kwargs:
            raise ValueError(
                "Set use_previous_response_id on the ChatLiteLLM model, not in "
                "bind() or per-call arguments."
            )
        if "use_previous_response_id" in self.model_kwargs:
            raise ValueError(
                "Set use_previous_response_id on the ChatLiteLLM model, not in "
                "model_kwargs."
            )
        merged = {**params, **kwargs}

        # None means omitted: fall back rather than sending a null destination.
        for key in (*_DESTINATION_KEYS, "use_responses_api"):
            if key in kwargs and kwargs[key] is None:
                merged[key] = params.get(key)

        use_responses_api = merged.pop("use_responses_api", None)
        if use_responses_api is None:
            use_responses_api = self.use_responses_api
        if self.use_previous_response_id and _refuses_previous_response_id():
            raise ValueError(
                "use_previous_response_id=True, but this litellm refuses "
                "previous_response_id in completion calls, so no call can continue a "
                "stored reply. Remove use_previous_response_id and pass the full "
                "message history, or install litellm<1.112."
            )
        if use_responses_api or self.use_previous_response_id:
            merged["model"] = self._route_to_responses_api(merged)

        redirected = {
            key: kwargs[key] for key in _DESTINATION_KEYS if kwargs.get(key) is not None
        }
        if not redirected:
            return merged

        # A caller who pinned an endpoint and supplied a key chose them together, so
        # a redirect must not swap one of them for a provider-scoped key.
        if kwargs.get("api_key") is None and merged.get("api_base") is None:
            merged["api_key"] = self._resolve_api_key(
                model=redirected.get("model"),
                custom_llm_provider=redirected.get("custom_llm_provider"),
            )
        return merged

    def _thinking_endpoint(
        self, params: dict[str, Any], *, legacy: bool = False
    ) -> str | None:
        """The one endpoint this request reaches, when it checks replayed thinking.

        ``params`` must be the merged per-call params, since a call may redirect.
        """
        return _only_endpoint(
            params,
            _signing_endpoint(
                _aliased(params.get("model")),
                params.get("custom_llm_provider"),
                # litellm sends to base_url over api_base when a caller sets both.
                params.get("base_url") or params.get("api_base"),
                params.get("base_model"),
                legacy=legacy,
            ),
        )

    def _compacting_endpoint(self, params: dict[str, Any], signed: bool) -> str | None:
        """The one endpoint this request reaches, when it takes a compaction block."""
        if _drops_compaction(params) or not (signed or _asks_for_compaction(params)):
            return None
        return ChatLiteLLM._thinking_endpoint(self, params)

    def _reasoning_endpoint(self, params: dict[str, Any]) -> str | None:
        """The one endpoint and key this request reaches, when it replays reasoning
        items. ``params`` must be the merged per-call params."""
        return _only_endpoint(
            params,
            _issuing_endpoint(
                _aliased(params.get("model")),
                params.get("custom_llm_provider"),
                params.get("base_url") or params.get("api_base"),
                params.get("api_key"),
                params.get("organization"),
                params.get("extra_headers"),
            ),
        )

    def _replay_params(self, params: dict[str, Any]) -> Mapping[str, Any]:
        """The settings this request is sent with, where replay depends on them."""
        return params

    def _bind_reasoning(
        self,
        messages: Sequence[BaseMessage],
        message_dicts: list[dict[str, Any]],
        params: dict[str, Any],
        chained_response_id: str | None = None,
    ) -> str | None:
        """Replay what reasoning items this request may carry back; say who issues
        its reply's."""
        reasoning_params = params
        if (
            chained_response_id is not None
            and params.get("previous_response_id") == chained_response_id
        ):
            reasoning_params = {**params}
            reasoning_params.pop("previous_response_id", None)
        endpoint = self._reasoning_endpoint(reasoning_params)
        _attach_reasoning_items(messages, message_dicts, endpoint)
        return endpoint

    def _bind_thinking(
        self,
        messages: Sequence[BaseMessage],
        message_dicts: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> tuple[str, str] | None:
        """Replay what this request may carry back; say how to store its reply's.

        Then drop the fields that only LangChain reads: see _drop_langchain_fields.
        """
        endpoint = self._thinking_endpoint(params)
        _attach_compaction_blocks(
            messages,
            message_dicts,
            functools.partial(self._compacting_endpoint, params),
        )
        sent_with = params if endpoint is None else self._replay_params(params)
        legacy = (
            None if endpoint is None else self._thinking_endpoint(params, legacy=True)
        )
        binding = _attach_thinking_blocks(
            messages, message_dicts, endpoint, sent_with, legacy=legacy
        )
        # Last, since a stored digest covers the content that a checkpoint holds.
        for message_dict in message_dicts:
            _drop_langchain_fields(message_dict)
        return binding

    @property
    def _client_params(self) -> dict[str, Any]:
        """Get the per-call parameters passed to litellm.completion."""
        creds: dict[str, Any] = {
            "api_base": self.api_base,
            "api_key": self._resolve_api_key(),
            "organization": self.organization,
            "extra_headers": self.extra_headers,
        }
        # Only override a default that is actually configured. An unset credential
        # would otherwise clobber the same key supplied through model_kwargs, and
        # litellm treats a missing param and a None one identically anyway.
        return {
            **self._default_params,
            **{key: value for key, value in creds.items() if value is not None},
        }

    def completion_with_retry(
        self, run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any
    ) -> Any:
        """Use tenacity to retry the completion call."""
        retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        def _completion_with_retry(**kwargs: Any) -> Any:
            return self.client.completion(**kwargs)

        return _completion_with_retry(**kwargs)

    async def acompletion_with_retry(
        self, run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any
    ) -> Any:
        """Use tenacity to retry the async completion call."""
        retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        async def _completion_with_retry(**kwargs: Any) -> Any:
            return await self.client.acompletion(**kwargs)

        return await _completion_with_retry(**kwargs)

    @model_validator(mode="after")
    def _set_litellm_version(self) -> Self:
        """Set package version in metadata."""
        self._add_version("langchain-litellm", __version__)
        return self

    @model_validator(mode="before")
    @classmethod
    def validate_environment(cls, values: Any) -> Any:
        """Normalize the base_url alias, collect credentials, and check the ranges.

        A ``mode="before"`` validator sees only what the caller passed, so pydantic's
        own ``model_fields_set`` stays truthful and langchain-core can tell a chosen
        ``streaming=False`` from the default.
        """
        if not isinstance(values, dict):
            return values

        # A config built from JSON or os.getenv carries None for an unset value.
        # Dropping it leaves the default in place without marking the field set.
        for name in [key for key, value in values.items() if value is None]:
            field = cls.model_fields.get(name)
            if field is None or field.is_required():
                continue
            if type(None) not in get_args(field.annotation):
                del values[name]

        # model_name wins on every call, so it names the model when given alone. A
        # subclass that declares a default model keeps it.
        if not values.get("model"):
            if values.get("model_name"):
                values["model"] = values["model_name"]
            elif cls.model_fields["model"].is_required():
                raise ValueError(
                    f'{cls.__name__} needs a model: pass model="<provider>/<model>", '
                    "the name litellm routes by."
                )

        # extra="ignore" would drop these without a word, so say where the endpoint goes.
        for name in _IGNORED_ENDPOINT_NAMES:
            if values.get(name) is not None:
                warnings.warn(
                    f"{cls.__name__} ignores {name!r}; pass the endpoint as 'api_base'.",
                    stacklevel=2,
                )

        # Accept `base_url` as an alias for `api_base` for cross-provider
        # consistency (e.g. `init_chat_model(..., base_url=...)`). Without this,
        # `base_url` is silently dropped by Pydantic's `extra="ignore"`. The
        # explicit `api_base` takes precedence when both are provided.
        base_url = values.pop("base_url", None)
        if base_url is not None and values.get("api_base") is None:
            values["api_base"] = base_url

        values["client"] = litellm

        if (
            values.get("temperature") is not None
            and not 0 <= values["temperature"] <= 2
        ):
            raise ValueError("temperature must be in the range [0.0, 2.0]")

        if values.get("top_p") is not None and not 0 <= values["top_p"] <= 1:
            raise ValueError("top_p must be in the range [0.0, 1.0]")

        if values.get("top_k") is not None and values["top_k"] <= 0:
            raise ValueError("top_k must be positive")

        return values

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        stream: bool | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._stream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return generate_from_stream(stream_iter)

        messages, chained_response_id = self._messages_for_request(messages, kwargs)
        message_dicts, params = self._create_message_dicts(messages, stop)
        if chained_response_id is not None:
            params["previous_response_id"] = chained_response_id
        params = self._merge_call_params(params, kwargs)
        self._validate_chained_request(params)
        # This branch parses a mapping, so it must not inherit stream=True from a
        # streaming=True instance that the caller overrode with stream=False.
        params["stream"] = False
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        response = self.completion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        )
        return _keep_reasoning_items(
            _keep_thinking_blocks(
                self._create_chat_result(response, **params), response, binding
            ),
            reasoning,
        )

    def _create_chat_result(
        self, response: Mapping[str, Any], **params: Any
    ) -> ChatResult:
        generations = []
        token_usage = response.get("usage", {})
        usage_metadata = _create_usage_metadata(token_usage)
        for res in _rejoin_split_reply(response["choices"], params.get("n")):
            message = _convert_dict_to_message(res["message"])
            if isinstance(message, AIMessage):
                message.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                    **_response_id_metadata(response),
                    **_cost_metadata(response),
                }
                message.usage_metadata = usage_metadata
            gen = ChatGeneration(
                message=message,
                generation_info={
                    "finish_reason": res.get("finish_reason"),
                    "logprobs": _plain_data(res.get("logprobs")),
                },
            )
            generations.append(gen)
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        llm_output = {
            "token_usage": _plain_data(token_usage),
            "model": set_model_value,
        }
        # Check standard field first, then fallback to Vertex specific field
        provider_specific_fields = response.get("provider_specific_fields")
        if not provider_specific_fields:
            provider_specific_fields = response.get("vertex_ai_grounding_metadata")

        # Add provider_specific_fields if present at response level
        if provider_specific_fields:
            llm_output["provider_specific_fields"] = provider_specific_fields
        return ChatResult(generations=generations, llm_output=llm_output)

    def _create_message_dicts(
        self, messages: list[BaseMessage], stop: list[str] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        params = self._client_params
        if stop is not None:
            if "stop" in params:
                raise ValueError("`stop` found in both the input and default params.")
            params["stop"] = stop
        answered_tool_call_ids: dict[int, set[str]] = {}
        current_tool_call_ids: set[str] = set()
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, ToolMessage):
                current_tool_call_ids.add(message.tool_call_id)
            elif isinstance(message, AIMessage):
                answered_tool_call_ids[index] = current_tool_call_ids
                current_tool_call_ids = set()

        message_dicts = [
            _convert_message_to_dict(
                message,
                answered_tool_call_ids=answered_tool_call_ids.get(index),
            )
            for index, message in enumerate(messages)
        ]
        return message_dicts, params

    def _messages_for_request(
        self, messages: list[BaseMessage], kwargs: Mapping[str, Any]
    ) -> tuple[list[BaseMessage], str | None]:
        """Trim history unless the caller supplied an explicit response id."""
        explicit_id = kwargs.get("previous_response_id") or self.model_kwargs.get(
            "previous_response_id"
        )
        if self.use_previous_response_id and not explicit_id:
            return _last_messages_with_response_id(messages)
        return messages, None

    def _validate_chained_request(self, params: Mapping[str, Any]) -> None:
        """Refuse chaining when replies are not stored.

        ``_route_to_responses_api`` has already refused any fallback.
        """
        if not self.use_previous_response_id:
            return
        extra_body = params.get("extra_body")
        if params.get("store") is False or (
            isinstance(extra_body, Mapping) and extra_body.get("store") is False
        ):
            raise ValueError(
                "use_previous_response_id=True requires stored Responses API "
                "replies, but store=False was configured in store or extra_body. "
                "Remove store=False or disable use_previous_response_id."
            )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        messages, chained_response_id = self._messages_for_request(messages, kwargs)
        message_dicts, params = self._create_message_dicts(messages, stop)
        if chained_response_id is not None:
            params["previous_response_id"] = chained_response_id
        params = {**self._merge_call_params(params, kwargs), "stream": True}
        if params.get("n") is not None and params["n"] > 1:
            raise ValueError("n must be 1 when streaming.")
        self._validate_chained_request(params)
        # `params` already holds the call kwargs and `model_kwargs`; either one wins.
        if "stream_options" not in params:
            params["stream_options"] = (
                self.stream_options
                if self.stream_options is not None
                else {"include_usage": True}
            )
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        thinking = _ThinkingBlockAssembler(*binding) if binding else None
        seen_entries: dict[tuple[str, Any], Any] = {}
        default_chunk_class = AIMessageChunk
        first_chunk_yielded = False
        cost_named = False
        reply_id = None

        for chunk in self.completion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            # Ensure chunk is a dict
            if not isinstance(chunk, dict):
                chunk = chunk.model_dump()
            if chunk.get("id"):
                reply_id = chunk["id"]

            # Extract usage metadata first
            usage_metadata = None
            if chunk.get("usage"):
                usage_metadata = _create_usage_metadata(chunk["usage"])

            # Read while `chunk` is still the raw response: both the usage-only
            # branch below and the content path need it. A cost named on two
            # chunks cannot be merged, since langchain raises on two floats.
            cost_metadata = {} if cost_named else _stream_cost_metadata(chunk)

            # Handle empty choices (usage-only chunks)
            if len(chunk["choices"]) == 0:
                if usage_metadata:
                    # Create an empty chunk just to carry the metadata
                    chunk_obj = default_chunk_class(
                        content="", usage_metadata=usage_metadata
                    )
                    # A stream reports its cost here, on a chunk with no content.
                    if cost_metadata:
                        chunk_obj.response_metadata.update(cost_metadata)
                        cost_named = True
                    cg_chunk = ChatGenerationChunk(message=chunk_obj)
                    if run_manager:
                        run_manager.on_llm_new_token("", chunk=cg_chunk)
                    yield cg_chunk
                continue

            delta = chunk["choices"][0]["delta"]
            finish_reason = chunk["choices"][0].get("finish_reason")
            logprobs = _stream_logprobs(chunk["choices"][0])
            root_metadata = _extract_root_provider_specific_fields(chunk)

            chunk = _convert_delta_to_message_chunk(
                delta,
                default_chunk_class,
                thinking,
                reasoning,
                seen_entries,
                last=finish_reason is not None,
            )

            if usage_metadata and isinstance(chunk, AIMessageChunk):
                chunk.usage_metadata = usage_metadata

            # Set response_metadata on the first chunk only
            if not first_chunk_yielded and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                }
                first_chunk_yielded = True

            if finish_reason is not None and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["finish_reason"] = finish_reason
                if reply_id:
                    chunk.response_metadata["id"] = reply_id

            if logprobs and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata.update(logprobs)

            # Response-level, so here as on invoke, where llm_output lands them.
            if root_metadata and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["provider_specific_fields"] = root_metadata

            # Some providers attach the usage, and so the cost, to a content chunk.
            if cost_metadata and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata.update(cost_metadata)
                cost_named = True

            default_chunk_class = chunk.__class__
            cg_chunk = ChatGenerationChunk(message=chunk)
            if run_manager:
                run_manager.on_llm_new_token(chunk.content, chunk=cg_chunk)
            yield cg_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        messages, chained_response_id = self._messages_for_request(messages, kwargs)
        message_dicts, params = self._create_message_dicts(messages, stop)
        if chained_response_id is not None:
            params["previous_response_id"] = chained_response_id
        params = {**self._merge_call_params(params, kwargs), "stream": True}
        if params.get("n") is not None and params["n"] > 1:
            raise ValueError("n must be 1 when streaming.")
        self._validate_chained_request(params)
        # `params` already holds the call kwargs and `model_kwargs`; either one wins.
        if "stream_options" not in params:
            params["stream_options"] = (
                self.stream_options
                if self.stream_options is not None
                else {"include_usage": True}
            )
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        thinking = _ThinkingBlockAssembler(*binding) if binding else None
        seen_entries: dict[tuple[str, Any], Any] = {}
        default_chunk_class = AIMessageChunk
        first_chunk_yielded = False
        cost_named = False
        reply_id = None

        async for chunk in await self.acompletion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            # Ensure chunk is a dict
            if not isinstance(chunk, dict):
                chunk = chunk.model_dump()
            if chunk.get("id"):
                reply_id = chunk["id"]

            # Extract usage metadata first
            usage_metadata = None
            if chunk.get("usage"):
                usage_metadata = _create_usage_metadata(chunk["usage"])

            # Read while `chunk` is still the raw response: both the usage-only
            # branch below and the content path need it. A cost named on two
            # chunks cannot be merged, since langchain raises on two floats.
            cost_metadata = {} if cost_named else _stream_cost_metadata(chunk)

            # Handle empty choices (usage-only chunks)
            if len(chunk["choices"]) == 0:
                if usage_metadata:
                    chunk_obj = default_chunk_class(
                        content="", usage_metadata=usage_metadata
                    )
                    # A stream reports its cost here, on a chunk with no content.
                    if cost_metadata:
                        chunk_obj.response_metadata.update(cost_metadata)
                        cost_named = True
                    cg_chunk = ChatGenerationChunk(message=chunk_obj)
                    if run_manager:
                        await run_manager.on_llm_new_token("", chunk=cg_chunk)
                    yield cg_chunk
                continue

            delta = chunk["choices"][0]["delta"]
            finish_reason = chunk["choices"][0].get("finish_reason")
            logprobs = _stream_logprobs(chunk["choices"][0])
            root_metadata = _extract_root_provider_specific_fields(chunk)

            chunk = _convert_delta_to_message_chunk(
                delta,
                default_chunk_class,
                thinking,
                reasoning,
                seen_entries,
                last=finish_reason is not None,
            )

            if usage_metadata and isinstance(chunk, AIMessageChunk):
                chunk.usage_metadata = usage_metadata

            # Set response_metadata on the first chunk only
            if not first_chunk_yielded and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                }
                first_chunk_yielded = True

            if finish_reason is not None and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["finish_reason"] = finish_reason
                if reply_id:
                    chunk.response_metadata["id"] = reply_id

            if logprobs and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata.update(logprobs)

            # Response-level, so here as on invoke, where llm_output lands them.
            if root_metadata and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["provider_specific_fields"] = root_metadata

            # Some providers attach the usage, and so the cost, to a content chunk.
            if cost_metadata and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata.update(cost_metadata)
                cost_named = True

            default_chunk_class = chunk.__class__
            cg_chunk = ChatGenerationChunk(message=chunk)
            if run_manager:
                await run_manager.on_llm_new_token(chunk.content, chunk=cg_chunk)
            yield cg_chunk

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        stream: bool | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._astream(
                messages=messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return await agenerate_from_stream(stream_iter)

        messages, chained_response_id = self._messages_for_request(messages, kwargs)
        message_dicts, params = self._create_message_dicts(messages, stop)
        if chained_response_id is not None:
            params["previous_response_id"] = chained_response_id
        params = self._merge_call_params(params, kwargs)
        self._validate_chained_request(params)
        # This branch parses a mapping, so it must not inherit stream=True from a
        # streaming=True instance that the caller overrode with stream=False.
        params["stream"] = False
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        response = await self.acompletion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        )
        return _keep_reasoning_items(
            _keep_thinking_blocks(
                self._create_chat_result(response, **params), response, binding
            ),
            reasoning,
        )

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable | BaseTool],
        tool_choice: dict
        | str
        | Literal["auto", "none", "required", "any"]
        | bool
        | None = None,
        *,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tool-like objects to this chat model.

        LiteLLM expects tools argument in OpenAI format.

        Args:
            tools: A list of tool definitions to bind to this chat model.
                Can be a dictionary, pydantic model, callable, or BaseTool. Pydantic
                models, callables, and BaseTools will be automatically converted to
                their schema dictionary representation.
            tool_choice: Controls tool-calling behavior. Options are:
                - str of the form ``"<<tool_name>>"``: calls <<tool_name>>, a bound
                function tool or, failing that, a bound built-in tool by its type,
                such as ``"web_search"``. The keywords below win over a tool of the
                same name.
                - ``"auto"``:
                    automatically selects a tool (including no tool).
                - ``"none"``:
                    does not call a tool.
                - ``"any"`` or ``"required"`` or ``True``:
                    forces at least one tool to be called.
                - dict of the form:
                ``{"type": "function", "function": {"name": <<tool_name>>}}``,
                which must name a bound function tool. A dict matching a bound
                built-in tool, such as ``{"type": "web_search"}`` or
                ``{"type": "mcp", "server_label": <<label>>}``, calls it. Any other
                dict goes to litellm as is.
                - ``False`` or ``None``: no effect

                litellm refuses a choice naming a built-in tool, so naming one sends
                only the tools it names, with ``"required"``: the other bound tools sit
                out that call.

                A forced choice becomes ``"auto"``, with a warning, where it would be
                refused: on a model litellm marks as refusing any forced tool, and on
                Claude beside manual thinking set before binding, not at invoke time.
                ``ChatLiteLLMRouter`` also checks the deployments a call reaches
                through ``model_group_alias``, a wildcard or the Router's own
                fallbacks, so one refusing fallback makes every call ``"auto"``,
                including the calls its own group serves. The client cannot see a
                LiteLLM proxy's deployments, so pass ``"auto"`` to a proxied Claude
                model with manual thinking.
            strict: Whether the provider must make tool calls match each tool's
                schema. Sent as ``strict`` on every tool this method converts, and
                left out when ``None``. A tool already in OpenAI format is sent as is,
                so set ``strict`` in its own dictionary. Whether the schema is enforced
                depends on the provider and on litellm passing ``strict`` to it.
            **kwargs: Any additional parameters to pass to the
                :class:`~langchain_core.runnables.Runnable` constructor.
        """

        formatted_tools = [
            convert_to_openai_tool(tool, strict=strict) for tool in tools
        ]
        formatted_tools, tool_choice = _force_named_built_in_tools(
            tool_choice, formatted_tools
        )

        # Robustly handle tool_choice='any' or True for ALL providers.
        # Many providers (Gemini, Vertex, etc.) via LiteLLM reject "any" but accept "required".
        # We map "any" (or True) to "required" globally to prevent crashes.
        # A False tool_choice is left alone; it behaves like None or auto per provider.
        if tool_choice is True or tool_choice == "any":
            tool_choice = "required"
        elif isinstance(tool_choice, str) and tool_choice not in _TOOL_CHOICE_KEYWORDS:
            # A tool name, sent in the form litellm translates per provider and
            # checked below like any function choice.
            tool_choice = {"type": "function", "function": {"name": tool_choice}}

        # Only a function choice names a tool to check, and before any downgrade so a
        # typo always raises; litellm accepts or refuses every other dict itself.
        function_choice = (
            tool_choice
            if isinstance(tool_choice, dict) and "function" in tool_choice
            else None
        )
        if function_choice is not None:
            # Only a function tool can be named, nested or in the flat Responses shape.
            tool_names = [
                tool["function"]["name"] if "function" in tool else tool["name"]
                for tool in formatted_tools
                if "function" in tool
                or (tool.get("type") == "function" and "name" in tool)
            ]
            if not any(
                tool_name == function_choice["function"]["name"]
                for tool_name in tool_names
            ):
                raise ValueError(
                    f"tool_choice names {function_choice['function']['name']!r}, "
                    f"but the bound function tools are {tool_names}."
                )

        # Downgrade a forced choice to "auto" where it is refused: on a model litellm
        # marks as refusing any forced tool, and on Claude beside manual thinking.
        # Prior art: langchain-ai/langchain#35544, langchain-ai/langchain-aws#927.
        # "any" is already mapped to "required" above, and litellm reads
        # {"type": "required"} as that same string.
        tool_choice_is_forced = (
            tool_choice == "required"
            or function_choice is not None
            or (isinstance(tool_choice, dict) and tool_choice.get("type") == "required")
        )
        if tool_choice_is_forced:
            if self._model_refuses_forced_tools(kwargs):
                logger.warning(
                    "tool_choice=%r is unsupported by this model. "
                    "Downgrading tool_choice to 'auto'; tool calls may be omitted.",
                    tool_choice,
                )
                tool_choice = "auto"
            elif self._is_claude_model() and self._thinking_refuses_forced_tools(
                kwargs
            ):
                logger.warning(
                    "tool_choice=%r is incompatible with thinking/extended "
                    "thinking on Claude models. Downgrading tool_choice to 'auto' "
                    "so the model can produce chain-of-thought reasoning before "
                    "calling tools.",
                    tool_choice,
                )
                tool_choice = "auto"

        return super().bind(tools=formatted_tools, tool_choice=tool_choice, **kwargs)

    def with_structured_output(
        self,
        schema: dict[str, Any] | type | BaseModel,
        *,
        method: Literal["json_schema", "function_calling", "json_mode"]
        | None = "json_schema",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict | BaseModel]:
        # Remove unsupported parameters
        _ = kwargs.pop("tools", None)
        if kwargs:
            msg = f"Received unsupported arguments {kwargs}"
            raise ValueError(msg)

        parser: Runnable[Any, Any]
        pre_parser: Callable[[AIMessage], AIMessage] | None = None
        if method == "function_calling":
            # Determine appropriate tool_choice based on model
            # Use "required" for most models, which is more widely supported than "any"
            tool_choice_value = "required"
            bind_kwargs: dict[str, Any] = {"tool_choice": tool_choice_value}

            warning_message: str | None = None
            if self._model_refuses_forced_tools({}):
                warning_message = (
                    "Structured output via function calling is not guaranteed "
                    "because this model does not support forced tool use. "
                    "Tool calls may be omitted; this runnable will raise "
                    "OutputParserException when no tool call is returned. "
                    'Consider using `method="json_schema"` where supported.'
                )
            elif self._is_claude_model() and self._thinking_refuses_forced_tools({}):
                warning_message = (
                    "Structured output via function calling is not guaranteed on "
                    "Claude models when `thinking` is enabled. Tool calls may be "
                    "omitted; this runnable will raise OutputParserException when "
                    "no tool call is returned. Consider disabling `thinking` or "
                    'using `method="json_schema"`.'
                )

            if warning_message is not None:
                warnings.warn(warning_message, stacklevel=2)
                bind_kwargs = {}

                def _raise_if_no_tool_calls(message: AIMessage) -> AIMessage:
                    if not message.tool_calls:
                        raise OutputParserException(warning_message)
                    return message

                pre_parser = _raise_if_no_tool_calls

            if strict is not None:
                bind_kwargs["strict"] = strict

            # pydantic
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                parser = PydanticToolsParser(
                    tools=[cast(TypeBaseModel, schema)], first_tool_only=True
                )
                llm = self.bind_tools([schema], **bind_kwargs)
            # dict or typeddict
            elif is_typeddict(schema) or isinstance(schema, dict):
                tool_def = convert_to_openai_tool(schema, strict=strict)  # type: ignore[arg-type]
                function_name = tool_def["function"]["name"]
                parser = JsonOutputKeyToolsParser(
                    key_name=function_name, first_tool_only=True
                )
                llm = self.bind_tools([tool_def], **bind_kwargs)
            else:
                msg = f"Unsupported schema type {type(schema)}"
                raise ValueError(msg)

        elif method == "json_schema":
            if strict is None:
                strict_flag = True
            else:
                strict_flag = strict

            # Setup parser for JSON text
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                parser = PydanticOutputParser(pydantic_object=schema)
            else:
                parser = JsonOutputParser()

            # Setup LLM with json_schema
            tool_def = convert_to_openai_tool(schema)  # type: ignore[arg-type]
            raw_schema = tool_def["function"]["parameters"]
            json_schema = _ensure_additional_properties_false(raw_schema)

            # Safe schema name extraction
            schema_name = getattr(schema, "__name__", tool_def["function"]["name"])

            llm = self.bind(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": json_schema,
                        "strict": strict_flag,
                    },
                }
            )

        elif method == "json_mode":
            # Setup parser for JSON text
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                parser = PydanticOutputParser(pydantic_object=schema)
            else:
                parser = JsonOutputParser()

            # Setup LLM with json_mode (simpler than json_schema)
            llm = self.bind(response_format={"type": "json_object"})

        else:
            msg = f"Unsupported method '{method}'. Must be 'json_schema', 'function_calling', or 'json_mode'"
            raise ValueError(msg)

        parse_chain: Runnable[Any, Any] = parser
        if pre_parser is not None:
            parse_chain = pre_parser | parser

        if include_raw:
            parser_with_fallback = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | parse_chain,
                parsing_error=lambda _: None,
            ).with_fallbacks(
                [RunnablePassthrough.assign(parsed=lambda _: None)],
                exception_key="parsing_error",
            )
            return {"raw": llm} | parser_with_fallback

        return llm | parse_chain

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """Get the identifying parameters."""
        set_model_value = self.model
        if self.model_name is not None:
            set_model_value = self.model_name
        return {
            "model": set_model_value,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "n": self.n,
            "num_ctx": self.num_ctx,
            "use_responses_api": self.use_responses_api,
            "use_previous_response_id": self.use_previous_response_id,
            "max_tokens": self.model_kwargs.get("max_tokens", self.max_tokens),
        }

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Return LangSmith tracing parameters for this model.

        Overrides the base implementation to set ``ls_provider`` to ``"litellm"``
        and ``ls_model_name`` to the resolved model string. These values are used
        by LangSmith for run tagging and by LangChain middleware such as
        ``SummarizationMiddleware``, which compares ``response_metadata["model_provider"]``
        against ``ls_provider`` to decide whether reported token counts should be
        trusted. Without this override, ``ls_provider`` would be absent and that
        middleware check would always short-circuit.

        ``ls_model_name`` resolves ``kwargs["model"]`` first because ``_generate``
        merges per-call kwargs over the default params, so a ``model`` passed to
        ``bind`` or ``invoke`` is the model actually requested.
        """
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "litellm"
        params["ls_model_name"] = kwargs.get("model") or self.model_name or self.model
        return params

    @property
    def _llm_type(self) -> str:
        return "litellm-chat"


def _extract_root_provider_specific_fields(response: Any) -> Any:
    """The response's own provider_specific_fields, else Vertex's grounding metadata."""
    return _get_field(response, "provider_specific_fields") or _get_field(
        response, "vertex_ai_grounding_metadata"
    )


def _create_usage_metadata(token_usage: Any) -> UsageMetadata:
    """Create `UsageMetadata` from a LiteLLM usage object.

    `token_usage` may be a plain dict (streaming path, after `model_dump()`) or
    a Pydantic `Usage` model (non-streaming path, where
    `ModelResponse.get("usage")` returns the raw model).

    Both are handled uniformly via `_get_field`.
    """
    input_tokens = int(_get_field(token_usage, "prompt_tokens") or 0)
    output_tokens = int(_get_field(token_usage, "completion_tokens") or 0)
    _raw_total = _get_field(token_usage, "total_tokens")
    total_tokens = (
        int(_raw_total) if _raw_total is not None else (input_tokens + output_tokens)
    )

    # ── input token details (cache) ───────────────────────────────────────
    cache_read = _get_field(token_usage, "cache_read_input_tokens")
    cache_creation = _get_field(token_usage, "cache_creation_input_tokens")
    prompt_details = _get_field(token_usage, "prompt_tokens_details")

    # Fallback: some providers nest cache info inside prompt_tokens_details
    # instead of top-level keys.
    if (cache_read is None or cache_creation is None) and prompt_details is not None:
        if cache_read is None:
            cache_read = _get_field(prompt_details, "cached_tokens")
        if cache_creation is None:
            cache_creation = _get_field(prompt_details, "cache_creation_tokens")

    input_audio = (
        _get_field(prompt_details, "audio_tokens")
        if prompt_details is not None
        else None
    )

    input_token_details: dict = {
        "audio": int(input_audio) if input_audio is not None else None,
        "cache_read": int(cache_read) if cache_read is not None else None,
        "cache_creation": int(cache_creation) if cache_creation is not None else None,
    }

    creation_details = _get_field(prompt_details, "cache_creation_token_details")
    cache_lifetimes = {
        key: count
        for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
        if (count := _get_field(creation_details, key)) is not None
    }
    if (
        cache_lifetimes
        and all(type(count) is int and count >= 0 for count in cache_lifetimes.values())
        and input_token_details["cache_creation"]
        in (None, sum(cache_lifetimes.values()))
    ):
        input_token_details.update(cache_lifetimes)
        # Token-detail categories are additive; the split replaces the aggregate.
        input_token_details["cache_creation"] = 0

    # ── output token details (reasoning) ──────────────────────────────────
    completion_details = _get_field(token_usage, "completion_tokens_details")
    reasoning = (
        _get_field(completion_details, "reasoning_tokens")
        if completion_details is not None
        else None
    )
    output_audio = (
        _get_field(completion_details, "audio_tokens")
        if completion_details is not None
        else None
    )
    output_token_details: dict = {
        "audio": int(output_audio) if output_audio is not None else None,
        "reasoning": int(reasoning) if reasoning is not None else None,
    }

    # ── assemble ──────────────────────────────────────────────────────────
    usage_metadata = UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )

    filtered_input = {k: v for k, v in input_token_details.items() if v is not None}
    if filtered_input:
        usage_metadata["input_token_details"] = InputTokenDetails(**filtered_input)

    filtered_output = {k: v for k, v in output_token_details.items() if v is not None}
    if filtered_output:
        usage_metadata["output_token_details"] = OutputTokenDetails(**filtered_output)

    return usage_metadata


def _ensure_additional_properties_false(schema_dict: dict[str, Any]) -> dict[str, Any]:
    """Recursively ensure additionalProperties is set to false for all objects."""
    if isinstance(schema_dict, dict):
        result = schema_dict.copy()

        if result.get("type") == "object":
            result["additionalProperties"] = False

        for key, value in result.items():
            if isinstance(value, dict):
                result[key] = _ensure_additional_properties_false(value)
            elif isinstance(value, list):
                result[key] = [
                    _ensure_additional_properties_false(item)
                    if isinstance(item, dict)
                    else item
                    for item in value
                ]

        return result

    return schema_dict
