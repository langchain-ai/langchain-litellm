"""LiteLLM Router chat model integration for LangChain."""

import importlib
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from functools import partial
from typing import Any

import litellm
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import (
    agenerate_from_stream,
    generate_from_stream,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from litellm.router_utils.fallback_event_handlers import get_fallback_model_group

from langchain_litellm.chat_models.litellm import (
    _FALLBACK_SETTINGS,
    _REPLAY_SETTINGS,
    ChatLiteLLM,
    _convert_delta_to_message_chunk,
    _convert_dict_to_message,
    _cost_metadata,
    _create_retry_decorator,
    _create_usage_metadata,
    _extract_root_provider_specific_fields,
    _get_field,
    _is_claude,
    _keep_reasoning_items,
    _keep_thinking_blocks,
    _public_cache_settings,
    _public_request_params,
    _refuses_forced_tools,
    _rejoin_split_reply,
    _resolve_deployment,
    _response_id_metadata,
    _response_store_key,
    _responses_api_gap,
    _sends_manual_thinking,
    _sends_to_responses_api,
    _sent_base,
    _stream_cost_metadata,
    _ThinkingBlockAssembler,
)


def _without_none(params: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if value is not None}


def _litellm_effort_rule() -> (
    Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]] | None
):
    """litellm's rule for what a call's ``reasoning_effort`` drops from a deployment,
    on ``litellm.Router`` or in the shaping module of its Rust core, or None."""
    rule = getattr(
        litellm.Router, "_deployment_params_with_request_reasoning_override", None
    )
    if rule is not None:
        return rule
    try:
        shaping = importlib.import_module("litellm.router_rust.invoke.shaping")
    except ImportError:
        return None
    return getattr(shaping, "deployment_params_with_request_reasoning_override", None)


def _deployment_as_sent(
    own: Mapping[str, Any], defaults: Mapping[str, Any], call: Mapping[str, Any]
) -> dict[str, Any]:
    """A deployment's params as the Router sends them for a call.

    litellm first drops from the deployment what the call's ``reasoning_effort``
    replaces. Each Router default that is not None then goes over the deployment's
    own, and the call's params over both, except the call's model, which names the
    group. Tools add up, the deployment's own first. A Router default list counts
    after them, as saved histories' digests do, though litellm sends only the
    deployment's.
    """
    rule = _litellm_effort_rule()
    if rule is None and call.get("reasoning_effort") is not None:
        warnings.warn(
            "ChatLiteLLMRouter cannot find litellm's rule for what a call's "
            "reasoning_effort drops from a Router deployment, on litellm.Router or in "
            "litellm.router_rust.invoke.shaping. It counts the deployment's own "
            "thinking beside the call's effort instead, which can keep replay off and "
            "make a forced tool_choice 'auto'. Upgrade langchain-litellm, or install "
            "an earlier litellm.",
            stacklevel=1,
        )
    layered = {
        **_without_none(defaults),
        **{key: value for key, value in call.items() if key != "model"},
    }
    sent = {**(own if rule is None else rule(own, call)), **layered}
    tools = [*(own.get("tools") or []), *(layered.get("tools") or [])]
    if tools:
        sent["tools"] = tools
    return sent


def _deployment_gap(
    deployment: Mapping[str, Any], model_info: Mapping[str, Any] | None = None
) -> str | None:
    """Why litellm does not send a deployment to a Responses API, or None when it
    does, with the name that fixes it where renaming can.

    The deployment is resolved as ``_resolve_deployment`` resolves it, and
    ``model_info`` is its own, whose ``mode`` can pin the API its calls go to.
    """
    resolved, model, provider, replaced = _resolve_deployment(deployment)
    try:
        named, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=_sent_base(resolved)
        )
    except litellm.BadRequestError:
        # A prompt-management deployment names its model only once the prompt loads.
        return "litellm cannot tell which provider serves it"
    gap = _responses_api_gap(named, provider, model_info)
    if gap is None:
        return None
    # Where litellm replaces the model, renaming the deployment cannot help.
    if replaced:
        return f"{gap}, since {' and '.join(replaced)}"
    bare = named.removeprefix("chat_completions/").removeprefix("responses/")
    # A rename must keep the model the provider reads: litellm drops every
    # 'responses/' in it, and a proxy reads a 'chat_completions/' prefix too.
    if "responses/" in bare or (provider == "litellm_proxy" and bare != named):
        return gap
    if _sends_to_responses_api(f"responses/{bare}", provider):
        return f"{gap}; name it '{provider}/responses/{bare}'"
    return gap


def _deployment_store_key(
    deployment: Mapping[str, Any],
) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    """The provider, servers and credentials that pick a deployment's response store,
    resolved as ``_deployment_gap`` resolves it, or None when litellm cannot tell."""
    resolved, model, provider, _ = _resolve_deployment(deployment)
    try:
        _, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=_sent_base(resolved)
        )
    except litellm.BadRequestError:
        return None
    return _response_store_key(
        provider,
        _sent_base(resolved),
        resolved.get("api_key"),
        resolved.get("organization"),
        resolved.get("extra_headers"),
    )


token_usage_key_name = "token_usage"  # nosec # incorrectly flagged as password
model_extra_key_name = "model_extra"  # nosec # incorrectly flagged as password


def _deployment_metadata(response: Any, router: Any) -> dict[str, Any]:
    """Name which deployment the router picked and its model, never the rest of
    `_hidden_params`. A fallback answers from another group than the one called.

    `_hidden_params` also carries `api_base` and the resolved request params, and
    this metadata reaches every trace and log. Only the router routes, and only its
    loops still hold the response model: the base class dumps each chunk to a dict,
    which drops the private attribute this reads.
    """
    model_id = _get_field(_get_field(response, "_hidden_params"), "model_id")
    if model_id is None:
        return {}
    metadata = {"model_id": model_id}
    for deployment in getattr(router, "model_list", None) or []:
        if (deployment.get("model_info") or {}).get("id") == model_id:
            model_name = (deployment.get("litellm_params") or {}).get("model")
            # A wildcard deployment names a pattern, which litellm fills in per call.
            if model_name and "*" not in model_name:
                metadata["model_name"] = model_name
            break
    return metadata


def _merge_token_usage(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    """Sum `source` into `target`, one level at a time.

    LiteLLM's `Usage` carries nested detail objects (`prompt_tokens_details`,
    `completion_tokens_details`), so a plain `+=` over the top-level keys adds a dict to a
    dict on the second response. Numeric leaves are summed and nested objects are merged
    the same way; a `None` leaf never erases a total another response supplied.
    """
    for key, value in source.items():
        if isinstance(value, Mapping):
            nested = target.get(key)
            if not isinstance(nested, dict):
                nested = {}
                target[key] = nested
            _merge_token_usage(nested, value)
        elif value is None:
            target.setdefault(key, None)
        elif isinstance(value, int | float) and isinstance(
            target.get(key), int | float
        ):
            target[key] += value
        else:
            # The shapes disagree (a detail object on one response, a number or nothing on
            # another), so the most recent value wins rather than raising.
            target[key] = value


class ChatLiteLLMRouter(ChatLiteLLM):
    """LiteLLM Router-backed chat model.

    The deployment the Router picks decides which API a call reaches. OpenAI's
    built-in tools, such as ``{"type": "web_search"}``, need its Responses API, so
    name the deployment's model ``<provider>/responses/<model>``. A reply's
    reasoning item goes back on later turns only when the group's deployments, and
    those of every group the Router's own fallbacks name, share one model, endpoint
    and set of credentials, since an item decrypts only where it was issued.

    ``use_responses_api=True`` renames nothing here, since the Router picks the
    deployment on each call. It checks instead: the call goes out unchanged when
    litellm sends every deployment of the called group to a Responses API, and
    raises ``ValueError`` before any request otherwise, naming each deployment that
    is not. It also raises when the call may reach deployments outside the group,
    through a fallback, a ``model_group_alias``, a deployment id or a specific
    deployment of the group's name, a team's own deployments or a deployment's
    ``silent_model``, and when no ``model_list`` entry is named after the group, as
    for one only a wildcard deployment serves. A deployment litellm sends there on
    its own, such as
    ``openai/gpt-5-pro``, passes, but its reasoning items do not go back; name it
    ``openai/responses/gpt-5-pro`` for that. A deployment whose ``model_info`` sets
    ``mode`` is checked by where litellm then sends it.

    ``use_previous_response_id=True`` checks the same way, then also raises unless
    every deployment of the group keeps its replies in one response store: the same
    provider, base and credentials, including any a named credential supplies. A
    chained call may land on any deployment, and only the store that issued its id
    holds that reply. It raises under a litellm proxy too, since the proxy picks
    the store.

    Example:
        .. code-block:: python

            from litellm import Router
            from langchain_litellm import ChatLiteLLMRouter

            router = Router(
                model_list=[
                    {
                        "model_name": "gpt-4o-mini",
                        "litellm_params": {"model": "openai/responses/gpt-4o-mini"},
                    }
                ]
            )
            llm = ChatLiteLLMRouter(router=router)
            llm.bind_tools([{"type": "web_search"}]).invoke("Today's top headline?")
    """

    router: Any

    def __init__(self, *, router: Any, **kwargs: Any) -> None:
        """Construct Chat LiteLLM Router.

        An unset ``model`` is the first group in the Router's ``model_list``; with
        no group there, leaving it unset raises ``ValueError``.
        """
        if not kwargs.get("model"):
            if router.model_list:
                kwargs["model"] = router.model_list[0]["model_name"]
            elif not kwargs.get("model_name"):
                raise ValueError(
                    f'{type(self).__name__} needs a model: pass model="<model group>", '
                    "since the Router's model_list names none."
                )
        super().__init__(router=router, **kwargs)  # type: ignore[call-arg]
        self.router = router

    @property
    def _llm_type(self) -> str:
        return "LiteLLMRouter"

    def _prepare_params_for_router(self, params: Any) -> None:
        """Add the metadata slot the Router fills in.

        A ``None`` ``api_base`` is already stripped by the caller's None filter, so
        the Router picks its deployment's own; an explicitly configured one is the
        caller's choice and is left alone.
        """
        params.setdefault("metadata", {})

    def set_default_model(self, model_name: str) -> None:
        """Set the default model to use for completion calls.

        Sets `self.model` to `model_name` if it is in the litellm router's
        (`self.router`) model list. This provides the default model to use
        for completion calls if no `model` kwarg is provided.
        """
        model_list = self.router.model_list
        if not model_list:
            raise ValueError("model_list is None or empty.")
        for entry in model_list:
            if entry["model_name"] == model_name:
                self.model = model_name
                # _default_params prefers model_name, so setting only `model`
                # would leave the previous default in force.
                self.model_name = model_name
                return
        raise ValueError(f"Model {model_name} not found in model_list.")

    def _get_fallback_rules(
            self,
            params: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Resolve per-call fallback rules over router defaults."""

        fallback_rules = {}

        for key in _FALLBACK_SETTINGS:
            if key in params:
                fallback_rules[key] = params[key]
            else:
                fallback_rules[key] = getattr(self.router, key, None)

        return fallback_rules

    def _get_group_deployments(
            self,
            group: str,
    ) -> list[dict[str, Any]]:
        """Collect public deployment settings for a model group."""

        deployments = []
        model_list = self.router.get_model_list(model_name=group) or []

        for deployment in model_list:
            settings = dict(deployment.get("litellm_params") or {})
            model_info = deployment.get("model_info") or {}
            base_model = model_info.get("base_model")

            if base_model is not None:
                settings.setdefault("base_model", base_model)

            deployments.append(
                {
                    "group": group,
                    "settings": _public_cache_settings(
                        settings, exclude=_FALLBACK_SETTINGS
                    ),
                }
            )

        return deployments

    def _get_group_fallback(
            self,
            group: str,
            fallback_rules: dict[str, Any],
    ) -> dict[str, Any]:
        
        active_fallbacks = {}

        for key, value in fallback_rules.items():
            chain, _ = get_fallback_model_group(value or [], group)

            if chain:
                active_fallbacks[key] = chain

        return active_fallbacks


    def _cache_destination(self, params: Mapping[str, Any]) -> Any:

        defaults = self.router.default_litellm_params or {}
        fallback_rules = self._get_fallback_rules(params)

        model = params.get("model")

        pending_group: list[str] = []
        visited_groups: set[str] = set()

        deployments: list[dict[str, Any]] = []
        active_fallbacks: dict[str, dict[str, Any]] = {}

        if isinstance(model, str):
            pending_group.append(model)
            visited_groups.add(model)

        for group in pending_group:

            #collect deploymens for the current group.
            deployments.extend(self._get_group_deployments(group))

            #Find applicable fallback chains.
            group_fallbacks = self._get_group_fallback(group, fallback_rules)

            if not group_fallbacks:
                continue

            active_fallbacks[group] = _public_request_params(group_fallbacks)

            #Discover additional model groups.
            for chain in group_fallbacks.values():
                for fallback in chain:
                    if isinstance(fallback, Mapping):
                        target = fallback.get("model")
                    else:
                        target = fallback

                    if isinstance(target, str) and target not in visited_groups:
                        visited_groups.add(target)
                        pending_group.append(target)

        return {
            "defaults": _public_cache_settings(
                defaults, exclude=_FALLBACK_SETTINGS
            ),
            "deployments": deployments,
            "fallback": active_fallbacks,
        }

    def _is_claude_model(self) -> bool:
        """Answer for the deployments a call may reach, not the Router alias.

        ``model``/``model_name`` here is the Router's alias, which need not contain
        the provider's model name at all, so the base implementation would miss a
        Claude deployment routed under an unrelated alias.
        """
        matched = self._entries_litellm_may_try()
        if not matched:
            return super()._is_claude_model()
        # A model group can fan across providers, so any Claude deployment counts.
        return any(
            _is_claude(entry.get("litellm_params", {}).get("model"))
            for entry in matched
        )

    def _thinking_endpoint(
        self, params: dict[str, Any], *, legacy: bool = False
    ) -> str | None:
        return self._group_endpoint(
            params, partial(super()._thinking_endpoint, legacy=legacy)
        )

    def _reasoning_endpoint(self, params: dict[str, Any]) -> str | None:
        return self._group_endpoint(params, super()._reasoning_endpoint)

    def _group_endpoint(
        self,
        params: dict[str, Any],
        resolve: Callable[[dict[str, Any]], str | None],
    ) -> str | None:
        """The one endpoint every deployment this request can reach shares.

        Each deployment resolves as a direct call would, layered as the Router sends it.
        """
        groups = self._reachable_groups(params)
        if groups is None:
            return None
        deployments = [
            deployment
            for group in groups
            for deployment in self._deployments({**params, "model": group})
        ]
        endpoints = set()
        for deployment in deployments:
            endpoints.add(resolve(deployment))
        views = [{k: d.get(k) for k in _REPLAY_SETTINGS} for d in deployments]
        if len(endpoints) != 1 or any(view != views[0] for view in views):
            return None
        return endpoints.pop()

    def _reachable_groups(self, params: Mapping[str, Any]) -> list[str] | None:
        """The called group and every group the Router's own fallbacks name, or None
        when the call may reach a deployment none of them lists.

        Every chain counts, whatever group it is keyed by: that covers the generic
        ``"*"`` chain, litellm's looser key matching and a fallback's own fallbacks
        without copying litellm's lookup. Checking more groups than the Router would
        try can only turn replay off.
        """
        called = params.get("model")
        if not isinstance(called, str):
            return None
        targets: list[str] = []
        for key in _FALLBACK_SETTINGS:
            entries = getattr(self.router, key, None) or []
            if not isinstance(entries, list):
                return None
            for entry in entries:
                if not isinstance(entry, Mapping):
                    return None
                for chain in entry.values():
                    # A target that overrides params is a call of its own.
                    if not isinstance(chain, list) or not all(
                        isinstance(target, str) for target in chain
                    ):
                        return None
                    targets.extend(chain)
        groups = list(dict.fromkeys([called, *targets]))
        for group in groups:
            reached = {**params, "model": group}
            if self._unknown_reach(reached, router_fallbacks_followed=True) is not None:
                return None
            # A group served only by a wildcard has no deployments to check.
            if not self._deployments(reached):
                return None
        return groups

    def _unknown_reach(
        self, params: Mapping[str, Any], *, router_fallbacks_followed: bool = False
    ) -> str | None:
        """Why this call may reach deployments other than its group's own, or None.

        The Router re-sends the same messages to any fallback: its own, the call's,
        and those its defaults or a deployment hand to litellm, which a call cannot
        clear. An alias or a deployment id of the group's name points it elsewhere,
        as does a specific deployment, and a team caller gets the team's own. With
        ``router_fallbacks_followed``, the caller has added the groups the Router's
        own fallbacks name, so those alone do not count.
        """
        group = params.get("model")
        router = self.router
        defaults = getattr(router, "default_litellm_params", None) or {}
        for key in _FALLBACK_SETTINGS:
            if getattr(router, key, None) and not router_fallbacks_followed:
                return f"the Router sets {key}"
            if defaults.get(key):
                return f"the Router's default_litellm_params set {key}"
            if params.get(key):
                return f"the call sets {key}"
        if litellm.model_fallbacks:
            return "litellm.model_fallbacks is set"
        if params.get("specific_deployment"):
            return "the call sets specific_deployment"
        if group in (getattr(router, "model_group_alias", None) or {}):
            return f"the Router's model_group_alias sends {group!r} to another group"
        for entry in getattr(router, "model_list", None) or []:
            if (entry.get("model_info") or {}).get("id") == group:
                return (
                    f"a deployment's model_info id is also {group!r}, and the Router "
                    "matches ids before group names"
                )
            own = entry.get("litellm_params") or {}
            for key in _FALLBACK_SETTINGS:
                if entry.get("model_name") == group and own.get(key):
                    return f"a deployment of {group!r} sets {key}"
        # The Router reads a caller's team from either bucket before it picks.
        buckets = (
            params.get("metadata"),
            params.get("litellm_metadata"),
            defaults.get("metadata"),
        )
        if any(
            isinstance(metadata, Mapping) and metadata.get("user_api_key_team_id")
            for metadata in buckets
        ):
            return (
                "the caller is a team, and the Router serves a team its own deployments"
            )
        return None

    def _route_to_responses_api(self, params: Mapping[str, Any]) -> str:
        """Check that litellm sends every deployment this call can reach to a
        Responses API, and send the call unchanged.

        The Router picks the deployment on each call, so there is no one model name
        to route: each deployment has to be one litellm sends there already.
        """
        group = params["model"]
        flag = (
            "use_previous_response_id"
            if self.use_previous_response_id
            else "use_responses_api"
        )
        sent = _without_none(params)
        unknown = self._unknown_reach(sent)
        if unknown is not None:
            hint = (
                "The flag only checks: without use_responses_api, a deployment "
                "named '<provider>/responses/<model>' still reaches the "
                "Responses API."
                if flag == "use_responses_api"
                else "Chained calls must reach one response store, so remove that "
                "routing or disable use_previous_response_id."
            )
            raise ValueError(
                f"{flag}=True, but {unknown}, so a call to model group "
                f"{group!r} may reach deployments ChatLiteLLMRouter cannot check. "
                f"{hint}"
            )
        deployments = self._deployments(sent)
        if not deployments:
            raise ValueError(
                f"{flag}=True, but no model_list entry has model_name "
                f"{group!r}, so ChatLiteLLMRouter cannot tell which deployments serve "
                "it, such as a wildcard one. Add an explicit deployment for the "
                f"group or disable {flag}."
            )
        # Ahead of the deployment checks: under a proxy they name the wrong cause.
        if self.use_previous_response_id and (
            litellm.use_litellm_proxy is True
            or litellm.get_secret_bool("USE_LITELLM_PROXY") is True
        ):
            raise ValueError(
                "use_previous_response_id=True cannot safely chain model "
                f"group {group!r} because litellm.use_litellm_proxy or "
                "USE_LITELLM_PROXY is enabled and the proxy may select a "
                "different response store. Disable proxy routing or disable "
                "use_previous_response_id."
            )
        # Replay ignores this one: the mirrored reply never reaches the caller.
        mirrors = [d["silent_model"] for d in deployments if d.get("silent_model")]
        if mirrors:
            raise ValueError(
                f"{flag}=True, but a deployment of model group {group!r} "
                "sets silent_model, so the Router also sends each call to "
                f"{', '.join(repr(m) for m in dict.fromkeys(mirrors))}, which "
                "ChatLiteLLMRouter does not check. Remove silent_model or disable "
                f"{flag}."
            )
        gaps: dict[str, str] = {}
        entries = self._group_entries(sent.get("model"))
        for entry, deployment in zip(entries, deployments, strict=True):
            gap = _deployment_gap(deployment, entry.get("model_info"))
            if gap is not None:
                gaps.setdefault(deployment["model"], gap)
        if gaps:
            lines = "".join(f"\n- {model!r}: {gap}" for model, gap in gaps.items())
            # Each line names the rename that fixes it, where a rename can.
            fix = (
                "\nChain only deployments litellm sends to a Responses API, or drop "
                "use_previous_response_id to send the full history."
                if self.use_previous_response_id
                else ""
            )
            raise ValueError(
                f"{flag}=True, but litellm would not send every deployment "
                f"of model group {group!r} to a Responses API:{lines}{fix}"
            )
        if self.use_previous_response_id:
            self._check_one_response_store(sent, group)
        return group

    def _check_one_response_store(self, sent: dict[str, Any], group: str) -> None:
        """Refuse a chained call unless every deployment of ``group`` keeps its
        replies in one response store, the one that issued the id it chains on."""
        # previous_response_id names stored state, not a destination, so only this
        # check leaves it out; the reach checks still see it.
        store_params = {
            key: value for key, value in sent.items() if key != "previous_response_id"
        }
        deployments = self._deployments(store_params)
        if any(
            deployment.get("store") is False
            or (
                isinstance(deployment.get("extra_body"), Mapping)
                and deployment["extra_body"].get("store") is False
            )
            for deployment in deployments
        ):
            raise ValueError(
                "use_previous_response_id=True requires stored Responses API "
                f"replies, but store=False is configured in store or "
                f"extra_body for model group {group!r}. Remove store=False or "
                "disable use_previous_response_id."
            )
        store_keys = [_deployment_store_key(deployment) for deployment in deployments]
        if any(key is None for key in store_keys):
            raise ValueError(
                "use_previous_response_id=True cannot resolve the response "
                f"store for every deployment of model group {group!r}. Set a "
                "supported provider and API base, or disable "
                "use_previous_response_id."
            )
        if any(key != store_keys[0] for key in store_keys[1:]):
            differences = []
            if len({key[0] for key in store_keys if key is not None}) > 1:
                differences.append("different providers")
            if len({key[1] for key in store_keys if key is not None}) > 1:
                differences.append("different API base URLs")
            if len({key[2] for key in store_keys if key is not None}) > 1:
                differences.append("different credentials")
            raise ValueError(
                "use_previous_response_id=True cannot safely chain model "
                f"group {group!r} because deployments use "
                f"{', '.join(differences)}. Configure the deployments with "
                "one shared provider, API base, and credentials, or disable "
                "use_previous_response_id."
            )

    def _replay_params(self, params: dict[str, Any]) -> Mapping[str, Any]:
        """The group's deployment as sent. With an endpoint there is at least one,
        and every one has the same replay settings."""
        return self._deployments(params)[0]

    def _group_entries(self, group: Any) -> list[Mapping[str, Any]]:
        """The ``model_list`` entries named after ``group``, in the Router's order."""
        return [
            entry
            for entry in getattr(self.router, "model_list", None) or []
            if entry.get("model_name") == group
        ]

    def _deployments(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Each deployment of the called group, layered as the Router sends it, in
        the order of ``_group_entries``."""
        defaults = getattr(self.router, "default_litellm_params", None) or {}
        deployments = []
        for entry in self._group_entries(params.get("model")):
            deployment = _deployment_as_sent(
                entry.get("litellm_params") or {}, defaults, params
            )
            if not deployment.get("base_model"):
                deployment["base_model"] = (entry.get("model_info") or {}).get(
                    "base_model"
                )
            deployments.append(deployment)
        return deployments

    def _litellm_sends_manual_thinking(self, overrides: Mapping[str, Any]) -> bool:
        """Answer for the Claude deployments a call may reach, each as the Router sends
        it: a deployment or the Router's defaults can set thinking alone."""
        matched = self._entries_litellm_may_try()
        if not matched:
            return super()._litellm_sends_manual_thinking(overrides)
        # None means not supplied, so the deployment's value stays.
        caller = _without_none(
            {"max_tokens": self.max_tokens, **self.model_kwargs, **overrides}
        )
        defaults = getattr(self.router, "default_litellm_params", None) or {}
        return any(
            _is_claude(params.get("model"))
            and _sends_manual_thinking(
                params["model"],
                params.get("custom_llm_provider"),
                params.get("api_base"),
                _deployment_as_sent(params, defaults, caller),
            )
            for params in (entry.get("litellm_params", {}) for entry in matched)
        )

    def _model_refuses_forced_tools(self, overrides: Mapping[str, Any]) -> bool:
        """Answer for the deployments a call may reach, not the Router alias."""
        matched = self._entries_litellm_may_try()
        if not matched:
            return super()._model_refuses_forced_tools(overrides)
        return any(
            _refuses_forced_tools(
                params.get("model"), params.get("custom_llm_provider")
            )
            for params in (entry.get("litellm_params", {}) for entry in matched)
        )

    def _entries_litellm_may_try(self) -> list[dict[str, Any]]:
        """The deployments litellm may try for a call: its group's, then those of each
        group its fallbacks name, theirs included, every group resolved as the Router
        resolves it, by name, ``model_group_alias`` or wildcard.

        Chains come from litellm's own lookup. Replay's ``_reachable_groups`` counts
        every chain, since more groups can only turn replay off; here a chain the call
        never takes would strip the forced choice from every call.

        Empty when the Router resolves the called group to none, as for a
        deployment's own model name, which the base class then reads as a model.
        """
        router = self.router
        groups = [self.model_name or self.model]
        entries = router.get_model_list(model_name=groups[0]) or []
        if not entries:
            return []
        for group in groups:
            for key in _FALLBACK_SETTINGS:
                chain, _ = get_fallback_model_group(
                    getattr(router, key, None) or [], group
                )
                for target in chain or []:
                    # A fallback that overrides params is a dict with its group as
                    # model, or with no model to retry this group.
                    name = (
                        target.get("model") if isinstance(target, Mapping) else target
                    )
                    if isinstance(name, str) and name not in groups:
                        groups.append(name)
                        entries.extend(router.get_model_list(model_name=name) or [])
        return entries

    def completion_with_retry(
        self, run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any
    ) -> Any:
        """Use tenacity to retry the router completion call.

        Note: `max_retries` here is independent of any retry/fallback
        configuration (e.g. `num_retries`, `fallbacks`) set on the
        underlying `litellm.Router` instance. If both are configured,
        retries will stack.
        """
        retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        def _completion_with_retry(**kwargs: Any) -> Any:
            return self.router.completion(**kwargs)

        return _completion_with_retry(**kwargs)

    async def acompletion_with_retry(
        self,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Any:
        """Use tenacity to retry the async router completion call.

        Note: `max_retries` here is independent of any retry/fallback
        configuration (e.g. `num_retries`, `fallbacks`) set on the
        underlying `litellm.Router` instance. If both are configured,
        retries will stack.
        """
        retry_decorator = _create_retry_decorator(self, run_manager=run_manager)

        @retry_decorator
        async def _completion_with_retry(**kwargs: Any) -> Any:
            return await self.router.acompletion(**kwargs)

        return await _completion_with_retry(**kwargs)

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
        params = {k: v for k, v in params.items() if v is not None}
        self._prepare_params_for_router(params)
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

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        default_chunk_class = AIMessageChunk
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
        # After the default, so a caller's explicit None survives the way it does on
        # the base class rather than being filtered out here.
        params = {
            key: value
            for key, value in params.items()
            if value is not None or key == "stream_options"
        }
        self._prepare_params_for_router(params)
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        thinking = _ThinkingBlockAssembler(*binding) if binding else None
        first_chunk_yielded = False
        cost_named = False
        reply_id = None

        for chunk in self.completion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            if chunk.get("id"):
                reply_id = chunk["id"]
            usage_metadata = None
            if chunk.get("usage"):
                usage_metadata = _create_usage_metadata(chunk["usage"])

            # Read while `chunk` is still the raw response: both the usage-only
            # branch below and the content path need these. A cost named on two
            # chunks cannot be merged, since langchain raises on two floats.
            cost_metadata = {} if cost_named else _stream_cost_metadata(chunk)
            deployment_metadata = (
                {} if first_chunk_yielded else _deployment_metadata(chunk, self.router)
            )

            if len(chunk["choices"]) == 0:
                # If the chunk has usage metadata but no content (typical for final stream chunk),
                # yield it so the usage is not lost.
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
                        run_manager.on_llm_new_token("", chunk=cg_chunk, **params)
                    yield cg_chunk
                continue

            # Process standard content chunks
            delta = chunk["choices"][0]["delta"]
            # Read before `chunk` is rebound from the raw mapping to the message.
            finish_reason = chunk["choices"][0].get("finish_reason")
            root_metadata = _extract_root_provider_specific_fields(chunk)
            chunk = _convert_delta_to_message_chunk(
                delta, default_chunk_class, thinking, reasoning
            )

            # Attach usage if it exists on a content chunk
            if usage_metadata and isinstance(chunk, AIMessageChunk):
                chunk.usage_metadata = usage_metadata

            # Set response_metadata on the first chunk only
            if not first_chunk_yielded and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                    # Named once: it holds for the whole response, and langchain
                    # concatenates a string that two merged chunks both carry.
                    **deployment_metadata,
                }
                first_chunk_yielded = True

            if finish_reason is not None and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["finish_reason"] = finish_reason
                if reply_id:
                    chunk.response_metadata["id"] = reply_id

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
                run_manager.on_llm_new_token(chunk.content, chunk=cg_chunk, **params)
            yield cg_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        default_chunk_class = AIMessageChunk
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
        # After the default, so a caller's explicit None survives the way it does on
        # the base class rather than being filtered out here.
        params = {
            key: value
            for key, value in params.items()
            if value is not None or key == "stream_options"
        }
        self._prepare_params_for_router(params)
        reasoning = self._bind_reasoning(
            messages, message_dicts, params, chained_response_id
        )
        binding = self._bind_thinking(messages, message_dicts, params)
        thinking = _ThinkingBlockAssembler(*binding) if binding else None
        first_chunk_yielded = False
        cost_named = False
        reply_id = None

        async for chunk in await self.acompletion_with_retry(
            messages=message_dicts, run_manager=run_manager, **params
        ):
            if chunk.get("id"):
                reply_id = chunk["id"]
            # Parse usage metadata first
            usage_metadata = None
            if chunk.get("usage"):
                usage_metadata = _create_usage_metadata(chunk["usage"])

            # Read while `chunk` is still the raw response: both the usage-only
            # branch below and the content path need these. A cost named on two
            # chunks cannot be merged, since langchain raises on two floats.
            cost_metadata = {} if cost_named else _stream_cost_metadata(chunk)
            deployment_metadata = (
                {} if first_chunk_yielded else _deployment_metadata(chunk, self.router)
            )

            # Check for empty choices
            if len(chunk["choices"]) == 0:
                # Yield pure usage chunk if present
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
                        await run_manager.on_llm_new_token("", chunk=cg_chunk, **params)
                    yield cg_chunk
                continue

            delta = chunk["choices"][0]["delta"]
            # Read before `chunk` is rebound from the raw mapping to the message.
            finish_reason = chunk["choices"][0].get("finish_reason")
            root_metadata = _extract_root_provider_specific_fields(chunk)
            chunk = _convert_delta_to_message_chunk(
                delta, default_chunk_class, thinking, reasoning
            )

            if usage_metadata and isinstance(chunk, AIMessageChunk):
                chunk.usage_metadata = usage_metadata

            # Set response_metadata on the first chunk only
            if not first_chunk_yielded and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                    # Named once: it holds for the whole response, and langchain
                    # concatenates a string that two merged chunks both carry.
                    **deployment_metadata,
                }
                first_chunk_yielded = True

            if finish_reason is not None and isinstance(chunk, AIMessageChunk):
                chunk.response_metadata["finish_reason"] = finish_reason
                if reply_id:
                    chunk.response_metadata["id"] = reply_id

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
                await run_manager.on_llm_new_token(
                    chunk.content, chunk=cg_chunk, **params
                )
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
        params = {k: v for k, v in params.items() if v is not None}
        self._prepare_params_for_router(params)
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

    # from
    # https://github.com/langchain-ai/langchain/blob/master/libs/community/langchain_community/chat_models/openai.py
    # but modified to handle LiteLLM Usage class
    def _combine_llm_outputs(
        self, llm_outputs: list[dict[str, Any] | None]
    ) -> dict[str, Any]:
        overall_token_usage: dict[str, Any] = {}
        system_fingerprint = None
        for output in llm_outputs:
            if output is None:
                # Happens in streaming
                continue
            token_usage = output["token_usage"]
            if token_usage is not None:
                # May be a litellm Usage model or the plain dict a caller mocked.
                usage_items = (
                    token_usage.model_dump()
                    if hasattr(token_usage, "model_dump")
                    else dict(token_usage)
                )
                _merge_token_usage(overall_token_usage, usage_items)
            if system_fingerprint is None:
                system_fingerprint = output.get("system_fingerprint")
        combined = {"token_usage": overall_token_usage, "model_name": self.model}
        if system_fingerprint:
            combined["system_fingerprint"] = system_fingerprint
        return combined

    def _create_chat_result(
        self, response: Mapping[str, Any], **params: Any
    ) -> ChatResult:
        from litellm.utils import Usage

        generations = []
        token_usage = response.get("usage", Usage(prompt_tokens=0, total_tokens=0))
        usage_metadata = _create_usage_metadata(token_usage)
        for res in _rejoin_split_reply(response["choices"], params.get("n")):
            message = _convert_dict_to_message(res["message"])
            if isinstance(message, AIMessage):
                message.response_metadata = {
                    "model_name": self.model_name or self.model,
                    "model_provider": "litellm",
                    **_response_id_metadata(response),
                    **_deployment_metadata(response, self.router),
                    **_cost_metadata(response),
                }
                message.usage_metadata = usage_metadata
            gen = ChatGeneration(
                message=message,
                generation_info={"finish_reason": res.get("finish_reason")},
            )
            generations.append(gen)
        # The Router fills `params["metadata"]` in place with its own routing and
        # rate-limit bookkeeping. Core merges whatever is here into the message, so
        # nothing enters it that this class did not choose to name.
        llm_output: dict[str, Any] = {token_usage_key_name: token_usage}

        # Check standard field first, then fallback to Vertex specific field
        provider_specific_fields = response.get("provider_specific_fields")
        if not provider_specific_fields:
            provider_specific_fields = response.get("vertex_ai_grounding_metadata")

        # Add top-level provider_specific_fields if present in response
        if provider_specific_fields:
            llm_output["provider_specific_fields"] = provider_specific_fields

        return ChatResult(generations=generations, llm_output=llm_output)
