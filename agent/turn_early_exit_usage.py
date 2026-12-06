"""Usage of a reply the loop handles before ``record_response_usage`` (fork patch, awain7/hermes-agent).

``check_api_response`` hands a safety refusal (``content_filter``) and a truncated reply (``length``) to their
own handlers, and those exits never reach ``record_response_usage``. The provider bills both replies: it read the
whole prompt, and may have written it to the prompt cache. The refusal handler can also activate the fallback,
which rewrites ``agent.model`` / ``provider`` before anything is booked, so the caller captures the route first and
the reply is booked under it. Only the accounting slice of ``record_response_usage`` runs here: a reply the loop
discards moves no compressor, usage anchor or prompt-cache clock.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from agent.prompt_cache_lifecycle.warmer import session_totals_lock
from agent.turn_usage import add_session_usage, queue_usage
from agent.usage_pricing import estimate_usage_cost, normalize_usage, with_served_service_tier

logger = logging.getLogger("agent.conversation_loop")


@dataclass(frozen=True)
class BilledRoute:
    """The route a reply was served on, captured before a handler can switch to the fallback."""

    model: Optional[str]
    provider: Optional[str]
    base_url: Optional[str]
    api_mode: Optional[str]
    api_key: str

    @classmethod
    def of(cls, agent: Any) -> BilledRoute:
        return cls(getattr(agent, "model", None), getattr(agent, "provider", None), getattr(agent, "base_url", None),
                   getattr(agent, "api_mode", None), getattr(agent, "api_key", "") or "")


def record_early_exit_usage(agent: Any, response: Any, route: BilledRoute, *, api_duration: float, outcome: str) -> None:
    """Book *response*'s tokens and cost on *route*; *outcome* (``refused`` / ``truncated``) names the exit in the
    ``API call #`` log line. A reply without usage books nothing."""
    raw_usage = getattr(response, "usage", None)
    if not raw_usage:
        return
    try:
        _book(agent, response, raw_usage, route, api_duration=api_duration, outcome=outcome)
    except Exception:  # accounting must never break the refusal or truncation handling; the loss is logged
        logger.warning("Usage of a %s reply was not booked (session=%s)", outcome, getattr(agent, "session_id", None),
                       exc_info=True)


def _book(agent: Any, response: Any, raw_usage: Any, route: BilledRoute, *, api_duration: float, outcome: str) -> None:
    usage = with_served_service_tier(normalize_usage(raw_usage, provider=route.provider, api_mode=route.api_mode), response)
    cost = estimate_usage_cost(route.model, usage, provider=route.provider, base_url=route.base_url, api_key=route.api_key)
    cost_usd = float(cost.amount_usd) if cost.amount_usd is not None else None
    with session_totals_lock(agent):
        agent.session_api_calls += 1  # a completed provider attempt, as record_response_usage counts it
        add_session_usage(agent, usage, prompt_tokens=usage.prompt_tokens, completion_tokens=usage.output_tokens,
                          total_tokens=usage.total_tokens)
        if cost_usd is not None:
            agent.session_estimated_cost_usd += cost_usd
    logger.info(
        "API call #%d %s: model=%s provider=%s in=%d out=%d latency=%.1fs cache=%d write=%d",
        agent.session_api_calls, outcome, route.model, route.provider or "unknown", usage.prompt_tokens,
        usage.output_tokens, api_duration, usage.cache_read_tokens, usage.cache_write_tokens,
    )
    if not (agent._session_db and agent.session_id):
        return
    if not agent._session_db_created:
        agent._ensure_db_session()
    queue_usage(
        agent,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        estimated_cost_usd=cost_usd,
        cost_status=cost.status,
        cost_source=cost.source,
        billing_provider=route.provider,
        billing_base_url=route.base_url,
        billing_mode="subscription_included" if cost.status == "included" else None,
        model=route.model,
        api_call_count=1,
        task=getattr(agent, "_turn_route_task", "") or "",
    )
