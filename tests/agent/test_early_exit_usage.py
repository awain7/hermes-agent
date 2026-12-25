"""A refused or truncated reply is still billed, so it is still booked, once, on the route that produced it.

Fork regression test (awain7/hermes-agent). The fork first fixed this with its own early-exit booking; upstream
now books these replies itself in ``check_api_response`` (``record_response_usage(accepted=False)``), so since
2026-12-25 the test guards upstream's code. In the case that found this, each Claude refusal
(``reasoning_extraction``) still wrote its whole ~70k-token prompt to the cache, and the provider billed what no
Hermes report showed. The refusal handler also switches to the fallback route, so the reply has to be booked
before the switch.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.turn_response_check import check_api_response
from agent.turn_retry_state import TurnRetryState
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

_COUNTERS = ("session_api_calls", "session_prompt_tokens", "session_completion_tokens", "session_total_tokens",
             "session_input_tokens", "session_output_tokens", "session_cache_read_tokens",
             "session_cache_write_tokens", "session_reasoning_tokens")
# A refused reply: the prompt was written to the cache in full, nothing came back.
_REFUSED_USAGE = dict(input_tokens=4, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=78_256)


@pytest.fixture()
def store(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, session_id="s1", source="telegram")
    yield store
    store.close()


def _agent(store, *, fallback: bool):
    import agent.transports.anthropic  # registers the transport
    from agent.transports import get_transport

    agent = MagicMock()
    agent.api_mode, agent.provider, agent.model = "anthropic_messages", "anthropic", "claude-opus-5-5"
    agent.base_url, agent.api_key, agent.log_prefix, agent.platform = "https://api.anthropic.com", "", "", "telegram"
    agent._get_transport.return_value = get_transport("anthropic_messages")
    agent._is_anthropic_oauth, agent._prompt_cache_warmer, agent._turn_route_task = False, None, ""
    agent._extract_reasoning.return_value = ""
    # No MoA client and no earlier cache state, as on a plain route: a mock in either reaches the cache event,
    # which then cannot be serialized, and the booking is dropped with only a debug line.
    agent.client = agent._prompt_cache_attempt = agent._prompt_cache_clock = None
    agent._prompt_cache_clock_restored, agent._prompt_cache_compression_mark = True, 0
    agent.context_compressor.compression_count = 0
    for name in _COUNTERS:
        setattr(agent, name, 0)
    agent.session_estimated_cost_usd = 0.0
    agent.persistence, agent._session_db, agent.session_id, agent._session_db_created = store, store, "s1", True
    agent._has_pending_fallback.return_value = fallback

    def _activate(**_):
        if not fallback:
            return False
        agent.provider, agent.model = "openai-codex", "gpt-6.1-sol"
        agent.base_url = "https://chatgpt.com/backend-api/codex/"
        return True

    agent._try_activate_fallback.side_effect = _activate
    return agent


def _check(agent, response):
    return check_api_response(
        agent, response=response, _retry=TurnRetryState(), thinking_spinner=None,
        messages=[{"role": "user", "content": "hi"}], api_messages=[], api_kwargs={}, active_system_prompt=None,
        conversation_history=[], finish_reason=None, retry_count=0, max_retries=3, compression_attempts=0,
        max_compression_attempts=3, length_continue_retries=0, truncated_response_parts=[],
        truncated_tool_call_retries=0, current_turn_user_idx=0, api_call_count=1, api_request_id="r",
        api_start_time=time.time(), effective_task_id="t", turn_id="u", _preflight_compression_blocked=False,
        _last_preflight_pressure=None,
    )


def _booked(store):
    store.usage.flush_usage()
    return [tuple(r) for r in raw_holder(store)._read_all(
        "SELECT model, billing_provider, api_call_count, input_tokens, output_tokens, cache_write_tokens,"
        " ROUND(estimated_cost_usd, 6) FROM session_model_usage WHERE session_id = 's1'")]


def _refusal():
    return SimpleNamespace(
        content=[], stop_reason="refusal", model="claude-opus-5-5", usage=SimpleNamespace(**_REFUSED_USAGE),
        stop_details={"type": "refusal", "category": "reasoning_extraction", "explanation": None},
    )


def test_refusal_answered_by_the_fallback_is_booked_on_the_route_that_refused(store, monkeypatch):
    monkeypatch.setattr("agent.conversation_loop._arm_fallback_restart", lambda *a: "sys")
    agent = _agent(store, fallback=True)

    verdict = _check(agent, _refusal())

    assert verdict.action == "break" and agent.model == "gpt-6.1-sol"  # the fallback took over
    # 78,256 cache-write tokens at Opus 5.5's 5-minute write rate (US$5/M) + 4 input tokens at US$4/M.
    assert _booked(store) == [("claude-opus-5-5", "anthropic", 1, 4, 0, 78_256, 0.391296)]
    assert agent.session_cache_write_tokens == 78_256 and agent.session_api_calls == 1


def test_refusal_surfaced_to_the_user_is_booked(store):
    agent = _agent(store, fallback=False)

    verdict = _check(agent, _refusal())

    assert verdict.action == "return"
    assert _booked(store) == [("claude-opus-5-5", "anthropic", 1, 4, 0, 78_256, 0.391296)]


def test_truncated_reply_the_loop_ends_on_is_booked(store):
    """A reply cut off at ``max_tokens`` that the truncation handler ends the turn on was billed in full."""
    agent = _agent(store, fallback=False)
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="again " * 50)], stop_reason="max_tokens", model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=4_000, cache_read_input_tokens=50_000,
                              cache_creation_input_tokens=0),
        _runaway_repetition=True,
    )

    verdict = _check(agent, response)

    assert verdict.action == "return"
    assert _booked(store) == [("claude-opus-5-5", "anthropic", 1, 10, 4_000, 0, 0.09004)]
