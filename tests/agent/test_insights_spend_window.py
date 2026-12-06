"""Insights count what was SPENT in the window, whichever session spent it (fork patch, awain7/hermes-agent).

A gateway chat stays one session for months. Reading usage only from sessions STARTED in the window dropped a
long chat's recent spend: in the deployment that found this, chats opened one to two months earlier carried more
than half of a month's spend, and ``hermes insights --days 30`` showed none of it.
"""

import time
from types import SimpleNamespace

import pytest

from agent.insights import InsightsEngine
from persistence.sqlite.conversation._store import usage as usage_store
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session, seed_usage

DAY = 86400
NOW = time.time()


@pytest.fixture()
def store(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _session(store, session_id, source, *, started_days_ago):
    seed_session(store, session_id=session_id, source=source, model="claude-opus-5-5")
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ? WHERE id = ?", (NOW - started_days_ago * DAY, session_id)))


def _spend(store, monkeypatch, session_id, cost, *, days_ago=0):
    with monkeypatch.context() as patch:
        patch.setattr(usage_store, "time", SimpleNamespace(time=lambda: NOW - days_ago * DAY))
        seed_usage(store, session_id, input_tokens=10, output_tokens=500, cache_write_tokens=200_000,
                   estimated_cost_usd=cost, cost_status="estimated", cost_source="official_docs_snapshot",
                   model="claude-opus-5-5", billing_provider="anthropic",
                   billing_base_url="https://api.anthropic.com", api_call_count=1)


def _report(store, **kwargs):
    return InsightsEngine(store, persistence=store).generate(days=30, **kwargs)


def test_a_chat_opened_before_the_window_counts_only_its_spend_inside_it(store, monkeypatch):
    _session(store, "old-chat", "telegram", started_days_ago=60)
    _spend(store, monkeypatch, "old-chat", 5.00, days_ago=40)  # before the window: not counted
    _spend(store, monkeypatch, "old-chat", 1.25)
    _session(store, "new-chat", "telegram", started_days_ago=1)
    _spend(store, monkeypatch, "new-chat", 0.50)

    report = _report(store)

    assert report["overview"]["estimated_cost"] == pytest.approx(1.75)
    assert report["overview"]["carried_sessions"] == 1
    assert report["overview"]["carried_cost"] == pytest.approx(1.25)
    (model,) = report["models"]
    assert model["sessions"] == 2 and model["cost"] == pytest.approx(1.75)
    assert "started before this window" in InsightsEngine(store, persistence=store).format_terminal(report)


def test_a_window_where_only_an_older_chat_spent_is_not_reported_empty(store, monkeypatch):
    _session(store, "old-chat", "telegram", started_days_ago=60)
    _spend(store, monkeypatch, "old-chat", 1.25)

    report = _report(store)

    assert not report["empty"]
    assert report["overview"]["estimated_cost"] == pytest.approx(1.25)
    assert report["overview"]["total_sessions"] == 0  # sessions still count those started in the window
    for text in (InsightsEngine(store, persistence=store).format_terminal(report),
                 InsightsEngine(store, persistence=store).format_gateway(report)):
        assert "1 session(s) started before this window" in text


def test_the_source_filter_applies_to_an_older_chat_too(store, monkeypatch):
    _session(store, "old-chat", "telegram", started_days_ago=60)
    _spend(store, monkeypatch, "old-chat", 1.25)
    _session(store, "cli-chat", "cli", started_days_ago=1)
    _spend(store, monkeypatch, "cli-chat", 0.50)

    assert _report(store, source="cli")["overview"]["estimated_cost"] == pytest.approx(0.50)
    assert _report(store, source="telegram")["overview"]["estimated_cost"] == pytest.approx(1.25)
