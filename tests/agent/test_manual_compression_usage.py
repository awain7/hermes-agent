"""A compaction that runs outside a turn books its summary call (fork patch, awain7/hermes-agent).

The summary is an auxiliary call, and auxiliary calls book their usage only under the ambient accounting
context a turn publishes. Manual ``/compress`` and the gateway's automatic cache-expiry and idle compactions all
run ``compress_now`` outside any turn, so their summary calls were never booked: in the case that found this, a
~100k-token summary call was on the provider's bill and in no Hermes report.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import aux_accounting
from agent.conversation_compression_manual import CompressRequest, compress_now
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture()
def store(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, session_id="chat", source="telegram")
    yield store
    store.close()


def _history():
    return [{"role": role, "content": str(i)} for i, role in enumerate(["user", "assistant"] * 3)]


def _agent(store):
    agent = MagicMock()
    agent._cached_system_prompt, agent.tools, agent.context_compressor = "sys", None, None
    agent._compression_skipped_due_to_lock = None
    agent.persistence, agent._session_db, agent.session_id = store, store, "chat"

    def _compress(*_args, **_kwargs):
        # What ContextCompressor's summary call does through the auxiliary client.
        response = SimpleNamespace(
            model="claude-opus-5-5",
            usage=SimpleNamespace(prompt_tokens=99_684, completion_tokens=9_439, total_tokens=109_123),
            choices=[SimpleNamespace(message=SimpleNamespace(content="summary"))],
        )
        aux_accounting.record_aux_usage(response, "compression")
        return [{"role": "assistant", "content": "summary"}], ""

    agent._compress_context.side_effect = _compress
    return agent


@pytest.mark.parametrize("trigger", [None, "cache_expiry"])
def test_compaction_outside_a_turn_books_its_summary_call(store, trigger):
    result = compress_now(_agent(store), _history(), CompressRequest(), trigger=trigger)

    assert result.status == "compressed"
    store.usage.flush_usage()
    rows = raw_holder(store)._read_all(
        "SELECT task, input_tokens, output_tokens FROM session_model_usage WHERE session_id = 'chat'")
    assert [tuple(r) for r in rows] == [("compression", 99_684, 9_439)]


def test_compaction_leaves_the_ambient_accounting_context_as_it_found_it(store):
    """The gateway reuses executor threads: a context left behind would bill the next aux call to this chat."""
    before = aux_accounting._accounting.get()
    compress_now(_agent(store), _history(), CompressRequest(), trigger="cache_expiry")
    assert aux_accounting._accounting.get() == before
