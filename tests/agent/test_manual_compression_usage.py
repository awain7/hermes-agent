"""A compaction that runs outside a turn books its summary call (fork patch, awain7/hermes-agent).

The summary is an auxiliary call, and auxiliary calls book their usage only under the ambient accounting
context a turn publishes. Manual ``/compress`` and the gateway's automatic cache-expiry and idle compactions all
run ``compress_now`` outside any turn, so their summary calls were never booked: in the case that found this, a
~100k-token summary call was on the provider's bill and in no Hermes report.

The gateway builds the agent for those compactions with its storage handle alone (``persistence=``, no
``session_db=``), so that agent has no ``_session_db``. A first version of this patch read ``_session_db`` only:
the CLI's ``/compress`` was booked, and a gateway ``/compress`` still booked nothing in production.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import aux_accounting
from agent.conversation_compression_manual import CompressRequest, compress_now
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

# How each host builds the compacting agent: the CLI passes its store as ``session_db``, the gateway
# (``_build_manual_compression_agent``) passes only ``persistence``.
AGENT_SHAPES = pytest.mark.parametrize("with_session_db", [True, False], ids=["cli_agent", "gateway_agent"])


@pytest.fixture()
def store(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, session_id="chat", source="telegram")
    yield store
    store.close()


def _history():
    return [{"role": role, "content": str(i)} for i, role in enumerate(["user", "assistant"] * 3)]


def _agent(store, *, with_session_db=True):
    agent = MagicMock()
    agent._cached_system_prompt, agent.tools, agent.context_compressor = "sys", None, None
    agent._compression_skipped_due_to_lock = None
    agent.persistence, agent.session_id = store, "chat"
    agent._session_db = store if with_session_db else None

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


def _booked(store):
    store.usage.flush_usage()
    rows = raw_holder(store)._read_all(
        "SELECT task, input_tokens, output_tokens FROM session_model_usage WHERE session_id = 'chat'")
    return [tuple(r) for r in rows]


@AGENT_SHAPES
@pytest.mark.parametrize("trigger", [None, "cache_expiry"])
def test_compaction_outside_a_turn_books_its_summary_call(store, trigger, with_session_db):
    result = compress_now(_agent(store, with_session_db=with_session_db), _history(), CompressRequest(),
                          trigger=trigger)

    assert result.status == "compressed"
    assert _booked(store) == [("compression", 99_684, 9_439)]


def test_a_read_only_handle_is_never_written_through(store):
    """Without ``_session_db`` the handle is used only when it can write: a reader is left alone, and the
    compaction itself still runs."""
    agent = _agent(store, with_session_db=False)
    agent.persistence = reader = MagicMock(read_only=True)

    result = compress_now(agent, _history(), CompressRequest(), trigger="cache_expiry")

    assert result.status == "compressed"
    reader.usage.record_auxiliary_usage.assert_not_called()
    assert _booked(store) == []


@AGENT_SHAPES
def test_compaction_leaves_the_ambient_accounting_context_as_it_found_it(store, with_session_db):
    """The gateway reuses executor threads: a context left behind would bill the next aux call to this chat."""
    before = aux_accounting._accounting.get()
    compress_now(_agent(store, with_session_db=with_session_db), _history(), CompressRequest(),
                 trigger="cache_expiry")
    assert aux_accounting._accounting.get() == before
