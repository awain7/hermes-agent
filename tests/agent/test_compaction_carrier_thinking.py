"""A turn that carries a compaction summary replays no thinking (fork patch, awain7/hermes-agent).

Keep-tail compaction merges the summary into the first retained assistant reply and keeps that reply's signed
thinking (``carry_summary_into_replay_sidecars``). Sent as is, Claude sees genuine reasoning attached to text it
never wrote: in the case that found this, Opus 5.5 refused every later request of the compacted chat with
``stop_details.category == "reasoning_extraction"`` ("reverse engineering or duplicating model outputs"), and a
live A/B on the rebuilt request showed that dropping that one block, and nothing else, lifts the refusal.
Accounts created before 2026-08-31 are not enforced on the history-editing check, so no 400 ever triggered
Hermes' signature recovery. The block is dropped, never demoted to text: plain-text reasoning is what the
classifier objects to.
"""

from agent.anthropic_message_convert import convert_messages_to_anthropic
from session_rules.turns import SUMMARY_PREFIX

ANTHROPIC = "https://api.anthropic.com"
OPUS = "claude-opus-5-5"
# The merged-carrier shape session_rules.turns writes: prior tail text, delimiter, then the handoff summary.
CARRIER_TEXT = (
    "[PRIOR CONTEXT — for reference only; not a new message] The first answer is 42.\n\n"
    "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]\n\n"
    f"{SUMMARY_PREFIX}\n## Historical Task Snapshot\n- answered two arithmetic questions\n"
    "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
)


def _signed(text):
    return [{"type": "thinking", "thinking": text, "signature": f"sig-{text}"}]


def _thinking(message):
    return [b for b in message["content"] if b.get("type") in ("thinking", "redacted_thinking")]


def _texts(message):
    return [b["text"] for b in message["content"] if b.get("type") == "text"]


def test_the_summary_carrier_replays_no_thinking_and_no_demoted_reasoning():
    _system, wire = convert_messages_to_anthropic([
        {"role": "user", "content": "what is six times seven?"},
        {"role": "assistant", "content": CARRIER_TEXT, "reasoning_details": _signed("multiplying six by seven")},
        {"role": "user", "content": "and half of that?"},
        {"role": "assistant", "content": "21.", "reasoning_details": _signed("halving 42")},
        {"role": "user", "content": "thanks, one more question"},
    ], base_url=ANTHROPIC, model=OPUS)

    carrier, later = wire[1], wire[3]
    assert _thinking(carrier) == []
    assert _texts(carrier) == [CARRIER_TEXT]  # the reasoning is gone, not turned into visible text
    assert _thinking(later) == _signed("halving 42")  # turns produced normally keep theirs
    assert all(not key.startswith("_") for m in wire for key in m)  # internal flags never reach the wire


def test_a_carrier_inside_the_in_flight_tool_loop_keeps_its_thinking():
    """The API requires the in-flight tool loop's thinking back; dropping it there would turn the refusal
    into a 400, so that rare shape keeps the upstream behaviour."""
    _system, wire = convert_messages_to_anthropic([
        {"role": "user", "content": "check the build"},
        {"role": "assistant", "content": CARRIER_TEXT, "reasoning_details": _signed("need the build status"),
         "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "green"},
    ], base_url=ANTHROPIC, model=OPUS)

    assert _thinking(wire[1]) == _signed("need the build status")
