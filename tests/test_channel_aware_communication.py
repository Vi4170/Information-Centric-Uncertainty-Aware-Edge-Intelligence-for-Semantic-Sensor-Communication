"""Tests for the Task 45 channel-aware communication orchestration.

Covers the required decision x channel-condition combinations. Uses the
real VoIEngine (unmodified) and the Task 44 channel presets (unmodified).
"""

import pytest

from src.communication.channel_aware import (
    CommunicationAction,
    attempt_buffered,
    evaluate_communication_action,
)
from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE, DeliveryOutcome
from src.communication.message import MessageType, build_message
from src.voi.voi_engine import VoIEngine

engine = VoIEngine()

DISCARD_RESULT = engine.compute(0.0, 0.0, 0.0, 0.0, 1.0)
BUFFER_RESULT = engine.compute(0.5, 0.5, 0.3, 0.3, 0.5)
SUMMARY_RESULT = engine.compute(0.8, 0.8, 0.7, 0.7, 0.3)
TRANSMIT_RESULT = engine.compute(1.0, 1.0, 1.0, 1.0, 0.0)


def _msg(result, obs_id):
    return build_message(result, observation_id=obs_id, dataset="kaist", experiment_id="cfg")


DISCARD_MSG = _msg(DISCARD_RESULT, "d1")
BUFFER_MSG = _msg(BUFFER_RESULT, "b1")
SUMMARY_MSG = _msg(SUMMARY_RESULT, "s1")
TRANSMIT_MSG = _msg(TRANSMIT_RESULT, "t1")


@pytest.mark.parametrize("channel", [CLEAR, DEGRADED, UNAVAILABLE])
def test_discard_never_sent_on_any_channel(channel):
    outcome = evaluate_communication_action(DISCARD_MSG, channel, seed=1)
    assert outcome.action == CommunicationAction.NOT_SENT.value
    assert outcome.channel_outcome is None


@pytest.mark.parametrize("channel", [CLEAR, DEGRADED, UNAVAILABLE])
def test_buffer_always_buffered_regardless_of_channel(channel):
    outcome = evaluate_communication_action(BUFFER_MSG, channel, seed=1)
    assert outcome.action == CommunicationAction.BUFFERED.value
    assert outcome.channel_outcome is None


def test_summary_clear_is_attempted():
    outcome = evaluate_communication_action(SUMMARY_MSG, CLEAR, seed=1)
    assert outcome.action in (CommunicationAction.ATTEMPTED.value, CommunicationAction.DEFERRED.value)
    # CLEAR has availability=1.0, so a SUMMARY message must be attempted, never deferred.
    assert outcome.action == CommunicationAction.ATTEMPTED.value
    assert outcome.channel_outcome is not None


def test_transmit_clear_is_attempted():
    outcome = evaluate_communication_action(TRANSMIT_MSG, CLEAR, seed=1)
    assert outcome.action == CommunicationAction.ATTEMPTED.value
    assert outcome.channel_outcome["attempted"] is True


def test_transmit_degraded_is_attempted_and_reports_real_outcome():
    outcome = evaluate_communication_action(TRANSMIT_MSG, DEGRADED, seed=5)
    assert outcome.action == CommunicationAction.ATTEMPTED.value
    assert outcome.channel_outcome["outcome"] in (
        DeliveryOutcome.DELIVERED.value,
        DeliveryOutcome.LOST.value,
        DeliveryOutcome.DELAYED.value,
    )


def test_transmit_unavailable_is_deferred_not_falsely_delivered():
    outcome = evaluate_communication_action(TRANSMIT_MSG, UNAVAILABLE, seed=1)
    assert outcome.action == CommunicationAction.DEFERRED.value
    assert outcome.channel_outcome["outcome"] == DeliveryOutcome.NOT_ATTEMPTED.value
    assert outcome.channel_outcome["attempted"] is False


def test_summary_unavailable_is_deferred():
    outcome = evaluate_communication_action(SUMMARY_MSG, UNAVAILABLE, seed=1)
    assert outcome.action == CommunicationAction.DEFERRED.value


def test_observation_never_disappears_high_value_unavailable():
    """A TRANSMIT-worthy (high VoI) observation must be represented as
    deferred/buffered when the channel is unavailable, never silently lost."""
    outcome = evaluate_communication_action(TRANSMIT_MSG, UNAVAILABLE, seed=1)
    assert outcome.action != CommunicationAction.NOT_SENT.value
    assert outcome.observation_id == TRANSMIT_MSG.observation_id


def test_attempt_buffered_requires_buffered_message_type():
    with pytest.raises(ValueError):
        attempt_buffered(TRANSMIT_MSG, CLEAR, seed=1)


def test_attempt_buffered_retries_a_buffered_message_on_clear_channel():
    outcome = attempt_buffered(BUFFER_MSG, CLEAR, seed=1)
    assert outcome.action == CommunicationAction.ATTEMPTED.value
    assert outcome.message_type == MessageType.BUFFERED.value


def test_attempt_buffered_stays_deferred_on_unavailable_channel():
    outcome = attempt_buffered(BUFFER_MSG, UNAVAILABLE, seed=1)
    assert outcome.action == CommunicationAction.DEFERRED.value


def test_decision_and_message_type_preserved_in_outcome():
    outcome = evaluate_communication_action(TRANSMIT_MSG, CLEAR, seed=1)
    assert outcome.decision == TRANSMIT_MSG.decision
    assert outcome.message_type == TRANSMIT_MSG.message_type
