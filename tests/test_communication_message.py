"""Tests for the Task 43 communication-layer message architecture.

Uses the real VoIEngine (default weights/thresholds, unmodified) to produce
VoIResult objects, then checks that build_message packages them correctly.
Never recomputes or overrides the canonical VoI score/decision.
"""

import json

import pytest

from src.communication.message import (
    BufferState,
    MessageType,
    TransmissionState,
    build_message,
)
from src.voi.decision_policy import DecisionAction
from src.voi.voi_engine import VoIEngine

engine = VoIEngine()  # default weights (0.30/0.05/0.35/0.20/0.10) and thresholds


def _result_for(novelty, uncertainty, task_relevance, temporal_importance, resource_cost, timestamp=None):
    return engine.compute(
        novelty=novelty,
        uncertainty=uncertainty,
        task_relevance=task_relevance,
        temporal_importance=temporal_importance,
        resource_cost=resource_cost,
        timestamp=timestamp,
    )


# Inputs chosen so raw_voi_score lands solidly in each threshold bucket
# under the real (unmodified) default weights/thresholds.
DISCARD_RESULT = _result_for(0.0, 0.0, 0.0, 0.0, 1.0)   # -> near 0
BUFFER_RESULT = _result_for(0.5, 0.5, 0.3, 0.3, 0.5)    # -> ~0.3x
SUMMARY_RESULT = _result_for(0.8, 0.8, 0.7, 0.7, 0.3)   # -> ~0.6x
TRANSMIT_RESULT = _result_for(1.0, 1.0, 1.0, 1.0, 0.0)  # -> 1.0


def test_decision_buckets_are_sane_precondition():
    """Sanity-check the fixtures actually exercise all four decisions."""
    assert DISCARD_RESULT.decision == DecisionAction.DISCARD
    assert BUFFER_RESULT.decision == DecisionAction.BUFFER
    assert SUMMARY_RESULT.decision == DecisionAction.SUMMARY
    assert TRANSMIT_RESULT.decision == DecisionAction.TRANSMIT


def test_discard_produces_empty_payload_and_not_applicable_state():
    msg = build_message(
        DISCARD_RESULT, observation_id="obs-1", dataset="kaist", experiment_id="vibration_only"
    )
    assert msg.message_type == MessageType.NONE.value
    assert msg.payload is None
    assert msg.payload_size_bytes == 0
    assert msg.buffer_state == BufferState.NOT_BUFFERED.value
    assert msg.transmission_state == TransmissionState.NOT_APPLICABLE.value


def test_buffer_retains_full_payload_and_marks_buffered():
    msg = build_message(
        BUFFER_RESULT, observation_id="obs-2", dataset="kaist", experiment_id="vibration_only"
    )
    assert msg.message_type == MessageType.BUFFERED.value
    assert msg.buffer_state == BufferState.BUFFERED.value
    assert msg.transmission_state == TransmissionState.NOT_APPLICABLE.value
    assert msg.payload is not None
    assert msg.payload["novelty"] == BUFFER_RESULT.novelty
    assert msg.payload_size_bytes > 0


def test_summary_payload_is_compact_subset():
    msg = build_message(
        SUMMARY_RESULT,
        observation_id="obs-3",
        dataset="kaist",
        experiment_id="vibration_only",
        predicted_condition="Normal",
    )
    assert msg.message_type == MessageType.SUMMARY.value
    assert msg.transmission_state == TransmissionState.PENDING.value
    assert set(msg.payload.keys()) == {"observation_id", "predicted_condition", "voi_score", "decision"}
    # Factor scores are NOT in a summary payload -- that's what makes it compact.
    assert "novelty" not in msg.payload


def test_transmit_payload_carries_all_factor_scores():
    msg = build_message(
        TRANSMIT_RESULT, observation_id="obs-4", dataset="kaist", experiment_id="vibration_only"
    )
    assert msg.message_type == MessageType.FULL.value
    assert msg.transmission_state == TransmissionState.PENDING.value
    for key in ("novelty", "uncertainty", "task_relevance", "temporal_importance", "resource_cost"):
        assert msg.payload[key] == getattr(TRANSMIT_RESULT, key)


def test_observation_id_preserved():
    msg = build_message(
        TRANSMIT_RESULT, observation_id="unique-obs-id-42", dataset="kaist", experiment_id="cfg"
    )
    assert msg.observation_id == "unique-obs-id-42"
    assert msg.payload["observation_id"] == "unique-obs-id-42"


def test_decision_preserved_from_canonical_voi_result():
    for result in (DISCARD_RESULT, BUFFER_RESULT, SUMMARY_RESULT, TRANSMIT_RESULT):
        msg = build_message(result, observation_id="x", dataset="kaist", experiment_id="cfg")
        assert msg.decision == result.decision.value
        assert msg.voi_score == result.voi_score


def test_metadata_preserved_from_voi_result():
    msg = build_message(TRANSMIT_RESULT, observation_id="x", dataset="kaist", experiment_id="cfg")
    assert msg.metadata == TRANSMIT_RESULT.metadata
    assert "weights" in msg.metadata
    assert "thresholds" in msg.metadata


def test_extra_payload_merged_for_buffer_and_transmit():
    msg = build_message(
        TRANSMIT_RESULT,
        observation_id="x",
        dataset="kaist",
        experiment_id="cfg",
        extra_payload={"fusion_config": "vibration_current"},
    )
    assert msg.payload["fusion_config"] == "vibration_current"


def test_extra_payload_reserved_key_collision_raises():
    with pytest.raises(ValueError, match="reserved"):
        build_message(
            TRANSMIT_RESULT,
            observation_id="x",
            dataset="kaist",
            experiment_id="cfg",
            extra_payload={"novelty": 999},
        )


def test_extra_payload_does_not_mutate_caller_dict():
    caller_dict = {"note": "raw"}
    build_message(
        TRANSMIT_RESULT, observation_id="x", dataset="kaist", experiment_id="cfg", extra_payload=caller_dict
    )
    assert caller_dict == {"note": "raw"}  # unchanged


def test_missing_observation_id_raises():
    with pytest.raises(ValueError):
        build_message(TRANSMIT_RESULT, observation_id="", dataset="kaist", experiment_id="cfg")


def test_message_is_immutable():
    msg = build_message(TRANSMIT_RESULT, observation_id="x", dataset="kaist", experiment_id="cfg")
    with pytest.raises(Exception):
        msg.decision = "TAMPERED"


def test_deterministic_serialization():
    msg_a = build_message(TRANSMIT_RESULT, observation_id="x", dataset="kaist", experiment_id="cfg")
    msg_b = build_message(TRANSMIT_RESULT, observation_id="x", dataset="kaist", experiment_id="cfg")
    assert msg_a.to_json() == msg_b.to_json()
    # Round-trips through json cleanly and matches to_dict.
    assert json.loads(msg_a.to_json())["observation_id"] == "x"
    assert json.loads(msg_a.to_json()) == json.loads(json.dumps(msg_a.to_dict(), sort_keys=True, default=str))


def test_all_four_decisions_produce_distinct_message_types():
    types = {
        build_message(r, observation_id="x", dataset="kaist", experiment_id="cfg").message_type
        for r in (DISCARD_RESULT, BUFFER_RESULT, SUMMARY_RESULT, TRANSMIT_RESULT)
    }
    assert types == {MessageType.NONE.value, MessageType.BUFFERED.value, MessageType.SUMMARY.value, MessageType.FULL.value}
