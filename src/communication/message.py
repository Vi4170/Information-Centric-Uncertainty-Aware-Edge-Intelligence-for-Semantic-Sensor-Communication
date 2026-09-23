"""Communication-layer message architecture (Task 43).

Defines the interface between the already-validated edge-intelligence
pipeline (fusion -> prediction -> novelty/uncertainty/relevance/temporal
importance/communication cost -> canonical VoI engine, Tasks 1-42) and the
future communication subsystem (FSO channel simulation, Tasks 44-49).

This module is architecture only:
    - it does NOT modify src/voi, src/novelty, src/uncertainty, src/relevance
    - it does NOT perform any network I/O or channel simulation
    - it does NOT compute a VoI score or a decision -- both are taken as
      already produced by src.voi.voi_engine.VoIEngine and merely packaged

A CommunicationMessage is built from a VoIResult (the canonical engine's
output) plus observation identity/context. What goes into the message body
follows directly from the canonical decision:

    DISCARD  -> MessageType.NONE     payload=None,   not buffered, N/A
    BUFFER   -> MessageType.BUFFERED payload=full,   buffered,     N/A
    SUMMARY  -> MessageType.SUMMARY  payload=compact, not buffered, PENDING
    TRANSMIT -> MessageType.FULL     payload=full,   not buffered, PENDING

"transmission_state" here only ever reaches PENDING or NOT_APPLICABLE --
this module has no notion of a message actually being delivered, lost or
delayed. That comes from the FSO channel stage (Task 44/45), which must
consume a CommunicationMessage and return a separate outcome rather than
mutating this one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from src.voi.decision_policy import DecisionAction
from src.voi.voi_engine import VoIResult

__all__ = [
    "MessageType",
    "BufferState",
    "TransmissionState",
    "CommunicationMessage",
    "build_message",
]


class MessageType(str, Enum):
    """What kind of message body a communication decision produces."""

    NONE = "NONE"
    BUFFERED = "BUFFERED"
    SUMMARY = "SUMMARY"
    FULL = "FULL"


class BufferState(str, Enum):
    """Whether the observation is currently retained for later communication."""

    NOT_BUFFERED = "NOT_BUFFERED"
    BUFFERED = "BUFFERED"


class TransmissionState(str, Enum):
    """Communication-layer readiness state.

    Only NOT_APPLICABLE and PENDING are produced here. Delivery outcomes
    (DELIVERED / LOST / DELAYED) are defined and set by the channel stage,
    never by this module.
    """

    NOT_APPLICABLE = "NOT_APPLICABLE"
    PENDING = "PENDING"


_DECISION_TO_MESSAGE_TYPE = {
    DecisionAction.DISCARD: MessageType.NONE,
    DecisionAction.BUFFER: MessageType.BUFFERED,
    DecisionAction.SUMMARY: MessageType.SUMMARY,
    DecisionAction.TRANSMIT: MessageType.FULL,
}

# Fields kept in a SUMMARY message's compact payload.
_SUMMARY_PAYLOAD_KEYS = ("observation_id", "predicted_condition", "voi_score", "decision")

# Reserved keys in the message's own record; a caller's extra_payload must
# not try to overwrite them (would silently corrupt observation identity).
_RESERVED_PAYLOAD_KEYS = frozenset(
    {
        "observation_id",
        "dataset",
        "experiment_id",
        "sequence_index",
        "predicted_condition",
        "voi_score",
        "decision",
        "novelty",
        "uncertainty",
        "task_relevance",
        "temporal_importance",
        "resource_cost",
        "raw_voi_score",
    }
)


@dataclass(frozen=True)
class CommunicationMessage:
    """A structured, serializable message derived from one scored edge
    observation. Immutable once built.
    """

    observation_id: str
    dataset: str
    experiment_id: str
    sequence_index: Optional[int]
    timestamp: Optional[Any]
    predicted_condition: Optional[str]
    voi_score: float
    decision: str
    message_type: str
    buffer_state: str
    transmission_state: str
    payload: Optional[dict]
    payload_size_bytes: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain-dict representation (all enum members already stored as str)."""
        return asdict(self)

    def to_json(self) -> str:
        """Deterministic JSON serialization (sorted keys, stable field order)."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)


def build_message(
    voi_result: VoIResult,
    *,
    observation_id: str,
    dataset: str,
    experiment_id: str,
    predicted_condition: Optional[str] = None,
    sequence_index: Optional[int] = None,
    extra_payload: Optional[dict] = None,
) -> CommunicationMessage:
    """Build a CommunicationMessage from an already-computed VoIResult.

    Args:
        voi_result: Output of VoIEngine.compute(...) -- the canonical VoI
            score and decision are taken from here verbatim, never
            recomputed.
        observation_id: Stable identifier for the observation (required).
        dataset: Dataset/experiment identifier, e.g. "multimodal_kaist".
        experiment_id: Identifier for the run/config that produced this
            observation, e.g. a fusion_config name or experiment tag.
        predicted_condition: Predicted class/fault-type label, if available.
        sequence_index: Order information (e.g. window_index) for
            reconstructing observation order downstream.
        extra_payload: Additional fields to carry in BUFFER/TRANSMIT
            payloads (e.g. raw feature references). Must not collide with
            the message's own reserved field names.

    Returns:
        CommunicationMessage: immutable message ready for Task 44/45's
        channel stage.

    Raises:
        ValueError: If observation_id is empty, or extra_payload collides
            with a reserved field name.
        TypeError: If voi_result.decision is not a DecisionAction.
    """
    if not observation_id:
        raise ValueError("observation_id is required and must be non-empty")

    decision = voi_result.decision
    if not isinstance(decision, DecisionAction):
        raise TypeError(
            f"voi_result.decision must be a DecisionAction, got {type(decision).__name__}"
        )

    if extra_payload:
        collisions = sorted(set(extra_payload) & _RESERVED_PAYLOAD_KEYS)
        if collisions:
            raise ValueError(f"extra_payload overwrites reserved field(s): {collisions}")

    message_type = _DECISION_TO_MESSAGE_TYPE[decision]

    full_record = {
        "observation_id": observation_id,
        "dataset": dataset,
        "experiment_id": experiment_id,
        "sequence_index": sequence_index,
        "predicted_condition": predicted_condition,
        "voi_score": voi_result.voi_score,
        "decision": decision.value,
        "novelty": voi_result.novelty,
        "uncertainty": voi_result.uncertainty,
        "task_relevance": voi_result.task_relevance,
        "temporal_importance": voi_result.temporal_importance,
        "resource_cost": voi_result.resource_cost,
        "raw_voi_score": voi_result.raw_voi_score,
    }
    if extra_payload:
        full_record.update(extra_payload)

    if message_type == MessageType.NONE:
        payload = None
        buffer_state = BufferState.NOT_BUFFERED
        transmission_state = TransmissionState.NOT_APPLICABLE
    elif message_type == MessageType.BUFFERED:
        payload = dict(full_record)
        buffer_state = BufferState.BUFFERED
        transmission_state = TransmissionState.NOT_APPLICABLE
    elif message_type == MessageType.SUMMARY:
        payload = {k: full_record[k] for k in _SUMMARY_PAYLOAD_KEYS}
        buffer_state = BufferState.NOT_BUFFERED
        transmission_state = TransmissionState.PENDING
    else:  # MessageType.FULL
        payload = dict(full_record)
        buffer_state = BufferState.NOT_BUFFERED
        transmission_state = TransmissionState.PENDING

    payload_size_bytes = (
        0 if payload is None else len(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    )

    return CommunicationMessage(
        observation_id=observation_id,
        dataset=dataset,
        experiment_id=experiment_id,
        sequence_index=sequence_index,
        timestamp=voi_result.timestamp,
        predicted_condition=predicted_condition,
        voi_score=voi_result.voi_score,
        decision=decision.value,
        message_type=message_type.value,
        buffer_state=buffer_state.value,
        transmission_state=transmission_state.value,
        payload=payload,
        payload_size_bytes=payload_size_bytes,
        metadata=dict(voi_result.metadata),
    )
