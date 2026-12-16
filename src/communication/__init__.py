"""Communication module: cost baseline + communication-layer architecture."""

from src.communication.cost import compute_communication_cost
from src.communication.message import (
    BufferState,
    CommunicationMessage,
    MessageType,
    TransmissionState,
    build_message,
)
from src.communication.fso_channel import (
    CLEAR,
    DEGRADED,
    UNAVAILABLE,
    ChannelCondition,
    ChannelOutcome,
    ChannelParameters,
    DeliveryOutcome,
    PRESETS,
    transmit,
)
from src.communication.channel_aware import (
    CommunicationAction,
    CommunicationOutcome,
    attempt_buffered,
    evaluate_communication_action,
)
from src.communication.message_queue import (
    BufferPolicy,
    EnqueueStatus,
    MessageQueue,
    MessageState,
    OverflowPolicy,
    QueuedMessage,
    RetryPolicy,
    message_id,
)

__all__ = [
    "compute_communication_cost",
    "BufferState",
    "CommunicationMessage",
    "MessageType",
    "TransmissionState",
    "build_message",
    "CLEAR",
    "DEGRADED",
    "UNAVAILABLE",
    "PRESETS",
    "ChannelCondition",
    "ChannelOutcome",
    "ChannelParameters",
    "DeliveryOutcome",
    "transmit",
    "CommunicationAction",
    "CommunicationOutcome",
    "attempt_buffered",
    "evaluate_communication_action",
    "BufferPolicy",
    "EnqueueStatus",
    "MessageQueue",
    "MessageState",
    "OverflowPolicy",
    "QueuedMessage",
    "RetryPolicy",
    "message_id",
]
