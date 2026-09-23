"""Communication module: cost baseline + communication-layer architecture."""

from src.communication.cost import compute_communication_cost
from src.communication.message import (
    BufferState,
    CommunicationMessage,
    MessageType,
    TransmissionState,
    build_message,
)

__all__ = [
    "compute_communication_cost",
    "BufferState",
    "CommunicationMessage",
    "MessageType",
    "TransmissionState",
    "build_message",
]
