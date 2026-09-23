"""Channel-aware communication orchestration (Task 45).

Connects the Task 43 communication decision/message layer to the Task 44
FSO channel model. This module decides what the communication subsystem
DOES with a message given the current channel condition -- it never
recomputes the VoI score, never changes the canonical decision, and never
lets channel quality feed back into the information-value model.

Rule enforced here: a message is only ever handed to the channel (Task 44's
`transmit`) when its decision already means "ready to communicate"
(SUMMARY or TRANSMIT). A DISCARD message is never sent, on any channel. A
BUFFER message is always retained -- channel condition never causes it to
be released within a single evaluation step; releasing a buffered message
later is a separate, explicit action (`attempt_buffered`), not something
that happens implicitly just because a channel happened to be queried.

If a SUMMARY/TRANSMIT message reaches an UNAVAILABLE channel, this module
does not report it as delivered and does not let it silently disappear: the
observation is marked DEFERRED (buffered for a later attempt), and the
underlying ChannelOutcome (NOT_ATTEMPTED) is preserved for inspection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from src.communication.fso_channel import ChannelParameters, DeliveryOutcome, transmit
from src.communication.message import CommunicationMessage, MessageType

__all__ = ["CommunicationAction", "CommunicationOutcome", "evaluate_communication_action", "attempt_buffered"]


class CommunicationAction(str, Enum):
    """What the communication subsystem actually did with a message."""

    NOT_SENT = "NOT_SENT"  # DISCARD decision: never sent, on any channel.
    BUFFERED = "BUFFERED"  # BUFFER decision: retained, channel not queried.
    ATTEMPTED = "ATTEMPTED"  # SUMMARY/TRANSMIT handed to an available channel.
    DEFERRED = "DEFERRED"  # SUMMARY/TRANSMIT could not be attempted (channel unavailable this step).


@dataclass(frozen=True)
class CommunicationOutcome:
    """What happened when one message met the current channel condition."""

    observation_id: str
    decision: str
    message_type: str
    action: str
    channel_condition: str
    channel_outcome: Optional[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_communication_action(
    message: CommunicationMessage,
    channel_parameters: ChannelParameters,
    *,
    seed: Optional[int] = None,
) -> CommunicationOutcome:
    """Decide and (if applicable) perform the communication action for one message.

    Args:
        message: A CommunicationMessage from Task 43 (decision/payload already set).
        channel_parameters: The current channel condition's ChannelParameters preset.
        seed: Seed forwarded to `transmit` for reproducibility.

    Returns:
        CommunicationOutcome describing what the subsystem did.
    """
    if message.message_type == MessageType.NONE.value:
        return CommunicationOutcome(
            observation_id=message.observation_id,
            decision=message.decision,
            message_type=message.message_type,
            action=CommunicationAction.NOT_SENT.value,
            channel_condition=channel_parameters.condition.value,
            channel_outcome=None,
        )

    if message.message_type == MessageType.BUFFERED.value:
        return CommunicationOutcome(
            observation_id=message.observation_id,
            decision=message.decision,
            message_type=message.message_type,
            action=CommunicationAction.BUFFERED.value,
            channel_condition=channel_parameters.condition.value,
            channel_outcome=None,
        )

    # SUMMARY or FULL: ready to communicate, so actually query the channel.
    channel_outcome = transmit(message, channel_parameters, seed=seed)

    if channel_outcome.outcome == DeliveryOutcome.NOT_ATTEMPTED.value:
        # Channel could not be used this step. Do not report success and do
        # not drop the observation -- defer it (equivalent to buffering) so
        # a later attempt is possible.
        action = CommunicationAction.DEFERRED
    else:
        action = CommunicationAction.ATTEMPTED

    return CommunicationOutcome(
        observation_id=message.observation_id,
        decision=message.decision,
        message_type=message.message_type,
        action=action.value,
        channel_condition=channel_parameters.condition.value,
        channel_outcome=channel_outcome.to_dict(),
    )


def attempt_buffered(
    message: CommunicationMessage,
    channel_parameters: ChannelParameters,
    *,
    seed: Optional[int] = None,
) -> CommunicationOutcome:
    """Explicitly retry a previously BUFFERED (or DEFERRED) message against
    a channel, e.g. once conditions are believed to have improved.

    This does not change the message's original decision -- it is a
    separate, explicit release action, never an implicit side effect of
    evaluating a channel condition.

    Args:
        message: A CommunicationMessage whose message_type is BUFFERED
            (decision == BUFFER). Its payload (the retained full record) is
            what gets attempted.
        channel_parameters: The channel condition to attempt against.
        seed: Seed forwarded to `transmit`.

    Returns:
        CommunicationOutcome, using ATTEMPTED/DEFERRED semantics identical
        to a SUMMARY/TRANSMIT message reaching the channel.

    Raises:
        ValueError: If message.message_type is not BUFFERED -- only a
            buffered message can be explicitly released this way.
    """
    if message.message_type != MessageType.BUFFERED.value:
        raise ValueError(
            f"attempt_buffered requires a BUFFERED message, got message_type={message.message_type!r}"
        )

    channel_outcome = transmit(message, channel_parameters, seed=seed)

    if channel_outcome.outcome == DeliveryOutcome.NOT_ATTEMPTED.value:
        action = CommunicationAction.DEFERRED
    else:
        action = CommunicationAction.ATTEMPTED

    return CommunicationOutcome(
        observation_id=message.observation_id,
        decision=message.decision,
        message_type=message.message_type,
        action=action.value,
        channel_condition=channel_parameters.condition.value,
        channel_outcome=channel_outcome.to_dict(),
    )
