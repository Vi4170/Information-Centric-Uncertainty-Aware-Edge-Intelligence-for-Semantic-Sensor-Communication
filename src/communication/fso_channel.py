"""Simulated free-space-optical (FSO) channel model (Task 44).

This is a CHANNEL SIMULATION, not a measured or hardware-validated FSO
link. No real FSO hardware, atmospheric attenuation data, or packet-loss
measurement exists in this project -- see docs/architecture_audit.md and
docs/project_status.md, where the FSO channel model is listed as
unimplemented future work prior to this task.

Consumes a CommunicationMessage (Task 43) and a ChannelParameters preset,
and returns a ChannelOutcome describing whether/how the message would be
delivered. Never mutates the input message, never touches src/voi,
src/novelty, src/uncertainty, or src/relevance, and never alters the VoI
score or decision that produced the message.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from src.communication.message import CommunicationMessage

__all__ = [
    "ChannelCondition",
    "DeliveryOutcome",
    "ChannelParameters",
    "ChannelOutcome",
    "CLEAR",
    "DEGRADED",
    "UNAVAILABLE",
    "PRESETS",
    "transmit",
]


class ChannelCondition(str, Enum):
    """The three channel conditions Task 44 is required to support."""

    CLEAR = "CLEAR"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class DeliveryOutcome(str, Enum):
    """What happened to one transmission attempt."""

    DELIVERED = "DELIVERED"
    LOST = "LOST"
    DELAYED = "DELAYED"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"  # channel unavailable, or nothing to send


# ---------------------------------------------------------------------------
# SIMULATION PARAMETERS
#
# The numbers below are NOT measured FSO hardware characteristics -- no
# real or simulated optical link has been calibrated for this project. They
# are illustrative assumptions chosen only to give CLEAR/DEGRADED/UNAVAILABLE
# distinct, reproducible behaviour for the Task 44-49 experiments. Treat any
# figure derived from them downstream as a SIMULATION RESULT, never as a
# measured FSO characteristic.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelParameters:
    """Deterministic-given-seed parameters for one channel condition.

    Attributes:
        condition: Which named condition this preset represents.
        availability: P(channel usable at all) in [0, 1]. 0 means every
            attempt is NOT_ATTEMPTED regardless of the other parameters.
        delivery_probability: P(delivered | channel available and attempted)
            in [0, 1].
        attenuation_db: SIMULATION-assumption optical attenuation, informational
            only -- not used to derive delivery_probability automatically, to
            avoid implying a calibrated attenuation->loss curve that doesn't
            exist. Must be >= 0.
        base_delay_s: Nominal one-way delay assigned to a DELIVERED or
            DELAYED outcome. Must be >= 0.
        delay_jitter_s: Extra random delay (uniform, added to base_delay_s)
            assigned only to a DELAYED outcome, modelling turbulence-like
            variability. Must be >= 0.
        delayed_probability: P(delayed | delivered-would-otherwise-succeed)
            in [0, 1].
    """

    condition: ChannelCondition
    availability: float
    delivery_probability: float
    attenuation_db: float
    base_delay_s: float
    delay_jitter_s: float
    delayed_probability: float

    def __post_init__(self):
        for name in ("availability", "delivery_probability", "delayed_probability"):
            value = getattr(self, name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        for name in ("attenuation_db", "base_delay_s", "delay_jitter_s"):
            value = getattr(self, name)
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")


# Named simulation presets for the three required conditions.
CLEAR = ChannelParameters(
    condition=ChannelCondition.CLEAR,
    availability=1.0,
    delivery_probability=0.98,
    attenuation_db=3.0,
    base_delay_s=0.001,
    delay_jitter_s=0.001,
    delayed_probability=0.02,
)
DEGRADED = ChannelParameters(
    condition=ChannelCondition.DEGRADED,
    availability=0.7,
    delivery_probability=0.6,
    attenuation_db=15.0,
    base_delay_s=0.005,
    delay_jitter_s=0.02,
    delayed_probability=0.25,
)
UNAVAILABLE = ChannelParameters(
    condition=ChannelCondition.UNAVAILABLE,
    availability=0.0,
    delivery_probability=0.0,
    attenuation_db=60.0,
    base_delay_s=0.0,
    delay_jitter_s=0.0,
    delayed_probability=0.0,
)

PRESETS = {
    ChannelCondition.CLEAR: CLEAR,
    ChannelCondition.DEGRADED: DEGRADED,
    ChannelCondition.UNAVAILABLE: UNAVAILABLE,
}


@dataclass(frozen=True)
class ChannelOutcome:
    """Result of one simulated transmission attempt. Immutable."""

    observation_id: str
    condition: str
    outcome: str
    attempted: bool
    delay_s: Optional[float]
    attenuation_db: float
    seed: Optional[int]

    def to_dict(self) -> dict:
        return asdict(self)


def transmit(
    message: CommunicationMessage,
    parameters: ChannelParameters,
    *,
    seed: Optional[int] = None,
) -> ChannelOutcome:
    """Simulate sending one CommunicationMessage over an FSO channel.

    Deterministic for a given (message payload presence, parameters, seed)
    -- the same seed always produces the same outcome. Does not mutate
    `message`; reads only its observation_id and whether it has a payload.

    A message with no payload (MessageType.NONE, i.e. a DISCARD decision)
    has nothing to transmit, so it is always NOT_ATTEMPTED regardless of
    channel condition -- there was never a communication attempt for it in
    the first place. Whether a BUFFERED message should be attempted now or
    held back is a communication-subsystem decision (Task 45), not this
    channel model's concern.

    Args:
        message: The message to attempt to send.
        parameters: A ChannelParameters preset (CLEAR/DEGRADED/UNAVAILABLE,
            or a custom instance).
        seed: Seed for this attempt's local RNG. None uses unseeded
            (non-reproducible) randomness.

    Returns:
        ChannelOutcome describing what happened.

    Raises:
        TypeError: If parameters is not a ChannelParameters instance.
    """
    if not isinstance(parameters, ChannelParameters):
        raise TypeError(
            f"parameters must be a ChannelParameters instance, got {type(parameters).__name__}"
        )

    if message.payload is None:
        return ChannelOutcome(
            observation_id=message.observation_id,
            condition=parameters.condition.value,
            outcome=DeliveryOutcome.NOT_ATTEMPTED.value,
            attempted=False,
            delay_s=None,
            attenuation_db=parameters.attenuation_db,
            seed=seed,
        )

    rng = random.Random(seed)  # local instance: never touches global random state

    if rng.random() >= parameters.availability:
        return ChannelOutcome(
            observation_id=message.observation_id,
            condition=parameters.condition.value,
            outcome=DeliveryOutcome.NOT_ATTEMPTED.value,
            attempted=False,
            delay_s=None,
            attenuation_db=parameters.attenuation_db,
            seed=seed,
        )

    if rng.random() >= parameters.delivery_probability:
        return ChannelOutcome(
            observation_id=message.observation_id,
            condition=parameters.condition.value,
            outcome=DeliveryOutcome.LOST.value,
            attempted=True,
            delay_s=None,
            attenuation_db=parameters.attenuation_db,
            seed=seed,
        )

    if rng.random() < parameters.delayed_probability:
        delay = parameters.base_delay_s + rng.random() * parameters.delay_jitter_s
        return ChannelOutcome(
            observation_id=message.observation_id,
            condition=parameters.condition.value,
            outcome=DeliveryOutcome.DELAYED.value,
            attempted=True,
            delay_s=delay,
            attenuation_db=parameters.attenuation_db,
            seed=seed,
        )

    return ChannelOutcome(
        observation_id=message.observation_id,
        condition=parameters.condition.value,
        outcome=DeliveryOutcome.DELIVERED.value,
        attempted=True,
        delay_s=parameters.base_delay_s,
        attenuation_db=parameters.attenuation_db,
        seed=seed,
    )
