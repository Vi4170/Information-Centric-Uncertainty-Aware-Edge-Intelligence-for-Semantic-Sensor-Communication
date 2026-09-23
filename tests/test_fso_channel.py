"""Tests for the Task 44 simulated FSO channel model.

All values here are simulation assumptions (see fso_channel.py module
docstring), not measured FSO characteristics.
"""

import pytest

from src.communication.fso_channel import (
    CLEAR,
    DEGRADED,
    UNAVAILABLE,
    ChannelParameters,
    DeliveryOutcome,
    transmit,
)
from src.communication.message import build_message
from src.voi.voi_engine import VoIEngine

engine = VoIEngine()

TRANSMIT_RESULT = engine.compute(1.0, 1.0, 1.0, 1.0, 0.0)  # -> TRANSMIT decision
DISCARD_RESULT = engine.compute(0.0, 0.0, 0.0, 0.0, 1.0)  # -> DISCARD decision

FULL_MESSAGE = build_message(
    TRANSMIT_RESULT, observation_id="obs-1", dataset="kaist", experiment_id="vibration_only"
)
DISCARD_MESSAGE = build_message(
    DISCARD_RESULT, observation_id="obs-2", dataset="kaist", experiment_id="vibration_only"
)


def test_discard_message_never_attempted_on_any_channel():
    for params in (CLEAR, DEGRADED, UNAVAILABLE):
        outcome = transmit(DISCARD_MESSAGE, params, seed=1)
        assert outcome.attempted is False
        assert outcome.outcome == DeliveryOutcome.NOT_ATTEMPTED.value


def test_unavailable_channel_never_attempts_even_with_payload():
    for seed in range(10):
        outcome = transmit(FULL_MESSAGE, UNAVAILABLE, seed=seed)
        assert outcome.attempted is False
        assert outcome.outcome == DeliveryOutcome.NOT_ATTEMPTED.value
        assert outcome.delay_s is None


def test_clear_channel_mostly_delivers_over_many_seeds():
    outcomes = [transmit(FULL_MESSAGE, CLEAR, seed=s).outcome for s in range(200)]
    delivered_fraction = outcomes.count(DeliveryOutcome.DELIVERED.value) / len(outcomes)
    # delivery_probability=0.98, availability=1.0 -> should deliver most of the time.
    assert delivered_fraction > 0.85


def test_degraded_channel_has_meaningfully_lower_delivery_than_clear():
    clear_delivered = sum(
        transmit(FULL_MESSAGE, CLEAR, seed=s).outcome == DeliveryOutcome.DELIVERED.value
        for s in range(200)
    )
    degraded_delivered = sum(
        transmit(FULL_MESSAGE, DEGRADED, seed=s).outcome == DeliveryOutcome.DELIVERED.value
        for s in range(200)
    )
    assert degraded_delivered < clear_delivered


def test_deterministic_given_same_seed():
    a = transmit(FULL_MESSAGE, DEGRADED, seed=123)
    b = transmit(FULL_MESSAGE, DEGRADED, seed=123)
    assert a == b


def test_different_seeds_can_differ():
    results = {transmit(FULL_MESSAGE, DEGRADED, seed=s).outcome for s in range(50)}
    # Over 50 seeds on a genuinely random-ish channel, expect more than one outcome type.
    assert len(results) > 1


def test_delivered_or_delayed_outcome_has_non_negative_delay():
    for s in range(100):
        outcome = transmit(FULL_MESSAGE, DEGRADED, seed=s)
        if outcome.outcome in (DeliveryOutcome.DELIVERED.value, DeliveryOutcome.DELAYED.value):
            assert outcome.delay_s is not None
            assert outcome.delay_s >= 0.0
        else:
            assert outcome.delay_s is None


def test_message_not_mutated_by_transmit():
    before = FULL_MESSAGE.to_dict()
    transmit(FULL_MESSAGE, DEGRADED, seed=7)
    after = FULL_MESSAGE.to_dict()
    assert before == after


def test_invalid_parameters_type_raises():
    with pytest.raises(TypeError):
        transmit(FULL_MESSAGE, {"not": "a ChannelParameters"}, seed=1)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("availability", 1.5),
        ("availability", -0.1),
        ("delivery_probability", 2.0),
        ("delayed_probability", -1.0),
        ("attenuation_db", -1.0),
        ("base_delay_s", -0.5),
        ("delay_jitter_s", -0.5),
    ],
)
def test_invalid_channel_parameter_values_raise(field, bad_value):
    kwargs = dict(
        condition=CLEAR.condition,
        availability=CLEAR.availability,
        delivery_probability=CLEAR.delivery_probability,
        attenuation_db=CLEAR.attenuation_db,
        base_delay_s=CLEAR.base_delay_s,
        delay_jitter_s=CLEAR.delay_jitter_s,
        delayed_probability=CLEAR.delayed_probability,
    )
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        ChannelParameters(**kwargs)


def test_outcome_observation_id_matches_message():
    outcome = transmit(FULL_MESSAGE, CLEAR, seed=1)
    assert outcome.observation_id == FULL_MESSAGE.observation_id


def test_outcome_records_condition_and_seed():
    outcome = transmit(FULL_MESSAGE, DEGRADED, seed=99)
    assert outcome.condition == "DEGRADED"
    assert outcome.seed == 99
