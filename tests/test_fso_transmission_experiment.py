"""Tests for the Task 46 FSO transmission experiment.

Unit tests use synthetic-but-real rows (VoIResult produced by the actual,
unmodified VoIEngine) so decision buckets are exercised deterministically.
One integration test runs the real Task 39 artifact end-to-end on a single
fusion configuration to confirm the whole pipeline works on genuine data.
"""

import pandas as pd
import pytest

from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE
from src.multimodal_pipeline.fso_transmission_experiment import (
    NO_VOI_DECISION_ACTION,
    build_experiment_report,
    run_fso_transmission_experiment,
    run_observation,
    verify_accounting_consistency,
)
from src.multimodal_pipeline.voi_integration import UNDEFINED_RELEVANCE_DECISION
from src.voi.voi_engine import VoIEngine

engine = VoIEngine()


def _row(novelty, uncertainty, task_relevance, temporal_importance, resource_cost, obs_id, fusion_config="cfg", split="test"):
    result = engine.compute(novelty, uncertainty, task_relevance, temporal_importance, resource_cost)
    return pd.Series(
        {
            "observation_id": obs_id,
            "fusion_config": fusion_config,
            "split": split,
            "predicted_fault_type": "Normal",
            "novelty": result.novelty,
            "uncertainty": result.uncertainty,
            "task_relevance": result.task_relevance,
            "temporal_importance": result.temporal_importance,
            "resource_cost": result.resource_cost,
            "raw_voi_score": result.raw_voi_score,
            "voi_score": result.voi_score,
            "decision": result.decision.value,
        }
    )


def _undefined_row(obs_id, fusion_config="cfg", split="test"):
    return pd.Series(
        {
            "observation_id": obs_id,
            "fusion_config": fusion_config,
            "split": split,
            "predicted_fault_type": "Misalignment",
            "novelty": float("nan"),
            "uncertainty": float("nan"),
            "task_relevance": float("nan"),
            "temporal_importance": float("nan"),
            "resource_cost": float("nan"),
            "raw_voi_score": float("nan"),
            "voi_score": float("nan"),
            "decision": UNDEFINED_RELEVANCE_DECISION,
        }
    )


TRANSMIT_ROW = _row(1.0, 1.0, 1.0, 1.0, 0.0, "t1")
DISCARD_ROW = _row(0.0, 0.0, 0.0, 0.0, 1.0, "d1")
BUFFER_ROW = _row(0.5, 0.5, 0.3, 0.3, 0.5, "b1")
UNDEFINED_ROW = _undefined_row("u1")


def test_undefined_relevance_row_never_reaches_channel():
    record = run_observation(UNDEFINED_ROW, CLEAR, seed=1)
    assert record["action"] == NO_VOI_DECISION_ACTION
    assert record["decision"] == UNDEFINED_RELEVANCE_DECISION
    assert record["outcome"] is None
    assert record["attempted"] is False
    assert record["payload_size_bytes"] == 0


def test_discard_row_never_attempted():
    record = run_observation(DISCARD_ROW, CLEAR, seed=1)
    assert record["action"] == "NOT_SENT"
    assert record["outcome"] is None


def test_buffer_row_never_attempted_on_any_channel():
    for channel in (CLEAR, DEGRADED, UNAVAILABLE):
        record = run_observation(BUFFER_ROW, channel, seed=1)
        assert record["action"] == "BUFFERED"
        assert record["outcome"] is None


def test_transmit_row_attempted_on_clear_channel():
    record = run_observation(TRANSMIT_ROW, CLEAR, seed=1)
    assert record["action"] == "ATTEMPTED"
    assert record["outcome"] in ("DELIVERED", "LOST", "DELAYED")
    assert record["attempted"] is True


def test_transmit_row_deferred_on_unavailable_channel():
    record = run_observation(TRANSMIT_ROW, UNAVAILABLE, seed=1)
    assert record["action"] == "DEFERRED"
    assert record["outcome"] == "NOT_ATTEMPTED"


def test_observation_id_and_fusion_config_preserved():
    record = run_observation(TRANSMIT_ROW, CLEAR, seed=1)
    assert record["observation_id"] == "t1"
    assert record["fusion_config"] == "cfg"


def test_deterministic_given_same_seed():
    a = run_observation(TRANSMIT_ROW, DEGRADED, seed=42)
    b = run_observation(TRANSMIT_ROW, DEGRADED, seed=42)
    assert a == b


# ---------------------------------------------------------------------------
# Accounting consistency guard
# ---------------------------------------------------------------------------


def _valid_results_df():
    rows = [
        run_observation(TRANSMIT_ROW, CLEAR, seed=1),
        run_observation(DISCARD_ROW, CLEAR, seed=2),
        run_observation(BUFFER_ROW, CLEAR, seed=3),
        run_observation(UNDEFINED_ROW, CLEAR, seed=4),
    ]
    return pd.DataFrame(rows)


def test_valid_results_pass_accounting_check():
    verify_accounting_consistency(_valid_results_df())  # must not raise


def test_duplicate_observation_id_within_same_fusion_config_raises():
    df = pd.concat([_valid_results_df(), _valid_results_df()], ignore_index=True)
    with pytest.raises(AssertionError, match="Duplicate"):
        verify_accounting_consistency(df)


def test_same_observation_id_across_different_fusion_configs_is_allowed():
    """The same physical window legitimately appears once per fusion
    configuration (Task 39/40's own table structure) -- not a duplicate."""
    df = pd.concat(
        [
            pd.DataFrame([run_observation(TRANSMIT_ROW, CLEAR, seed=1)]),
            pd.DataFrame([run_observation(_row(1.0, 1.0, 1.0, 1.0, 0.0, "t1", fusion_config="cfg2"), CLEAR, seed=1)]),
        ],
        ignore_index=True,
    )
    verify_accounting_consistency(df)  # must not raise


def test_outcome_without_attempted_flag_raises():
    df = _valid_results_df()
    df.loc[df["outcome"] == "DELIVERED", "attempted"] = False
    with pytest.raises(AssertionError, match="accounting mismatch"):
        verify_accounting_consistency(df)


def test_not_sent_row_with_outcome_raises():
    df = _valid_results_df()
    df.loc[df["action"] == "NOT_SENT", "outcome"] = "DELIVERED"
    df.loc[df["action"] == "NOT_SENT", "attempted"] = True
    with pytest.raises(AssertionError):
        verify_accounting_consistency(df)


def test_build_experiment_report_totals_match_row_counts():
    df = _valid_results_df()
    report = build_experiment_report(df, CLEAR, split="test", base_seed=42)
    total_n = sum(cfg["n_observations_considered"] for cfg in report["configurations"].values())
    assert total_n == len(df)
    assert report["channel_condition"] == "CLEAR"
    assert report["channel_parameters"]["condition"] == "CLEAR"


# ---------------------------------------------------------------------------
# Integration: real Task 39 artifact
# ---------------------------------------------------------------------------


def test_real_artifact_end_to_end_single_config():
    report, results_df = run_fso_transmission_experiment(
        fusion_configs=["vibration_only"], split="test", channel_parameters=CLEAR, base_seed=42
    )
    assert len(results_df) > 0
    verify_accounting_consistency(results_df)  # already run inside build_experiment_report; re-check explicitly
    info = report["configurations"]["vibration_only"]
    # accounting: attempts must be <= observations considered, delivered+lost+delayed == attempts
    assert info["n_transmission_attempts"] <= info["n_observations_considered"]
    assert info["n_delivered"] + info["n_lost"] + info["n_delayed"] == info["n_transmission_attempts"]
    assert info["received_message_bytes"] <= info["total_message_bytes"]
    # Single fusion_config in this slice, so observation_id alone must be unique here.
    assert not results_df["observation_id"].duplicated().any()


def test_real_artifact_reproducible_across_runs():
    _, df_a = run_fso_transmission_experiment(fusion_configs=["vibration_only"], split="test", base_seed=42)
    _, df_b = run_fso_transmission_experiment(fusion_configs=["vibration_only"], split="test", base_seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)
