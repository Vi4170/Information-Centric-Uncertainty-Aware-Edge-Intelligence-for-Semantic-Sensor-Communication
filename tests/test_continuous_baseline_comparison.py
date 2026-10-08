"""Tests for the Task 47 VoI-aware vs. continuous-transmission comparison."""

import pandas as pd
import pytest

from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE
from src.multimodal_pipeline.continuous_baseline_comparison import (
    CONTINUOUS_POLICY_LABEL,
    build_comparison_report,
    build_continuous_message,
    run_comparison_experiment,
    run_continuous_observation,
)
from src.multimodal_pipeline.fso_transmission_experiment import run_observation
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


DISCARD_ROW = _row(0.0, 0.0, 0.0, 0.0, 1.0, "d1")
BUFFER_ROW = _row(0.5, 0.5, 0.3, 0.3, 0.5, "b1")
TRANSMIT_ROW = _row(1.0, 1.0, 1.0, 1.0, 0.0, "t1")
UNDEFINED_ROW = _undefined_row("u1")


def test_continuous_message_always_full_payload_never_a_canonical_decision():
    for row in (DISCARD_ROW, BUFFER_ROW, TRANSMIT_ROW, UNDEFINED_ROW):
        msg = build_continuous_message(row, dataset="kaist", experiment_id="cfg")
        assert msg.message_type == "FULL"
        assert msg.decision == CONTINUOUS_POLICY_LABEL
        assert msg.decision not in ("DISCARD", "BUFFER", "SUMMARY", "TRANSMIT")
        assert msg.payload is not None


def test_continuous_observation_sends_even_undefined_relevance_row():
    """The continuous baseline has no VoI filtering, so even a row VoI
    never assigned a decision to must still be attempted."""
    record = run_continuous_observation(UNDEFINED_ROW, CLEAR, seed=1)
    assert record["action"] == "ATTEMPTED"
    assert record["decision"] == CONTINUOUS_POLICY_LABEL


def test_continuous_observation_never_buffers_or_discards():
    for row in (DISCARD_ROW, BUFFER_ROW, TRANSMIT_ROW, UNDEFINED_ROW):
        record = run_continuous_observation(row, CLEAR, seed=1)
        assert record["action"] in ("ATTEMPTED", "DEFERRED")


def test_continuous_observation_deferred_on_unavailable_channel():
    record = run_continuous_observation(TRANSMIT_ROW, UNAVAILABLE, seed=1)
    assert record["action"] == "DEFERRED"
    assert record["outcome"] == "NOT_ATTEMPTED"


def test_same_seed_gives_same_channel_draw_for_both_arms():
    """Verifies the fairness property: VoI-aware TRANSMIT and the
    continuous baseline, given the same row and seed, hit the same
    underlying channel RNG draw (both attempt on CLEAR)."""
    voi_record = run_observation(TRANSMIT_ROW, DEGRADED, seed=7)
    continuous_record = run_continuous_observation(TRANSMIT_ROW, DEGRADED, seed=7)
    # Both are FULL-payload TRANSMIT-equivalent messages on the same seed/channel,
    # so their delivery outcome must match.
    assert voi_record["outcome"] == continuous_record["outcome"]


def test_comparison_report_requires_matching_observation_counts():
    voi_df = pd.DataFrame([run_observation(TRANSMIT_ROW, CLEAR, seed=1)])
    continuous_df = pd.DataFrame(
        [
            run_continuous_observation(TRANSMIT_ROW, CLEAR, seed=1),
            run_continuous_observation(BUFFER_ROW, CLEAR, seed=2),
        ]
    )
    with pytest.raises(AssertionError, match="same observation sequence"):
        build_comparison_report(voi_df, continuous_df, CLEAR, split="test", base_seed=42)


def test_comparison_report_continuous_sends_at_least_as_much_as_voi():
    voi_records = [
        run_observation(DISCARD_ROW, CLEAR, seed=1),
        run_observation(BUFFER_ROW, CLEAR, seed=2),
        run_observation(TRANSMIT_ROW, CLEAR, seed=3),
        run_observation(UNDEFINED_ROW, CLEAR, seed=4),
    ]
    continuous_records = [
        run_continuous_observation(DISCARD_ROW, CLEAR, seed=1),
        run_continuous_observation(BUFFER_ROW, CLEAR, seed=2),
        run_continuous_observation(TRANSMIT_ROW, CLEAR, seed=3),
        run_continuous_observation(UNDEFINED_ROW, CLEAR, seed=4),
    ]
    voi_df, continuous_df = pd.DataFrame(voi_records), pd.DataFrame(continuous_records)
    report, summary_df = build_comparison_report(voi_df, continuous_df, CLEAR, split="test", base_seed=42)
    info = report["configurations"]["cfg"]
    assert info["continuous_baseline"]["messages_sent"] >= info["voi_aware"]["messages_sent"]
    assert info["continuous_baseline"]["bytes_sent"] >= info["voi_aware"]["bytes_sent"]
    assert info["comparison"]["messages_sent_reduction_count"] >= 0
    # No fabricated energy/bandwidth-savings metric is ever reported -- only
    # directly-measured message/byte reduction figures.
    comparison_keys = set(info["comparison"].keys())
    assert not any("energy" in k.lower() or "bandwidth" in k.lower() for k in comparison_keys)


# ---------------------------------------------------------------------------
# Integration: real Task 39 artifact
# ---------------------------------------------------------------------------


def test_real_artifact_comparison_single_config():
    report, summary_df, voi_df, continuous_df = run_comparison_experiment(
        fusion_configs=["vibration_only"], split="test", channel_parameters=CLEAR, base_seed=42
    )
    assert len(voi_df) == len(continuous_df) == 9000
    info = report["configurations"]["vibration_only"]
    assert info["continuous_baseline"]["observations_generated"] == 9000
    # Continuous baseline attempts every observation; VoI-aware only attempts
    # SUMMARY/TRANSMIT-decided ones, so it must never send more.
    assert info["voi_aware"]["messages_sent"] <= info["continuous_baseline"]["messages_sent"]


def test_decision_coverage_reports_rows_without_voi_decision():
    rows = [DISCARD_ROW, BUFFER_ROW, TRANSMIT_ROW, UNDEFINED_ROW]
    voi_df = pd.DataFrame([run_observation(r, CLEAR, seed=i) for i, r in enumerate(rows)])
    continuous_df = pd.DataFrame([run_continuous_observation(r, CLEAR, seed=i) for i, r in enumerate(rows)])
    report, _ = build_comparison_report(voi_df, continuous_df, CLEAR, split="test", base_seed=0)
    cov = report["configurations"]["cfg"]["decision_coverage"]
    assert cov["n_without_voi_decision"] == 1
    assert cov["n_with_voi_decision"] == 3
    assert cov["pct_sent_among_decided"] == round(100.0 * 1 / 3, 4)  # only TRANSMIT_ROW is sent
    assert "EVERY configuration" in report["fairness_caveat"]
