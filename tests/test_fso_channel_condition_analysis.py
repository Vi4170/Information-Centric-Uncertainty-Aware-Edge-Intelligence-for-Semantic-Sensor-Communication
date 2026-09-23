"""Tests for the Task 48 FSO channel-condition analysis."""

import pandas as pd
import pytest

from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE
from src.multimodal_pipeline.fso_channel_condition_analysis import (
    run_channel_condition_analysis,
    run_condition,
    voi_band,
)
from src.voi.decision_policy import PolicyThresholds
from src.voi.voi_engine import VoIEngine

engine = VoIEngine()
THRESHOLDS = PolicyThresholds()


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


LOW_ROW = _row(0.0, 0.0, 0.0, 0.0, 1.0, "low1")  # -> DISCARD
HIGH_ROW = _row(1.0, 1.0, 1.0, 1.0, 0.0, "high1")  # -> TRANSMIT
SUBSET = pd.DataFrame([LOW_ROW, HIGH_ROW]).reset_index(drop=True)


def test_voi_band_boundaries():
    assert voi_band(0.0, THRESHOLDS) == "LOW"
    assert voi_band(0.24, THRESHOLDS) == "LOW"
    assert voi_band(0.25, THRESHOLDS) == "MEDIUM"
    assert voi_band(0.69, THRESHOLDS) == "MEDIUM"
    assert voi_band(0.70, THRESHOLDS) == "HIGH"
    assert voi_band(1.0, THRESHOLDS) == "HIGH"
    assert voi_band(float("nan"), THRESHOLDS) == "UNDEFINED"


def test_high_band_never_lost_or_dropped_on_unavailable_channel():
    df = run_condition(SUBSET, UNAVAILABLE, base_seed=42, thresholds=THRESHOLDS)
    high = df[df["voi_band"] == "HIGH"]
    assert len(high) == 1
    assert high.iloc[0]["action"] == "DEFERRED"
    assert high.iloc[0]["outcome"] == "NOT_ATTEMPTED"


def test_high_band_attempted_on_clear_channel():
    df = run_condition(SUBSET, CLEAR, base_seed=42, thresholds=THRESHOLDS)
    high = df[df["voi_band"] == "HIGH"]
    assert high.iloc[0]["action"] == "ATTEMPTED"


def test_low_band_never_sent_regardless_of_channel():
    for channel in (CLEAR, DEGRADED, UNAVAILABLE):
        df = run_condition(SUBSET, channel, base_seed=42, thresholds=THRESHOLDS)
        low = df[df["voi_band"] == "LOW"]
        assert low.iloc[0]["action"] == "NOT_SENT"


def test_decision_counts_identical_across_conditions():
    """The VoI policy is never tuned per channel condition -- same decisions
    recur in every condition, only the channel outcome differs."""
    dfs = {
        c.condition.value: run_condition(SUBSET, c, base_seed=42, thresholds=THRESHOLDS)
        for c in (CLEAR, DEGRADED, UNAVAILABLE)
    }
    decision_sets = {name: sorted(df["decision"].tolist()) for name, df in dfs.items()}
    assert decision_sets["CLEAR"] == decision_sets["DEGRADED"] == decision_sets["UNAVAILABLE"]


# ---------------------------------------------------------------------------
# Integration: real Task 39 artifact
# ---------------------------------------------------------------------------


def test_real_artifact_channel_condition_analysis():
    report, summary_df, per_condition_dfs = run_channel_condition_analysis(
        fusion_configs=["vibration_only"], split="test", base_seed=42
    )
    assert set(per_condition_dfs.keys()) == {"CLEAR", "DEGRADED", "UNAVAILABLE"}
    for df in per_condition_dfs.values():
        assert len(df) == 9000

    unavailable_info = report["conditions"]["UNAVAILABLE"]["vibration_only"]
    clear_info = report["conditions"]["CLEAR"]["vibration_only"]
    # Same underlying decisions in both conditions.
    assert unavailable_info["decision_counts"] == clear_info["decision_counts"]
    # But UNAVAILABLE delivers nothing -- everything ready-to-send is deferred instead.
    assert unavailable_info["n_delivered"] == 0
    assert unavailable_info["n_deferred"] > 0
    assert clear_info["n_delivered"] > 0

    high_band_unavailable = unavailable_info["voi_band_breakdown"].get("HIGH")
    if high_band_unavailable:
        assert high_band_unavailable["n_lost"] == 0
        assert high_band_unavailable["n_delivered"] == 0
