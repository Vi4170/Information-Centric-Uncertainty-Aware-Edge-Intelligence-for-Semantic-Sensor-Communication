"""Task 48 -- FSO channel-condition analysis.

Studies how the SAME edge intelligence + communication decision (Task 39's
canonical VoI output, Task 45's channel-aware orchestration, Task 46's
per-observation runner -- all reused unchanged) behaves when only the FSO
channel condition changes: CLEAR vs. DEGRADED vs. UNAVAILABLE. The VoI
policy itself is never tuned per condition -- the exact same decisions
(same DISCARD/BUFFER/SUMMARY/TRANSMIT counts) are reused for all three
channel runs; only the ChannelParameters preset handed to
evaluate_communication_action() differs.

Results are also broken down by VoI-score band (LOW/MEDIUM/HIGH), reusing
the project's own canonical decision thresholds (discard_max=0.25,
summary_max=0.70) as the band boundaries rather than inventing a new
binning scheme. This shows directly that a HIGH-band (TRANSMIT-range)
observation is preserved as DEFERRED, never silently dropped, when the
channel is UNAVAILABLE.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE, ChannelParameters
from src.multimodal_pipeline import observation_schema as schema
from src.multimodal_pipeline.communication_decision import (
    load_voi_integration_results,
    verify_decisions_match_canonical_policy,
    verify_undefined_relevance_never_fabricated,
)
from src.multimodal_pipeline.fso_transmission_experiment import (
    DATASET_NAME,
    DEFAULT_SEED,
    DEFAULT_SPLIT,
    run_observation,
    verify_accounting_consistency,
)
from src.voi.decision_policy import PolicyThresholds

CHANNEL_CONDITIONS: Tuple[ChannelParameters, ...] = (CLEAR, DEGRADED, UNAVAILABLE)

ANALYSIS_CONFIG_JSON_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "fso_channel_condition_analysis_config.json"
)
ANALYSIS_SUMMARY_CSV_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "fso_channel_condition_analysis_summary.csv"
)


def voi_band(voi_score: float, thresholds: PolicyThresholds) -> str:
    """LOW/MEDIUM/HIGH information band from the canonical decision
    thresholds. NaN (UNDEFINED_RELEVANCE) gets its own band, never a
    fabricated numeric bucket."""
    if pd.isna(voi_score):
        return "UNDEFINED"
    if voi_score < thresholds.discard_max:
        return "LOW"
    if voi_score < thresholds.summary_max:
        return "MEDIUM"
    return "HIGH"


def run_condition(
    subset: pd.DataFrame,
    channel_parameters: ChannelParameters,
    base_seed: int,
    thresholds: PolicyThresholds,
) -> pd.DataFrame:
    """Run every observation in `subset` through Task 46's run_observation
    against one channel condition, tagging each record with its VoI band."""
    records = []
    for i, row in subset.iterrows():
        record = run_observation(row, channel_parameters, seed=base_seed + i)
        record["voi_band"] = voi_band(row["voi_score"], thresholds)
        records.append(record)
    return pd.DataFrame(records)


def _band_breakdown(group: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    return {
        band: {
            "n": len(band_group),
            "action_counts": {k: int(v) for k, v in band_group["action"].value_counts().items()},
            "n_delivered": int((band_group["outcome"] == "DELIVERED").sum()),
            "n_lost": int((band_group["outcome"] == "LOST").sum()),
            "n_delayed": int((band_group["outcome"] == "DELAYED").sum()),
            "n_deferred": int((band_group["action"] == "DEFERRED").sum()),
            "n_buffered": int((band_group["action"] == "BUFFERED").sum()),
        }
        for band, band_group in group.groupby("voi_band")
    }


def _condition_config_summary(group: pd.DataFrame) -> Dict[str, object]:
    n = len(group)
    n_attempted = int(group["attempted"].sum())
    n_delivered = int((group["outcome"] == "DELIVERED").sum())
    n_lost = int((group["outcome"] == "LOST").sum())
    n_delayed = int((group["outcome"] == "DELAYED").sum())
    n_buffered = int((group["action"] == "BUFFERED").sum())
    n_deferred = int((group["action"] == "DEFERRED").sum())
    total_bytes = int(group["payload_size_bytes"].sum())
    delivery_rate = round(100.0 * n_delivered / n_attempted, 4) if n_attempted else None

    delays = group["delay_s"].dropna()
    latency = None
    if len(delays):
        latency = {"n": int(len(delays)), "mean_s": float(delays.mean()), "median_s": float(delays.median())}

    return {
        "n_observations": n,
        "decision_counts": {k: int(v) for k, v in group["decision"].value_counts().items()},
        "n_transmission_attempts": n_attempted,
        "n_delivered": n_delivered,
        "n_lost": n_lost,
        "n_delayed": n_delayed,
        "n_buffered": n_buffered,
        "n_deferred": n_deferred,
        "delivery_rate_pct": delivery_rate,
        "total_message_bytes": total_bytes,
        "transmission_latency_seconds": latency,
        "voi_band_breakdown": _band_breakdown(group),
    }


def run_channel_condition_analysis(
    results_path: Optional[str] = None,
    fusion_configs: Optional[List[str]] = None,
    split: str = DEFAULT_SPLIT,
    base_seed: int = DEFAULT_SEED,
    thresholds: Optional[PolicyThresholds] = None,
) -> Tuple[Dict[str, object], pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run the VoI-aware pipeline against CLEAR, DEGRADED and UNAVAILABLE
    channel conditions over the identical real observation sequence.

    Returns:
        (report, summary_df, per_condition_results): nested report, a flat
        (channel_condition, fusion_config) summary table, and each
        condition's full per-observation results table.
    """
    thresholds = thresholds or PolicyThresholds()
    kwargs = {"path": results_path} if results_path else {}
    results_df = load_voi_integration_results(**kwargs)
    verify_decisions_match_canonical_policy(results_df, thresholds=thresholds)
    verify_undefined_relevance_never_fabricated(results_df)

    subset = results_df[results_df["split"] == split]
    if fusion_configs is not None:
        subset = subset[subset["fusion_config"].isin(fusion_configs)]
    subset = subset.reset_index(drop=True)

    per_condition_dfs: Dict[str, pd.DataFrame] = {}
    per_condition_report: Dict[str, object] = {}
    for channel_parameters in CHANNEL_CONDITIONS:
        cond_df = run_condition(subset, channel_parameters, base_seed, thresholds)
        verify_accounting_consistency(cond_df)
        condition_name = channel_parameters.condition.value
        per_condition_dfs[condition_name] = cond_df
        per_condition_report[condition_name] = {
            config_name: _condition_config_summary(group) for config_name, group in cond_df.groupby("fusion_config")
        }

    report = {
        "task": 48,
        "title": "FSO channel-condition analysis",
        "note": (
            "All delivered/lost/delayed/latency figures are SIMULATED FSO-channel results "
            "(src.communication.fso_channel), not real FSO hardware measurements."
        ),
        "dataset": DATASET_NAME,
        "split": split,
        "base_seed": base_seed,
        "voi_band_thresholds": {"low_max": thresholds.discard_max, "high_min": thresholds.summary_max},
        "voi_policy_unchanged_across_conditions": (
            "The same decision (DISCARD/BUFFER/SUMMARY/TRANSMIT/UNDEFINED_RELEVANCE) counts "
            "recur identically in every condition below -- only the channel outcome differs."
        ),
        "conditions": per_condition_report,
    }

    summary_rows: List[dict] = []
    for condition_name, config_map in per_condition_report.items():
        for config_name, info in config_map.items():
            summary_rows.append(
                {
                    "channel_condition": condition_name,
                    "fusion_config": config_name,
                    "n_observations": info["n_observations"],
                    "n_transmission_attempts": info["n_transmission_attempts"],
                    "n_delivered": info["n_delivered"],
                    "n_lost": info["n_lost"],
                    "n_delayed": info["n_delayed"],
                    "n_buffered": info["n_buffered"],
                    "n_deferred": info["n_deferred"],
                    "delivery_rate_pct": info["delivery_rate_pct"],
                    "total_message_bytes": info["total_message_bytes"],
                }
            )

    return report, pd.DataFrame(summary_rows), per_condition_dfs


def save_analysis_config(report: Dict[str, object], path: str = ANALYSIS_CONFIG_JSON_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)


def save_analysis_summary(summary_df: pd.DataFrame, path: str = ANALYSIS_SUMMARY_CSV_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    summary_df.to_csv(path, index=False)


if __name__ == "__main__":
    print("=== Executing Task 48: FSO Channel-Condition Analysis ===")
    analysis_report, analysis_summary, _ = run_channel_condition_analysis()
    save_analysis_config(analysis_report)
    save_analysis_summary(analysis_summary)

    for condition_name, config_map in analysis_report["conditions"].items():
        print(f"--- {condition_name} ---")
        for config_name, info in config_map.items():
            print(
                f"  {config_name}: n={info['n_observations']} attempts={info['n_transmission_attempts']} "
                f"delivered={info['n_delivered']} lost={info['n_lost']} delayed={info['n_delayed']} "
                f"buffered={info['n_buffered']} deferred={info['n_deferred']} "
                f"delivery_rate={info['delivery_rate_pct']}%"
            )
    print(f"Saved config to: {ANALYSIS_CONFIG_JSON_PATH}")
    print(f"Saved summary to: {ANALYSIS_SUMMARY_CSV_PATH}")
