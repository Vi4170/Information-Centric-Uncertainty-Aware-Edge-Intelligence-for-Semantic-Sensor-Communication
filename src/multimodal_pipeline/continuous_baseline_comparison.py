"""Task 47 -- VoI-aware communication vs. continuous-transmission baseline.

Fair comparison over the SAME underlying observation sequence: Task 39's
real per-(fusion_config, split) rows, including UNDEFINED_RELEVANCE rows.
Both arms use the identical Task 44 FSO channel model, the identical
per-observation seed (seed = base_seed + row index, shared by both arms so
a given observation meets the same simulated channel draw in both), and
the identical Task 43 CommunicationMessage representation, so byte counts
and delivery/loss/delay outcomes are directly comparable.

    (a) SemantiSense (VoI-aware): reuses Task 46's run_observation()
        verbatim -- DISCARD/BUFFER/SUMMARY/TRANSMIT decisions already
        computed by the canonical, unmodified VoIEngine (Task 39).
    (b) Continuous baseline: every eligible observation -- including ones
        VoI never assigned a decision to (UNDEFINED_RELEVANCE) -- is
        always sent at full payload. Its SEND choice never reads novelty,
        uncertainty, task_relevance, temporal_importance, or voi_score;
        those columns are carried in its payload purely as descriptive
        metadata already computed upstream by the shared edge pipeline,
        exactly as a real "transmit everything" device would still know
        its own predicted class even without an information-value filter.

The baseline's CommunicationMessage.decision is stamped "CONTINUOUS_TRANSMIT"
-- never one of the four canonical DecisionAction values -- so it can never
be mistaken for VoI-engine output. No new VoI/decision/channel logic is
introduced here: message formation reuses src.communication.message's
dataclass directly, and channel interaction reuses
src.communication.channel_aware.evaluate_communication_action() unchanged.

Only "communication volume reduction" and "number of transmitted messages
reduced" are reported -- both directly measured from byte/message counts.
No energy-savings or bandwidth-savings claim is made; neither energy nor
network bandwidth is modeled anywhere in this project.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.communication.channel_aware import evaluate_communication_action
from src.communication.fso_channel import CLEAR, ChannelParameters
from src.communication.message import BufferState, CommunicationMessage, MessageType, TransmissionState
from src.multimodal_pipeline import observation_schema as schema
from src.multimodal_pipeline.communication_decision import (
    load_voi_integration_results,
    verify_decisions_match_canonical_policy,
    verify_undefined_relevance_never_fabricated,
)
from src.multimodal_pipeline.voi_integration import UNDEFINED_RELEVANCE_DECISION
from src.multimodal_pipeline.fso_transmission_experiment import (
    DATASET_NAME,
    DEFAULT_SEED,
    DEFAULT_SPLIT,
    run_observation,
    verify_accounting_consistency,
)

CONTINUOUS_POLICY_LABEL = "CONTINUOUS_TRANSMIT"

CONTINUOUS_RESULTS_CSV_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "continuous_baseline_results.csv"
)
COMPARISON_CONFIG_JSON_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "voi_vs_continuous_comparison_config.json"
)
COMPARISON_SUMMARY_CSV_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "voi_vs_continuous_comparison_summary.csv"
)


# ---------------------------------------------------------------------------
# Continuous-transmission baseline: message formation + per-observation run
# ---------------------------------------------------------------------------


def build_continuous_message(row: pd.Series, dataset: str, experiment_id: str) -> CommunicationMessage:
    """Build a full-payload message for one observation, bypassing VoI
    entirely. Reuses the CommunicationMessage dataclass (Task 43) directly
    instead of build_message(), because build_message() requires a real
    VoIResult/DecisionAction and this policy has neither -- there is no VoI
    decision to report for "always send everything"."""
    payload = {
        "observation_id": str(row["observation_id"]),
        "dataset": dataset,
        "experiment_id": experiment_id,
        "predicted_condition": str(row["predicted_fault_type"]),
        "policy": CONTINUOUS_POLICY_LABEL,
        "novelty": float(row["novelty"]),
        "uncertainty": float(row["uncertainty"]),
        "task_relevance": float(row["task_relevance"]),
        "temporal_importance": float(row["temporal_importance"]),
        "resource_cost": float(row["resource_cost"]),
        "raw_voi_score": float(row["raw_voi_score"]),
        "voi_score": float(row["voi_score"]),
    }
    payload_size_bytes = len(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    return CommunicationMessage(
        observation_id=str(row["observation_id"]),
        dataset=dataset,
        experiment_id=experiment_id,
        sequence_index=None,
        timestamp=None,
        predicted_condition=str(row["predicted_fault_type"]),
        voi_score=float(row["voi_score"]),
        decision=CONTINUOUS_POLICY_LABEL,
        message_type=MessageType.FULL.value,
        buffer_state=BufferState.NOT_BUFFERED.value,
        transmission_state=TransmissionState.PENDING.value,
        payload=payload,
        payload_size_bytes=payload_size_bytes,
        metadata={"policy": "continuous_transmission_baseline", "voi_filtering_applied": False},
    )


def run_continuous_observation(
    row: pd.Series, channel_parameters: ChannelParameters, seed: int
) -> Dict[str, object]:
    """Run one observation through the continuous-transmission baseline +
    the same FSO channel model Task 46 uses. Every eligible observation
    (including UNDEFINED_RELEVANCE rows) is attempted."""
    message = build_continuous_message(row, dataset=DATASET_NAME, experiment_id=str(row["fusion_config"]))
    comm_outcome = evaluate_communication_action(message, channel_parameters, seed=seed)
    channel_outcome = comm_outcome.channel_outcome or {}
    return {
        "observation_id": row["observation_id"],
        "fusion_config": row["fusion_config"],
        "split": row["split"],
        "decision": CONTINUOUS_POLICY_LABEL,
        "message_type": message.message_type,
        "action": comm_outcome.action,
        "channel_condition": channel_parameters.condition.value,
        "outcome": channel_outcome.get("outcome"),
        "attempted": bool(channel_outcome.get("attempted", False)),
        "delay_s": channel_outcome.get("delay_s"),
        "payload_size_bytes": message.payload_size_bytes,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Aggregation and comparison
# ---------------------------------------------------------------------------


def _arm_summary(group: pd.DataFrame) -> Dict[str, object]:
    n = len(group)
    n_sent = int((group["action"] == "ATTEMPTED").sum())
    n_delivered = int((group["outcome"] == "DELIVERED").sum())
    n_lost = int((group["outcome"] == "LOST").sum())
    n_delayed = int((group["outcome"] == "DELAYED").sum())
    n_buffered = int((group["action"] == "BUFFERED").sum())
    bytes_sent = int(group.loc[group["action"] == "ATTEMPTED", "payload_size_bytes"].sum())
    bytes_received = int(group.loc[group["outcome"] == "DELIVERED", "payload_size_bytes"].sum())

    delays = group["delay_s"].dropna()
    latency = None
    if len(delays):
        latency = {"n": int(len(delays)), "mean_s": float(delays.mean()), "median_s": float(delays.median())}

    return {
        "observations_generated": n,
        "messages_sent": n_sent,
        "messages_buffered": n_buffered,
        "delivered": n_delivered,
        "lost": n_lost,
        "delayed": n_delayed,
        "bytes_sent": bytes_sent,
        "bytes_received": bytes_received,
        "transmission_latency_seconds": latency,
    }


def _compare_arms(voi_summary: Dict[str, object], continuous_summary: Dict[str, object]) -> Dict[str, object]:
    msg_reduction = continuous_summary["messages_sent"] - voi_summary["messages_sent"]
    byte_reduction = continuous_summary["bytes_sent"] - voi_summary["bytes_sent"]
    return {
        "messages_sent_reduction_count": msg_reduction,
        "messages_sent_reduction_pct": (
            round(100.0 * msg_reduction / continuous_summary["messages_sent"], 4)
            if continuous_summary["messages_sent"]
            else None
        ),
        "communication_volume_reduction_bytes": byte_reduction,
        "communication_volume_reduction_pct": (
            round(100.0 * byte_reduction / continuous_summary["bytes_sent"], 4)
            if continuous_summary["bytes_sent"]
            else None
        ),
    }


def build_comparison_report(
    voi_df: pd.DataFrame,
    continuous_df: pd.DataFrame,
    channel_parameters: ChannelParameters,
    split: str,
    base_seed: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    verify_accounting_consistency(voi_df)
    verify_accounting_consistency(continuous_df)

    per_config: Dict[str, object] = {}
    summary_rows: List[dict] = []

    for config_name, voi_group in voi_df.groupby("fusion_config"):
        continuous_group = continuous_df[continuous_df["fusion_config"] == config_name]
        if len(voi_group) != len(continuous_group):
            raise AssertionError(
                f"'{config_name}': VoI-aware arm has {len(voi_group)} observations but the continuous "
                f"baseline arm has {len(continuous_group)} -- both arms must see the same observation "
                "sequence for a fair comparison."
            )

        voi_summary = _arm_summary(voi_group)
        continuous_summary = _arm_summary(continuous_group)
        comparison = _compare_arms(voi_summary, continuous_summary)

        n_no_decision = int((voi_group["decision"] == UNDEFINED_RELEVANCE_DECISION).sum())
        n_decided = len(voi_group) - n_no_decision
        coverage = {
            "n_without_voi_decision": n_no_decision,
            "pct_without_voi_decision": round(100.0 * n_no_decision / len(voi_group), 4) if len(voi_group) else None,
            "n_with_voi_decision": n_decided,
            "pct_sent_among_decided": (
                round(100.0 * voi_summary["messages_sent"] / n_decided, 4) if n_decided else None
            ),
        }

        per_config[config_name] = {
            "voi_aware": voi_summary,
            "continuous_baseline": continuous_summary,
            "comparison": comparison,
            "decision_coverage": coverage,
        }
        summary_rows.append(
            {
                "fusion_config": config_name,
                "n_observations": len(voi_group),
                "voi_messages_sent": voi_summary["messages_sent"],
                "continuous_messages_sent": continuous_summary["messages_sent"],
                "messages_sent_reduction_pct": comparison["messages_sent_reduction_pct"],
                "voi_bytes_sent": voi_summary["bytes_sent"],
                "continuous_bytes_sent": continuous_summary["bytes_sent"],
                "communication_volume_reduction_pct": comparison["communication_volume_reduction_pct"],
            }
        )

    report = {
        "task": 47,
        "title": "VoI-aware communication vs. continuous-transmission baseline",
        "note": (
            "communication_volume_reduction_pct and messages_sent_reduction_pct are the only "
            "reduction figures reported -- both are directly measured from byte/message counts "
            "produced by the identical Task 44 FSO channel simulation applied to both arms. No "
            "energy savings or network-bandwidth savings are claimed; neither is modeled anywhere "
            "in this project."
        ),
        "fairness_caveat": (
            "The continuous baseline sends every eligible observation, including rows where Task 39's "
            "relevance was UNDEFINED (predicted Misalignment/Unbalance; never reached the VoI engine, so "
            "the VoI-aware arm sends nothing for them). Most of the reduction in EVERY configuration "
            "comes from these rows, not from VoI filtering: test-split decision coverage is ~17% for "
            "vibration_only, ~17% for vibration_temperature and ~0% for vibration_current and "
            "vibration_current_temperature (see Task 40). Per-configuration numbers are in each "
            "configuration's 'decision_coverage' block; 'pct_sent_among_decided' is the send rate "
            "among observations that actually received a VoI decision and is the fairer measure of "
            "the filter itself."
        ),
        "dataset": DATASET_NAME,
        "split": split,
        "base_seed": base_seed,
        "channel_condition": channel_parameters.condition.value,
        "configurations": per_config,
    }
    return report, pd.DataFrame(summary_rows)


def run_comparison_experiment(
    results_path: Optional[str] = None,
    fusion_configs: Optional[List[str]] = None,
    split: str = DEFAULT_SPLIT,
    channel_parameters: ChannelParameters = CLEAR,
    base_seed: int = DEFAULT_SEED,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run both arms over the identical real observation sequence.

    Returns:
        (report, summary_df, voi_results_df, continuous_results_df)
    """
    kwargs = {"path": results_path} if results_path else {}
    results_df = load_voi_integration_results(**kwargs)
    verify_decisions_match_canonical_policy(results_df)
    verify_undefined_relevance_never_fabricated(results_df)

    subset = results_df[results_df["split"] == split]
    if fusion_configs is not None:
        subset = subset[subset["fusion_config"].isin(fusion_configs)]
    subset = subset.reset_index(drop=True)

    voi_records = [
        run_observation(row, channel_parameters, seed=base_seed + i) for i, row in subset.iterrows()
    ]
    continuous_records = [
        run_continuous_observation(row, channel_parameters, seed=base_seed + i) for i, row in subset.iterrows()
    ]
    voi_df = pd.DataFrame(voi_records)
    continuous_df = pd.DataFrame(continuous_records)

    report, summary_df = build_comparison_report(voi_df, continuous_df, channel_parameters, split, base_seed)
    return report, summary_df, voi_df, continuous_df


def save_comparison_config(report: Dict[str, object], path: str = COMPARISON_CONFIG_JSON_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)


def save_comparison_summary(summary_df: pd.DataFrame, path: str = COMPARISON_SUMMARY_CSV_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    summary_df.to_csv(path, index=False)


def save_continuous_results(continuous_df: pd.DataFrame, path: str = CONTINUOUS_RESULTS_CSV_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    continuous_df.to_csv(path, index=False)


if __name__ == "__main__":
    print("=== Executing Task 47: VoI vs. Continuous Transmission Comparison ===")
    comparison_report, comparison_summary, voi_results, continuous_results = run_comparison_experiment()
    save_comparison_config(comparison_report)
    save_comparison_summary(comparison_summary)
    save_continuous_results(continuous_results)

    for config_name, info in comparison_report["configurations"].items():
        cmp = info["comparison"]
        print(
            f"  {config_name}: voi_sent={info['voi_aware']['messages_sent']} "
            f"continuous_sent={info['continuous_baseline']['messages_sent']} "
            f"messages_reduction={cmp['messages_sent_reduction_pct']}% "
            f"volume_reduction={cmp['communication_volume_reduction_pct']}%"
        )
    print(f"Saved config to: {COMPARISON_CONFIG_JSON_PATH}")
    print(f"Saved summary to: {COMPARISON_SUMMARY_CSV_PATH}")
    print(f"Saved continuous baseline results to: {CONTINUOUS_RESULTS_CSV_PATH}")
