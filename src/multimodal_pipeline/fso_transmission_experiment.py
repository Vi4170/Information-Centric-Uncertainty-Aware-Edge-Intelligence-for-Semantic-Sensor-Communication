"""Task 46 -- FSO transmission experiment.

The first actual simulated communication experiment. Takes the REAL,
already-computed VoI decisions/scores from Task 39's canonical-engine
output (``multimodal_voi_integration_results.csv``) and runs them,
observation by observation, through the Task 43 message layer and the
Task 44/45 FSO channel simulation:

    sensor observation (Task 31-38, real KAIST data)
        -> edge intelligence -> canonical VoI (Task 39, already computed)
        -> communication decision (already computed)
        -> message formation (Task 43, this run)
        -> FSO channel (Task 44/45, this run)
        -> receiver outcome

This module does NOT recompute VoI, does not re-derive the decision, and
does not introduce a second VoI implementation. Each relevance-defined
row's VoIResult is reconstructed verbatim from Task 39's stored columns
and handed to ``build_message()`` unchanged. A row whose relevance was
undefined in Task 39 (``decision == "UNDEFINED_RELEVANCE"``) never reached
the VoI engine there, so it never reaches the channel here either -- it is
counted under its own outcome category, never fabricated a decision.

Every delivered/lost/delayed/latency figure below is produced by
``src.communication.fso_channel``'s deterministic, seeded SIMULATION -- not
a real FSO hardware measurement. See that module's docstring.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.communication.channel_aware import evaluate_communication_action
from src.communication.fso_channel import CLEAR, ChannelParameters
from src.communication.message import build_message
from src.multimodal_pipeline import observation_schema as schema
from src.multimodal_pipeline.communication_decision import (
    load_voi_integration_results,
    verify_decisions_match_canonical_policy,
    verify_undefined_relevance_never_fabricated,
)
from src.multimodal_pipeline.voi_integration import UNDEFINED_RELEVANCE_DECISION
from src.voi.decision_policy import DecisionAction
from src.voi.voi_engine import VoIResult

DATASET_NAME = "multimodal_kaist"
DEFAULT_SEED = 42  # matches src.communication.config.RANDOM_SEED convention
DEFAULT_SPLIT = "test"

EXPERIMENT_CONFIG_JSON_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "fso_transmission_experiment_config.json"
)
EXPERIMENT_RESULTS_CSV_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "fso_transmission_experiment_results.csv"
)

# Action recorded for a row that never entered the VoI engine (Task 39
# undefined-relevance gap) -- distinct from any of Task 45's real actions.
NO_VOI_DECISION_ACTION = "NO_VOI_DECISION"


# ---------------------------------------------------------------------------
# Per-observation simulation
# ---------------------------------------------------------------------------


def _voi_result_from_row(row: pd.Series) -> VoIResult:
    """Reconstruct the canonical VoIResult Task 39 already computed for this
    row from its stored columns. Does not recompute anything."""
    return VoIResult(
        novelty=float(row["novelty"]),
        uncertainty=float(row["uncertainty"]),
        task_relevance=float(row["task_relevance"]),
        temporal_importance=float(row["temporal_importance"]),
        resource_cost=float(row["resource_cost"]),
        raw_voi_score=float(row["raw_voi_score"]),
        voi_score=float(row["voi_score"]),
        decision=DecisionAction(row["decision"]),
        timestamp=None,
        metadata={},
    )


def run_observation(
    row: pd.Series, channel_parameters: ChannelParameters, seed: int
) -> Dict[str, object]:
    """Run one Task 39 observation through message formation + the FSO
    channel. Returns a flat record for the results table."""
    if row["decision"] == UNDEFINED_RELEVANCE_DECISION:
        return {
            "observation_id": row["observation_id"],
            "fusion_config": row["fusion_config"],
            "split": row["split"],
            "decision": UNDEFINED_RELEVANCE_DECISION,
            "message_type": None,
            "action": NO_VOI_DECISION_ACTION,
            "channel_condition": channel_parameters.condition.value,
            "outcome": None,
            "attempted": False,
            "delay_s": None,
            "payload_size_bytes": 0,
            "seed": seed,
        }

    voi_result = _voi_result_from_row(row)
    message = build_message(
        voi_result,
        observation_id=str(row["observation_id"]),
        dataset=DATASET_NAME,
        experiment_id=str(row["fusion_config"]),
        predicted_condition=str(row["predicted_fault_type"]),
    )
    comm_outcome = evaluate_communication_action(message, channel_parameters, seed=seed)
    channel_outcome = comm_outcome.channel_outcome or {}
    return {
        "observation_id": row["observation_id"],
        "fusion_config": row["fusion_config"],
        "split": row["split"],
        "decision": message.decision,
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
# Accounting guard (self-check, not a second implementation of anything)
# ---------------------------------------------------------------------------


def verify_accounting_consistency(results_df: pd.DataFrame) -> None:
    """Raise if the per-observation results table contains an impossible
    combination -- a duplicate (observation_id, fusion_config) pair (the
    same physical window legitimately appears once per fusion configuration,
    matching Task 39/40's own table structure), an outcome without a
    matching attempt, or an attempt flag inconsistent with the recorded
    action."""
    key_duplicated = results_df.duplicated(subset=["observation_id", "fusion_config"])
    if key_duplicated.any():
        dupes = results_df.loc[key_duplicated, ["observation_id", "fusion_config"]].values.tolist()
        raise AssertionError(f"Duplicate (observation_id, fusion_config) in FSO experiment results: {dupes[:5]}")

    has_delivery_outcome = results_df["outcome"].isin(["DELIVERED", "LOST", "DELAYED"])
    if (has_delivery_outcome != results_df["attempted"]).any():
        raise AssertionError(
            "Rows with a DELIVERED/LOST/DELAYED outcome must have attempted=True, "
            "and vice versa -- accounting mismatch found."
        )

    deferred = results_df[results_df["action"] == "DEFERRED"]
    if len(deferred) and deferred["attempted"].any():
        raise AssertionError("DEFERRED rows must have attempted=False (channel was never available).")

    not_sent_or_buffered = results_df[results_df["action"].isin(["NOT_SENT", "BUFFERED", NO_VOI_DECISION_ACTION])]
    if len(not_sent_or_buffered) and not_sent_or_buffered["outcome"].notna().any():
        raise AssertionError("NOT_SENT/BUFFERED/NO_VOI_DECISION rows must never carry a channel outcome.")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _summarize_group(group: pd.DataFrame) -> Dict[str, object]:
    n = len(group)
    decision_counts = {k: int(v) for k, v in group["decision"].value_counts().items()}
    action_counts = {k: int(v) for k, v in group["action"].value_counts().items()}
    n_attempted = int(group["attempted"].sum())
    n_delivered = int((group["outcome"] == "DELIVERED").sum())
    n_lost = int((group["outcome"] == "LOST").sum())
    n_delayed = int((group["outcome"] == "DELAYED").sum())
    total_bytes = int(group["payload_size_bytes"].sum())
    received_bytes = int(group.loc[group["outcome"] == "DELIVERED", "payload_size_bytes"].sum())

    delays = group["delay_s"].dropna()
    latency = None
    if len(delays):
        latency = {
            "n": int(len(delays)),
            "mean_s": float(delays.mean()),
            "median_s": float(delays.median()),
            "min_s": float(delays.min()),
            "max_s": float(delays.max()),
        }

    return {
        "n_observations_considered": n,
        "decision_counts": decision_counts,
        "action_counts": action_counts,
        "n_transmission_attempts": n_attempted,
        "n_delivered": n_delivered,
        "n_lost": n_lost,
        "n_delayed": n_delayed,
        "total_message_bytes": total_bytes,
        "received_message_bytes": received_bytes,
        "transmission_latency_seconds": latency,
    }


def build_experiment_report(
    results_df: pd.DataFrame,
    channel_parameters: ChannelParameters,
    split: str,
    base_seed: int,
) -> Dict[str, object]:
    verify_accounting_consistency(results_df)

    per_config = {
        config_name: _summarize_group(group) for config_name, group in results_df.groupby("fusion_config")
    }

    return {
        "task": 46,
        "title": "FSO transmission experiment (simulated)",
        "note": (
            "All delivered/lost/delayed/latency figures are SIMULATED FSO-channel "
            "results (src.communication.fso_channel), not real FSO hardware "
            "measurements. VoI scores/decisions are Task 39's real canonical-engine "
            "output, read verbatim -- never recomputed."
        ),
        "dataset": DATASET_NAME,
        "voi_source": "multimodal_voi_integration_results.csv (Task 39)",
        "split": split,
        "base_seed": base_seed,
        "channel_condition": channel_parameters.condition.value,
        "channel_parameters": {
            "condition": channel_parameters.condition.value,
            "availability": channel_parameters.availability,
            "delivery_probability": channel_parameters.delivery_probability,
            "attenuation_db": channel_parameters.attenuation_db,
            "base_delay_s": channel_parameters.base_delay_s,
            "delay_jitter_s": channel_parameters.delay_jitter_s,
            "delayed_probability": channel_parameters.delayed_probability,
        },
        "configurations": per_config,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_fso_transmission_experiment(
    results_path: Optional[str] = None,
    fusion_configs: Optional[List[str]] = None,
    split: str = DEFAULT_SPLIT,
    channel_parameters: ChannelParameters = CLEAR,
    base_seed: int = DEFAULT_SEED,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Run the full FSO transmission experiment over Task 39's real results.

    Args:
        results_path: Path to Task 39's results CSV. Defaults to the
            canonical VOI_INTEGRATION_RESULTS_CSV_PATH.
        fusion_configs: Subset of fusion configurations to include.
            Defaults to all configurations present in the results table.
        split: Which data split to run ("train"/"val"/"test").
        channel_parameters: FSO channel condition preset to simulate.
        base_seed: Base seed; observation i uses seed = base_seed + i for
            full experiment reproducibility.

    Returns:
        (report, results_df): the nested summary report and the flat
        per-observation results table.
    """
    kwargs = {"path": results_path} if results_path else {}
    results_df = load_voi_integration_results(**kwargs)
    verify_decisions_match_canonical_policy(results_df)
    verify_undefined_relevance_never_fabricated(results_df)

    subset = results_df[results_df["split"] == split]
    if fusion_configs is not None:
        subset = subset[subset["fusion_config"].isin(fusion_configs)]
    subset = subset.reset_index(drop=True)

    records = [
        run_observation(row, channel_parameters, seed=base_seed + i) for i, row in subset.iterrows()
    ]
    results = pd.DataFrame.from_records(records)

    report = build_experiment_report(results, channel_parameters, split, base_seed)
    return report, results


def save_experiment_config(report: Dict[str, object], path: str = EXPERIMENT_CONFIG_JSON_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)


def save_experiment_results(results_df: pd.DataFrame, path: str = EXPERIMENT_RESULTS_CSV_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results_df.to_csv(path, index=False)


if __name__ == "__main__":
    print("=== Executing Task 46: FSO Transmission Experiment ===")
    experiment_report, results_table = run_fso_transmission_experiment()
    save_experiment_config(experiment_report)
    save_experiment_results(results_table)

    for config_name, info in experiment_report["configurations"].items():
        print(
            f"  {config_name}: n={info['n_observations_considered']} "
            f"attempts={info['n_transmission_attempts']} delivered={info['n_delivered']} "
            f"lost={info['n_lost']} delayed={info['n_delayed']} "
            f"total_bytes={info['total_message_bytes']} received_bytes={info['received_message_bytes']}"
        )
    print(f"Saved config to: {EXPERIMENT_CONFIG_JSON_PATH}")
    print(f"Saved results to: {EXPERIMENT_RESULTS_CSV_PATH}")
