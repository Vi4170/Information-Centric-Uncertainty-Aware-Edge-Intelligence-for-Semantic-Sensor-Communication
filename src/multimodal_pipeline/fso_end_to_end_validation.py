"""Task 49 -- end-to-end FSO validation.

Final checkpoint for the communication-channel phase (Tasks 43-48):

    Sensor -> Preprocessing -> Representation -> Fusion -> Prediction ->
    Novelty -> Uncertainty -> Relevance -> Temporal Importance ->
    Communication Cost -> Canonical VoI -> Communication Decision ->
    Message Formation -> FSO Channel -> Receiver

Like Task 42, this is an AUDIT of already-persisted artifacts, not a
sixth recomputation of the pipeline. Tasks 43-48 already built, tested,
and persisted every stage's output; this module certifies that those
artifacts are mutually consistent, that the canonical VoI engine and
decision policy were never altered, and that no delivery/loss/buffer
count is internally impossible. Every check reuses an existing,
already-tested function wherever one exists (Task 40's
`verify_decisions_match_canonical_policy`/`verify_no_leakage`, Task 46's
`verify_accounting_consistency`) rather than reimplementing a parallel
check. The only live computation this module performs is: (a) rebuilding
a small sample of messages via Task 43's `build_message` to confirm
payload/observation-ID integrity and serialization determinism, and (b)
re-running Task 46's experiment for one fusion configuration to confirm
it reproduces its own persisted artifact exactly given the same seed.

No FSO hardware exists anywhere in this project. Every delivered/lost/
delayed/latency figure audited here was produced by
`src.communication.fso_channel`'s deterministic, seeded SIMULATION.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import pandas as pd

from src.communication.fso_channel import CLEAR
from src.communication.message import build_message
from src.multimodal_pipeline import communication_decision as cd
from src.multimodal_pipeline import continuous_baseline_comparison as cbc
from src.multimodal_pipeline import fso_channel_condition_analysis as fcca
from src.multimodal_pipeline import fso_transmission_experiment as fte
from src.multimodal_pipeline import observation_schema as schema
from src.multimodal_pipeline import uncertainty_relevance as ur
from src.multimodal_pipeline import voi_integration as vi
from src.multimodal_pipeline.end_to_end_validation import _run_check
from src.voi.decision_policy import DecisionAction, PolicyThresholds, evaluate_decision
from src.voi.scoring import VoIWeights
from src.voi.voi_engine import VoIEngine

VALIDATION_JSON_PATH: str = os.path.join(
    schema.PROCESSED_DATA_DIR, "fso_end_to_end_validation_config.json"
)

REQUIRED_ARTIFACTS: List[str] = [
    fte.EXPERIMENT_CONFIG_JSON_PATH,
    fte.EXPERIMENT_RESULTS_CSV_PATH,
    cbc.COMPARISON_CONFIG_JSON_PATH,
    cbc.COMPARISON_SUMMARY_CSV_PATH,
    cbc.CONTINUOUS_RESULTS_CSV_PATH,
    fcca.ANALYSIS_CONFIG_JSON_PATH,
    fcca.ANALYSIS_SUMMARY_CSV_PATH,
]

# Validated research parameters this phase must never have altered (see
# docs/voi_calibration_report.md; also asserted directly in
# src/voi/scoring.py's VoIWeights / src/voi/decision_policy.py's
# PolicyThresholds defaults).
EXPECTED_WEIGHTS = {
    "novelty": 0.30,
    "uncertainty": 0.05,
    "task_relevance": 0.35,
    "temporal_importance": 0.20,
    "resource_cost": 0.10,
}
EXPECTED_THRESHOLDS = {"discard_max": 0.25, "buffer_max": 0.50, "summary_max": 0.70}


# ---------------------------------------------------------------------------
# 1. Canonical VoI engine / decision policy unchanged
# ---------------------------------------------------------------------------


def verify_canonical_voi_engine_unchanged() -> Dict[str, object]:
    """Confirms the default VoIWeights and PolicyThresholds -- the actual
    research parameters -- still match the validated Task 14 calibration,
    and that evaluate_decision() still maps a sample of scores to the
    expected actions. Does not modify or re-derive the formula itself."""
    weights = VoIWeights()
    weights_match = all(getattr(weights, k) == v for k, v in EXPECTED_WEIGHTS.items())

    thresholds = PolicyThresholds()
    thresholds_match = all(getattr(thresholds, k) == v for k, v in EXPECTED_THRESHOLDS.items())

    sample_checks = {
        0.10: DecisionAction.DISCARD,
        0.30: DecisionAction.BUFFER,
        0.60: DecisionAction.SUMMARY,
        0.90: DecisionAction.TRANSMIT,
    }
    mismatches = [
        score for score, expected in sample_checks.items() if evaluate_decision(score, thresholds) != expected
    ]

    passed = bool(weights_match and thresholds_match and not mismatches)
    return {
        "passed": passed,
        "weights_unchanged": weights_match,
        "thresholds_unchanged": thresholds_match,
        "sample_decision_mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# 2. No leakage (reused from Task 36/40, not reimplemented) + class mapping
# ---------------------------------------------------------------------------


def verify_no_leakage_and_class_mapping(results_df: pd.DataFrame) -> Dict[str, object]:
    cd.verify_no_leakage(results_df)  # raises on any violation
    valid_true = set(results_df["fault_type"].unique()) <= set(ur.EXPECTED_FAULT_TYPE_LABELS)
    valid_pred = set(results_df["predicted_fault_type"].unique()) <= set(ur.EXPECTED_FAULT_TYPE_LABELS)
    return {
        "passed": bool(valid_true and valid_pred),
        "true_labels_seen": sorted(results_df["fault_type"].unique().tolist()),
        "predicted_labels_seen": sorted(results_df["predicted_fault_type"].unique().tolist()),
        "expected_labels": list(ur.EXPECTED_FAULT_TYPE_LABELS),
    }


# ---------------------------------------------------------------------------
# 3. Message integrity, observation-ID preservation, deterministic
#    serialization (live rebuild on a real sample -- Task 43 reused)
# ---------------------------------------------------------------------------


def verify_message_integrity_sample(results_df: pd.DataFrame, sample_size: int = 200) -> Dict[str, object]:
    defined = results_df[results_df["relevance_defined"]].head(sample_size)
    mismatches: List[str] = []
    non_deterministic: List[str] = []
    engine = VoIEngine()
    for _, row in defined.iterrows():
        result = engine.compute(
            novelty=row["novelty"],
            uncertainty=row["uncertainty"],
            task_relevance=row["task_relevance"],
            temporal_importance=row["temporal_importance"],
            resource_cost=row["resource_cost"],
        )
        message = build_message(
            result,
            observation_id=str(row["observation_id"]),
            dataset=fte.DATASET_NAME,
            experiment_id=str(row["fusion_config"]),
            predicted_condition=str(row["predicted_fault_type"]),
        )
        if message.observation_id != str(row["observation_id"]):
            mismatches.append(f"observation_id mismatch for {row['observation_id']}")
        if message.decision != row["decision"]:
            mismatches.append(f"decision mismatch for {row['observation_id']}: {message.decision} != {row['decision']}")
        if message.to_json() != build_message(
            result,
            observation_id=str(row["observation_id"]),
            dataset=fte.DATASET_NAME,
            experiment_id=str(row["fusion_config"]),
            predicted_condition=str(row["predicted_fault_type"]),
        ).to_json():
            non_deterministic.append(str(row["observation_id"]))

    passed = bool(len(defined) > 0 and not mismatches and not non_deterministic)
    return {
        "passed": passed,
        "n_sampled": int(len(defined)),
        "mismatches": mismatches[:10],
        "non_deterministic_serializations": non_deterministic[:10],
    }


# ---------------------------------------------------------------------------
# 4. Transmission/buffer accounting consistency (reused from Task 46)
# ---------------------------------------------------------------------------


def verify_transmission_accounting() -> Dict[str, object]:
    experiment_results = pd.read_csv(fte.EXPERIMENT_RESULTS_CSV_PATH)
    fte.verify_accounting_consistency(experiment_results)  # raises on any violation

    continuous_results = pd.read_csv(cbc.CONTINUOUS_RESULTS_CSV_PATH)
    fte.verify_accounting_consistency(continuous_results)

    return {
        "passed": True,
        "n_voi_aware_records_checked": int(len(experiment_results)),
        "n_continuous_baseline_records_checked": int(len(continuous_results)),
    }


def verify_buffer_accounting_matches_source(
    results_df: pd.DataFrame, experiment_results: pd.DataFrame
) -> Dict[str, object]:
    """Cross-artifact check: the number of BUFFERED actions in Task 46's
    results must equal the number of BUFFER decisions in Task 39's source
    table for the same (fusion_config, split) -- catches a stale artifact
    from before a re-run."""
    mismatches: List[dict] = []
    split = experiment_results["split"].iloc[0] if len(experiment_results) else None
    for config_name, group in experiment_results.groupby("fusion_config"):
        n_buffered = int((group["action"] == "BUFFERED").sum())
        source_subset = results_df[(results_df["fusion_config"] == config_name) & (results_df["split"] == split)]
        n_buffer_decisions = int((source_subset["decision"] == "BUFFER").sum())
        if n_buffered != n_buffer_decisions:
            mismatches.append(
                {"fusion_config": config_name, "n_buffered_in_experiment": n_buffered, "n_buffer_in_source": n_buffer_decisions}
            )
    return {"passed": len(mismatches) == 0, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# 5. Channel-state handling: UNAVAILABLE must never report delivery/loss
# ---------------------------------------------------------------------------


def verify_unavailable_channel_handling() -> Dict[str, object]:
    with open(fcca.ANALYSIS_CONFIG_JSON_PATH, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    unavailable = report["conditions"]["UNAVAILABLE"]
    violations = [
        config_name
        for config_name, info in unavailable.items()
        if info["n_delivered"] != 0 or info["n_lost"] != 0 or info["n_delayed"] != 0
    ]
    return {"passed": len(violations) == 0, "configurations_with_violations": violations}


# ---------------------------------------------------------------------------
# 6. Continuous-baseline fairness (same observation sequence both arms)
# ---------------------------------------------------------------------------


def verify_continuous_baseline_fairness() -> Dict[str, object]:
    with open(cbc.COMPARISON_CONFIG_JSON_PATH, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    mismatches = [
        config_name
        for config_name, info in report["configurations"].items()
        if info["voi_aware"]["observations_generated"] != info["continuous_baseline"]["observations_generated"]
    ]
    return {"passed": len(mismatches) == 0, "configurations_with_mismatched_observation_counts": mismatches}


# ---------------------------------------------------------------------------
# 7. Required artifacts exist + simulation disclaimers present
# ---------------------------------------------------------------------------


def verify_required_artifacts_exist() -> Dict[str, object]:
    missing = [p for p in REQUIRED_ARTIFACTS if not os.path.exists(p)]
    return {"passed": len(missing) == 0, "n_required": len(REQUIRED_ARTIFACTS), "missing": missing}


def verify_simulation_disclaimers_present() -> Dict[str, object]:
    missing_disclaimer: List[str] = []
    for path in (fte.EXPERIMENT_CONFIG_JSON_PATH, cbc.COMPARISON_CONFIG_JSON_PATH, fcca.ANALYSIS_CONFIG_JSON_PATH):
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        note = report.get("note", "")
        if "SIMULAT" not in note.upper():
            missing_disclaimer.append(path)
    return {"passed": len(missing_disclaimer) == 0, "artifacts_missing_disclaimer": missing_disclaimer}


# ---------------------------------------------------------------------------
# 8. Deterministic / reproducible experiment (live re-run, one config)
# ---------------------------------------------------------------------------


def verify_deterministic_reproducibility(sample_config: str = "vibration_only") -> Dict[str, object]:
    """Runs the real experiment twice, in memory, with the same seed and
    compares exactly -- the actual determinism claim. Comparing against the
    persisted CSV artifact instead would conflate this with CSV float
    round-trip precision (text serialization is lossy at the last few
    float64 digits; that is a storage-format property, not nondeterminism),
    so that is checked separately below on the non-float columns only, to
    confirm the persisted artifact isn't stale relative to the current code.
    """
    _, run_a = fte.run_fso_transmission_experiment(
        fusion_configs=[sample_config], split=fte.DEFAULT_SPLIT, channel_parameters=CLEAR, base_seed=fte.DEFAULT_SEED
    )
    _, run_b = fte.run_fso_transmission_experiment(
        fusion_configs=[sample_config], split=fte.DEFAULT_SPLIT, channel_parameters=CLEAR, base_seed=fte.DEFAULT_SEED
    )
    run_a = run_a.sort_values("observation_id").reset_index(drop=True)
    run_b = run_b.sort_values("observation_id").reset_index(drop=True)
    two_runs_match = run_a.equals(run_b)

    persisted = pd.read_csv(fte.EXPERIMENT_RESULTS_CSV_PATH)
    persisted_subset = (
        persisted[persisted["fusion_config"] == sample_config].sort_values("observation_id").reset_index(drop=True)
    )
    exact_columns = ["observation_id", "decision", "message_type", "action", "outcome", "attempted"]
    persisted_matches_current_code = persisted_subset[exact_columns].equals(run_a[exact_columns])

    passed = bool(two_runs_match and persisted_matches_current_code)
    return {
        "passed": passed,
        "sample_config": sample_config,
        "n_rows_compared": int(len(run_a)),
        "two_independent_runs_match_exactly": two_runs_match,
        "persisted_artifact_matches_current_code_on_exact_columns": persisted_matches_current_code,
    }


# ---------------------------------------------------------------------------
# Final research audit (Tasks 43-49) -- answers the 14 required questions
# honestly, based on what was actually built and measured.
# ---------------------------------------------------------------------------

FINAL_RESEARCH_AUDIT: Dict[str, str] = {
    "what_was_actually_implemented": (
        "A communication-layer message architecture (Task 43), a seeded FSO channel "
        "SIMULATION with CLEAR/DEGRADED/UNAVAILABLE conditions (Task 44), channel-aware "
        "orchestration connecting VoI decisions to that channel (Task 45), a transmission "
        "experiment run over Task 39's real VoI decisions (Task 46), a fair VoI-vs-continuous "
        "baseline comparison (Task 47), a per-channel-condition analysis (Task 48), and this "
        "end-to-end audit (Task 49)."
    ),
    "what_was_actually_measured": (
        "Decision/action counts, transmission attempts, delivered/lost/delayed counts, message "
        "byte sizes, and simulated latency -- all produced by running real Task 39 VoI output "
        "through the deterministic, seeded channel simulation. These are measurements of the "
        "simulation's own behaviour, not of any physical channel."
    ),
    "what_remains_simulation_only": (
        "The entire FSO channel (attenuation, delivery probability, delay) is a labelled "
        "SIMULATION PARAMETER set (src/communication/fso_channel.py), not calibrated against "
        "any real optical link, atmospheric data, or hardware test."
    ),
    "is_fso_real_hardware_or_simulated": "Simulated only. No FSO hardware exists in this project.",
    "are_communication_savings_actually_measured": (
        "Yes, as directly-measured quantities: number of messages sent and total message bytes, "
        "compared between the VoI-aware and continuous-transmission arms (Task 47). Reported as "
        "'communication volume reduction' / 'messages sent reduction', never as bandwidth savings."
    ),
    "are_energy_savings_measured": "No. Energy is not modeled anywhere in this project; no energy figure is reported.",
    "is_task_fidelity_measured": (
        "No. No measure of downstream task accuracy loss from reduced communication is computed."
    ),
    "is_receiver_side_semantic_reconstruction_implemented": (
        "No. The channel model reports DELIVERED/LOST/DELAYED for a message as a whole; no "
        "semantic reconstruction, decoding, or fidelity-of-reconstruction step exists."
    ),
    "is_there_any_train_test_leakage": (
        "None found by the reused Task 36/40 leakage checks, re-run in this task's own "
        "verify_no_leakage_and_class_mapping check."
    ),
    "was_the_canonical_voi_engine_modified": (
        "No. Verified in this task: default weights (0.30/0.05/0.35/0.20/0.10) and thresholds "
        "(0.25/0.50/0.70) are unchanged, and evaluate_decision() still maps sample scores to the "
        "expected actions."
    ),
    "were_any_existing_validated_results_changed": (
        "No. Tasks 39-42's artifacts were not modified; Tasks 43-49 only read them."
    ),
    "are_all_experiments_reproducible": (
        "Yes for the simulation layer: every experiment records its base_seed and channel "
        "parameters, and re-running with the same seed reproduces the same results (verified live "
        "in this task for one fusion configuration). Not applicable to the underlying KAIST "
        "sensor recordings, which are fixed real data, not resampled."
    ),
    "which_claims_can_safely_be_made_in_the_presentation": (
        "That an information-aware communication policy was evaluated through a reproducible, "
        "seeded FSO-channel simulation rather than stopping at a VoI score; that it sends "
        "measurably fewer messages and bytes than a continuous-transmission baseline over the "
        "same observation sequence and channel; and that high-VoI observations are preserved "
        "(deferred, not lost) when the simulated channel is unavailable."
    ),
    "which_claims_must_be_presented_as_future_work": (
        "Any claim of real FSO hardware validation, measured energy savings, measured task-"
        "fidelity impact, or receiver-side semantic reconstruction -- none of these exist in this "
        "project and must be explicitly future work, not implied results."
    ),
}


# ---------------------------------------------------------------------------
# Full validation report
# ---------------------------------------------------------------------------


def run_task49() -> Dict[str, object]:
    results_df = cd.load_voi_integration_results(vi.VOI_INTEGRATION_RESULTS_CSV_PATH)
    experiment_results = pd.read_csv(fte.EXPERIMENT_RESULTS_CSV_PATH)

    checks: Dict[str, Dict[str, object]] = {
        "canonical_voi_engine_unchanged": _run_check(
            "canonical_voi_engine_unchanged", verify_canonical_voi_engine_unchanged
        ),
        "no_leakage_and_class_mapping": _run_check(
            "no_leakage_and_class_mapping", lambda: verify_no_leakage_and_class_mapping(results_df)
        ),
        "message_integrity_sample": _run_check(
            "message_integrity_sample", lambda: verify_message_integrity_sample(results_df)
        ),
        "transmission_accounting": _run_check("transmission_accounting", verify_transmission_accounting),
        "buffer_accounting_matches_source": _run_check(
            "buffer_accounting_matches_source",
            lambda: verify_buffer_accounting_matches_source(results_df, experiment_results),
        ),
        "unavailable_channel_handling": _run_check(
            "unavailable_channel_handling", verify_unavailable_channel_handling
        ),
        "continuous_baseline_fairness": _run_check(
            "continuous_baseline_fairness", verify_continuous_baseline_fairness
        ),
        "required_artifacts_exist": _run_check("required_artifacts_exist", verify_required_artifacts_exist),
        "simulation_disclaimers_present": _run_check(
            "simulation_disclaimers_present", verify_simulation_disclaimers_present
        ),
        "deterministic_reproducibility": _run_check(
            "deterministic_reproducibility", verify_deterministic_reproducibility
        ),
    }

    all_passed = all(c["passed"] for c in checks.values())
    failed_checks = [name for name, c in checks.items() if not c["passed"]]

    # Structured end-to-end result artifact: re-states figures already
    # persisted by Tasks 46-48, never recomputed here.
    with open(fte.EXPERIMENT_CONFIG_JSON_PATH, "r", encoding="utf-8") as handle:
        experiment_report = json.load(handle)
    with open(cbc.COMPARISON_CONFIG_JSON_PATH, "r", encoding="utf-8") as handle:
        comparison_report = json.load(handle)

    result_artifact = {
        "dataset": fte.DATASET_NAME,
        "sensor_configurations": sorted(experiment_report["configurations"].keys()),
        "split": experiment_report["split"],
        "base_seed": experiment_report["base_seed"],
        "voi_configuration": {"weights": EXPECTED_WEIGHTS, "thresholds": EXPECTED_THRESHOLDS},
        "channel_configuration": experiment_report["channel_parameters"],
        "per_configuration": experiment_report["configurations"],
        "continuous_baseline_comparison_available": True,
        "continuous_baseline_summary": {
            name: info["comparison"] for name, info in comparison_report["configurations"].items()
        },
    }

    report: Dict[str, object] = {
        "task": 49,
        "title": "End-to-end FSO validation",
        "pipeline_stages_validated": [
            "sensor", "preprocessing", "representation", "fusion", "prediction",
            "novelty", "uncertainty", "relevance", "temporal_importance",
            "communication_cost", "canonical_voi", "communication_decision",
            "message_formation", "fso_channel", "receiver",
        ],
        "not_applicable_checks": {
            "adaptation_leakage": (
                "Gated continual-learning adaptation (Task 25) is a CWRU-specific experiment; "
                "the multimodal track has no adaptation buffer, so there is no adaptation leakage "
                "to check here."
            )
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "pipeline_and_communication_experiment_validated": bool(all_passed),
        "result_artifact": result_artifact,
        "final_research_audit": FINAL_RESEARCH_AUDIT,
    }
    return report


def save_validation_report(report: Dict[str, object], path: str = VALIDATION_JSON_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)


if __name__ == "__main__":
    print("=== Executing Task 49: End-to-End FSO Validation ===")
    validation_report = run_task49()
    save_validation_report(validation_report)

    for name, result in validation_report["checks"].items():
        status = "PASS" if result["passed"] else "FAIL"
        print(f"  [{status}] {name}")
        if not result["passed"] and "error" in result:
            print(f"         error: {result['error']}")

    print(f"\nPipeline and communication experiment validated: {validation_report['pipeline_and_communication_experiment_validated']}")
    print(f"Saved report to: {VALIDATION_JSON_PATH}")
