"""Tests for the Task 50 edge benchmark.

Pure metric functions are checked against hand-computed values. The replay loop is checked with a
fake runtime (so accounting and overflow logic are tested without TensorFlow or hardware). One
integration test replays real saved windows and is skipped where the demo files are absent.
Nothing here needs a Raspberry Pi.
"""

import os
import time

import numpy as np
import pytest

from src.edge import benchmark as bm

DEMO = os.path.join("data", "edge_demo", "windows.npz")
REFERENCE = os.path.join("data", "edge_demo", "offline_reference.csv")


# ---------------- metric calculations ----------------


def test_latency_stats_known_values():
    s = bm.latency_stats(list(range(1, 101)))  # 1..100 ms
    assert s["n"] == 100 and s["mean_ms"] == 50.5 and s["median_ms"] == 50.5
    assert s["max_ms"] == 100 and s["min_ms"] == 1
    assert s["p95_ms"] == pytest.approx(95.05) and s["p99_ms"] == pytest.approx(99.01)


def test_latency_stats_empty():
    assert bm.latency_stats([]) == {"n": 0}


def test_linear_slope():
    assert bm.linear_slope([0, 1, 2, 3], [1, 3, 5, 7]) == pytest.approx(2.0)
    assert bm.linear_slope([0, 1], [1, 2]) is None  # too few points
    assert bm.linear_slope([5, 5, 5], [1, 2, 3]) is None  # no variation in x


def test_decode_throttled_bits():
    flags = bm.decode_throttled(0x50005)
    assert flags["now"]["under_voltage"] and flags["now"]["throttled"]
    assert not flags["now"]["arm_freq_capped"] and not flags["now"]["soft_temp_limit"]
    assert flags["since_boot"]["under_voltage"] and flags["since_boot"]["throttled"]
    assert bm.decode_throttled(None) is None


def _row(t, temp=None, freq=None, thr=None, rss=None):
    return {"t_s": t, "cpu_temp_c": temp, "cpu_freq_mhz": freq, "throttled_raw": thr, "rss_mb": rss}


def test_thermal_summary_trend_and_extremes():
    rows = [_row(0, 50.0), _row(60, 52.0), _row(120, 54.0), _row(180, 56.0)]  # +2 C per minute
    t = bm.thermal_summary(rows)["temperature_c"]
    assert t["initial"] == 50.0 and t["maximum"] == 56.0 and t["final"] == 56.0
    assert t["trend_c_per_min"] == pytest.approx(2.0)


def test_throttle_summary_detects_active_flag_and_new_sticky_flag():
    rows = [_row(0, thr=0x0, freq=2400.0), _row(5, thr=0x4, freq=1500.0), _row(10, thr=0x40004, freq=1500.0)]
    s = bm.throttle_summary(rows)
    assert s["any_throttle_flag_active_at_a_sample"] is True
    assert s["n_samples_with_active_flag"] == 2
    assert s["new_since_boot_flags_during_run"] is True
    assert s["min_cpu_freq_mhz"] == 1500.0


def test_throttle_sticky_flag_already_set_is_not_attributed_to_run():
    rows = [_row(0, thr=0x40000), _row(5, thr=0x40000)]
    s = bm.throttle_summary(rows)
    assert s["new_since_boot_flags_during_run"] is False
    assert s["any_throttle_flag_active_at_a_sample"] is False


def test_throttle_summary_accepts_float_bit_fields_from_csv_roundtrip():
    rows = [_row(0, thr=0.0), _row(5, thr=262148.0)]  # 0x40004 as read back from a CSV
    s = bm.throttle_summary(rows)
    assert s["any_throttle_flag_active_at_a_sample"] is True and s["throttled_raw_last"] == "0x40004"


def test_bucket_table_groups_by_minute():
    t = np.array([5.0, 30.0, 65.0, 100.0])
    lat = np.array([10.0, 20.0, 30.0, 50.0])
    rows = [_row(10, temp=60.0, freq=2400.0), _row(70, temp=70.0, freq=2000.0)]
    table = bm.bucket_table(t, lat, rows)
    assert [b["n_windows"] for b in table] == [2, 2]
    assert table[0]["mean_latency_ms"] == 15.0 and table[1]["mean_latency_ms"] == 40.0
    assert table[0]["mean_temp_c"] == 60.0 and table[1]["max_freq_mhz"] == 2000.0


# ---------------- missing hardware metrics ----------------


def test_missing_hardware_metrics_are_unavailable_not_zero(tmp_path):
    missing = str(tmp_path / "nope")
    assert bm.read_cpu_temp_c(missing) is None
    assert bm.read_cpu_freq_mhz(missing) is None
    assert bm.read_rss_mb(missing) is None
    assert bm.read_cpu_times(missing) is None
    assert bm.read_fan_state(missing) is None
    rows = [_row(0), _row(2)]  # every metric None
    assert bm.thermal_summary(rows)["temperature_c"] == bm.UNAVAILABLE
    assert bm.throttle_summary(rows)["status"] == bm.UNAVAILABLE
    assert bm.summarize_metric(rows, "rss_mb") == bm.UNAVAILABLE


def test_sampler_records_rows_and_stops():
    sampler = bm.Sampler(interval_s=0.05, phase="t", extra=lambda: {"windows_done": 7})
    sampler.start()
    time.sleep(0.25)
    rows = sampler.stop()
    assert len(rows) >= 3 and all(r["phase"] == "t" and r["windows_done"] == 7 for r in rows)


# ---------------- observation, pending and parity accounting ----------------


def test_account_observations_invariants():
    ok = bm.account_observations({"BUFFERED": 3, "NOT_SENT": 2}, n_offered=7, n_skipped=2, n_processed=5)
    assert ok["offered_equals_processed_plus_skipped_plus_failed"] and ok["every_processed_window_has_one_action"]
    bad = bm.account_observations({"BUFFERED": 3}, n_offered=7, n_skipped=2, n_processed=5)
    assert not bad["every_processed_window_has_one_action"]
    bad2 = bm.account_observations({"BUFFERED": 5}, n_offered=9, n_skipped=2, n_processed=5)
    assert not bad2["offered_equals_processed_plus_skipped_plus_failed"]


def test_pending_accounting_balance_and_mismatch():
    ok = bm.pending_accounting({"BUFFERED": 8, "DEFERRED": 4}, 10, 2, 10, 11)
    assert ok["kept_equals_pending_plus_evicted"] and ok["overflow_occurred"]
    bad = bm.pending_accounting({"BUFFERED": 8}, 5, 0, 10, None)
    assert not bad["kept_equals_pending_plus_evicted"] and not bad["overflow_occurred"]


def _ref(**over):
    base = {"predicted_class": 1, "decision": "BUFFER", "novelty": 0.5, "uncertainty": 0.1, "temporal_importance": 0.2, "voi_score": 0.3}
    base.update(over)
    return {("cfg", "o1"): base}


def _rec(**over):
    base = {"observation_id": "o1", "predicted_class": 1, "decision": "BUFFER", "novelty": 0.5, "uncertainty": 0.1, "temporal_importance": 0.2, "voi_score": 0.3}
    base.update(over)
    return base


def test_parity_passes_within_tolerance_and_fails_beyond():
    t = bm.ParityTracker("cfg", _ref())
    t.update(_rec(novelty=0.5 + 5e-7))
    assert t.result()["passed"]
    t = bm.ParityTracker("cfg", _ref())
    t.update(_rec(novelty=0.5 + 1e-3))
    r = t.result()
    assert not r["passed"] and r["n_score_outside_tolerance"] == 1


def test_parity_fails_on_class_decision_or_unknown_id():
    t = bm.ParityTracker("cfg", _ref())
    t.update(_rec(predicted_class=2))
    t.update(_rec(decision="SUMMARY"))
    t.update(_rec(observation_id="other"))
    r = t.result()
    assert r["n_class_mismatch"] == 1 and r["n_decision_mismatch"] == 1 and r["n_id_not_in_reference"] == 1
    assert not r["passed"]


def test_parity_nan_handling():
    nan = float("nan")
    t = bm.ParityTracker("cfg", _ref(voi_score=nan, decision="UNDEFINED_RELEVANCE"))
    t.update(_rec(voi_score=nan, decision="UNDEFINED_RELEVANCE"))
    assert t.result()["passed"]
    t = bm.ParityTracker("cfg", _ref(voi_score=nan, decision="UNDEFINED_RELEVANCE"))
    t.update(_rec(voi_score=0.3, decision="UNDEFINED_RELEVANCE"))  # NaN expected, number produced
    assert not t.result()["passed"]


def test_parity_with_nothing_compared_does_not_pass():
    assert not bm.ParityTracker("cfg", _ref()).result()["passed"]


# ---------------- replay loop with a fake runtime (overflow accounting) ----------------


class FakeRuntime:
    modalities = ("vibration",)
    max_pending = 3

    def __init__(self, config):
        self.pending, self.pending_dropped_for_capacity = [], 0

    def reset(self):
        pass

    def process_window(self, observation_id=None, **_):
        if len(self.pending) >= self.max_pending:
            self.pending.pop(0)
            self.pending_dropped_for_capacity += 1
        self.pending.append(observation_id)
        return {
            "observation_id": observation_id, "predicted_class": 0, "decision": "BUFFER", "action": "BUFFERED",
            "novelty": 0.1, "uncertainty": 0.1, "temporal_importance": 0.0, "voi_score": 0.3, "latency_ms": 1.0,
        }


def _fake_data(n=5):
    return {
        "observation_id": np.array([f"o{i}" for i in range(n)]),
        "condition_code": np.array(["c"] * n),
        "window_index": np.arange(n),
        "vibration": np.zeros((n, 4, 4), np.float32),
        "current": np.zeros((n, 4, 3), np.float32),
        "temperature_mean": np.zeros((n, 2), np.float32),
        "has_current": np.ones(n, bool),
        "has_temperature": np.ones(n, bool),
    }


def test_replay_loop_records_overflow_and_balances_accounting():
    reference = {
        ("cfg", f"o{i}"): {"predicted_class": 0, "decision": "BUFFER", "novelty": 0.1, "uncertainty": 0.1,
                           "temporal_importance": 0.0, "voi_score": 0.3}
        for i in range(5)
    }
    out = bm.replay_loop(_fake_data(), "cfg", duration_s=60, reference=reference, sample_interval_s=0.05,
                         max_windows=23, runtime_factory=FakeRuntime)
    s = out["summary"]
    pend = s["pending_messages"]
    assert s["observations"]["processed"] == 23 and s["observations"]["offered_equals_processed_plus_skipped_plus_failed"]
    assert pend["overflow_occurred"] and pend["first_overflow_at_processed_window"] == 4
    assert pend["pending_at_end"] == 3 and pend["evicted_at_capacity"] == 20 and pend["kept_equals_pending_plus_evicted"]
    assert s["determinism"]["status"] == "passed" and s["determinism"]["repeat_windows_compared"] == 18
    assert s["parity_vs_offline"]["passed"] and s["exceptions"]["count"] == 0


class CrashingRuntime(FakeRuntime):
    def process_window(self, **kw):
        raise RuntimeError("boom")


def test_replay_loop_reports_exceptions_instead_of_hiding_them():
    out = bm.replay_loop(_fake_data(), "cfg", duration_s=60, reference={}, sample_interval_s=0.05,
                         runtime_factory=CrashingRuntime)
    s = out["summary"]
    assert s["exceptions"]["count"] == 10 and "boom" in s["exceptions"]["first"]
    assert s["observations"]["processed"] == 0 and not s["parity_vs_offline"]["passed"]
    assert s["observations"]["failed_with_exception"] == 10
    assert s["observations"]["offered_equals_processed_plus_skipped_plus_failed"]  # failures are accounted, not lost
    assert s["determinism"]["status"] == "not_evaluated"


def test_replay_loop_rejects_empty_windows_file_instead_of_looping_forever():
    with pytest.raises(ValueError):
        bm.replay_loop(_fake_data(0), "cfg", duration_s=60, reference={}, runtime_factory=FakeRuntime)


def test_replay_loop_max_windows_zero_processes_nothing():
    out = bm.replay_loop(_fake_data(), "cfg", duration_s=60, reference={}, sample_interval_s=0.05,
                         max_windows=0, runtime_factory=FakeRuntime)
    assert out["summary"]["observations"]["processed"] == 0


def test_short_run_reports_growth_and_drift_metrics_as_unavailable():
    out = bm.replay_loop(_fake_data(), "cfg", duration_s=60, reference={}, sample_interval_s=0.05,
                         max_windows=50, runtime_factory=FakeRuntime)
    s = out["summary"]
    assert s["memory"]["rss_growth_mb_per_min_after_120s"] == bm.UNAVAILABLE
    t = np.linspace(0.0, 60.0, 50)
    rows = [_row(x, temp=50.0 + x / 60.0) for x in np.linspace(0.0, 60.0, 10)]
    lt = bm.latency_vs_temperature(t, np.linspace(10.0, 20.0, 50), rows)
    assert lt["first_5_min_mean_ms"] == bm.UNAVAILABLE and lt["last_5_min_mean_ms"] == bm.UNAVAILABLE


def test_sampler_shares_the_callers_clock():
    t0 = time.perf_counter() - 100.0
    row = bm.Sampler(phase="t", t0=t0).sample_once()
    assert row["t_s"] >= 100.0 and row["unix_s"] > 0


def test_replay_loop_counts_windows_missing_a_modality():
    data = _fake_data()
    data["has_current"][:2] = False

    class NeedsCurrent(FakeRuntime):
        modalities = ("vibration", "motor_current")

    out = bm.replay_loop(data, "cfg", duration_s=60, reference={}, sample_interval_s=0.05, max_windows=3,
                         runtime_factory=NeedsCurrent)
    obs = out["summary"]["observations"]
    assert obs["skipped_missing_modality"] == 2 and obs["processed"] == 3 and obs["offered_equals_processed_plus_skipped_plus_failed"]


# ---------------- result structure on real windows (skipped without the demo files) ----------------


@pytest.mark.skipif(not (os.path.exists(DEMO) and os.path.exists(REFERENCE)), reason="demo windows / offline reference not present")
def test_real_windows_worker_result_structure_and_parity(tmp_path):
    summary = bm.run_worker("vibration_only", DEMO, REFERENCE, duration_s=60, out_dir=str(tmp_path), max_windows=120)
    for key in ("observations", "latency", "throughput_windows_per_s", "memory", "pending_messages", "determinism",
                "parity_vs_offline", "thermal", "throttling", "latency_vs_temperature", "per_minute", "exceptions"):
        assert key in summary
    assert summary["parity_vs_offline"]["passed"] is True
    assert summary["observations"]["processed"] == 120
    assert (tmp_path / "worker_vibration_only.json").exists()
    assert (tmp_path / "worker_vibration_only_timeseries.csv").exists()


# ---------------- the committed Pi artifact (skipped until it exists) ----------------

ARTIFACT = os.path.join(bm.DEFAULT_OUT_DIR, bm.ARTIFACT_NAME)


@pytest.mark.skipif(not os.path.exists(ARTIFACT), reason="Pi benchmark artifact not present")
def test_committed_pi_artifact_passes_every_validation_check():
    import json

    with open(ARTIFACT, "r", encoding="utf-8") as handle:
        art = json.load(handle)
    assert art["worker_errors"] == {} and set(art["configurations"]) == set(bm.CONFIGS)
    assert art["system"]["machine"] == "aarch64"
    for config, s in art["configurations"].items():
        assert s["elapsed_s"] >= s["duration_requested_s"], config
        assert s["exceptions"]["count"] == 0, config
        assert s["parity_vs_offline"]["passed"], config
        assert s["parity_vs_offline"]["score_tolerance"] == bm.SCORE_TOLERANCE, config  # tolerance not weakened
        assert s["determinism"]["passed"], config
        assert s["observations"]["offered_equals_processed_plus_skipped_plus_failed"], config
        assert s["observations"]["every_processed_window_has_one_action"], config
        assert s["pending_messages"]["kept_equals_pending_plus_evicted"], config
        temp = s["thermal"]["temperature_c"]
        assert temp == bm.UNAVAILABLE or temp["maximum"] > 0, config  # missing is "unavailable", never 0
    assert os.path.exists(os.path.join(bm.DEFAULT_OUT_DIR, bm.TIMESERIES_NAME))
