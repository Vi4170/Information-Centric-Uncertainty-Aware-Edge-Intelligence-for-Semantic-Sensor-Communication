"""Task 50 -- long-duration performance and thermal benchmark of the edge runtime.

Replays the existing REAL demo windows (src.edge.make_demo_windows) through the
unchanged EdgeRuntime, back to back for a fixed duration per sensor configuration,
while a background sampler records temperature, CPU frequency, throttling flags,
CPU utilisation and memory. Nothing is simulated or generated: every observation is
a real saved sensor window, no model, preprocessing, VoI weight, threshold or
decision logic is changed.

What this measures: sustained execution of the runtime at maximum rate (windows are
offered as fast as they can be processed). It is NOT a real-time test: there is no
acquisition, no arrival schedule, no deadline queue, and no concurrent load. The
share of windows slower than one window's duration is reported only as a descriptive
statistic.

Each configuration runs in its own worker process so peak memory and memory growth
are per configuration. The orchestrator runs an idle baseline, the four workers with
idle cool-down phases between them, and merges everything into one JSON artifact and
one time-series CSV. Metrics the machine does not expose are reported as
"unavailable", never as zero.

    python -m src.edge.benchmark --build-reference           # laptop: expected values
    python -m src.edge.benchmark --run --duration 900        # on the Pi
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

UNAVAILABLE = "unavailable"
DEFAULT_WINDOWS = os.path.join("data", "edge_demo", "windows.npz")
DEFAULT_REFERENCE = os.path.join("data", "edge_demo", "offline_reference.csv")
DEFAULT_OUT_DIR = os.path.join("results", "edge")
ARTIFACT_NAME = "pi5_long_duration_benchmark.json"
TIMESERIES_NAME = "pi5_long_duration_timeseries.csv"
CONFIGS = ("vibration_only", "vibration_current", "vibration_temperature", "vibration_current_temperature")

# Parity tolerance: float32 scores differ from the offline batch run by < 5e-7 (measured in the
# deployment task); 1e-5 leaves a 20x margin and still catches any real change. Classes, decisions
# and observation ids must match exactly.
SCORE_TOLERANCE = 1e-5
SCORE_FIELDS = ("novelty", "uncertainty", "temporal_importance", "voi_score")

THERMAL_ZONE = "/sys/class/thermal/thermal_zone0/temp"
CPU_FREQ = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
COOLING_GLOB_DIR = "/sys/class/thermal"
THROTTLE_NOW = {0: "under_voltage", 1: "arm_freq_capped", 2: "throttled", 3: "soft_temp_limit"}
THROTTLE_STICKY = {16: "under_voltage", 17: "arm_freq_capped", 18: "throttled", 19: "soft_temp_limit"}


# ---------------------------------------------------------------------------
# Readers for hardware metrics. Each returns None when the metric cannot be read.
# ---------------------------------------------------------------------------


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return None


def read_cpu_temp_c(path: str = THERMAL_ZONE) -> Optional[float]:
    raw = _read_text(path)
    try:
        return int(raw) / 1000.0 if raw is not None else None
    except ValueError:
        return None


def read_cpu_freq_mhz(path: str = CPU_FREQ) -> Optional[float]:
    raw = _read_text(path)
    try:
        return int(raw) / 1000.0 if raw is not None else None
    except ValueError:
        return None


def read_throttled() -> Optional[int]:
    """Raw `vcgencmd get_throttled` bit field, or None if the command is unavailable."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or "=" not in out.stdout:
        return None
    try:
        return int(out.stdout.strip().split("=", 1)[1], 16)
    except ValueError:
        return None


def decode_throttled(value: Optional[int]) -> Optional[Dict[str, Dict[str, bool]]]:
    if value is None:
        return None
    return {
        "now": {name: bool(value >> bit & 1) for bit, name in THROTTLE_NOW.items()},
        "since_boot": {name: bool(value >> bit & 1) for bit, name in THROTTLE_STICKY.items()},
    }


def read_rss_mb(status_path: str = "/proc/self/status") -> Optional[float]:
    raw = _read_text(status_path)
    if raw is None:
        return None
    for line in raw.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def read_peak_rss_mb(status_path: str = "/proc/self/status") -> Optional[float]:
    raw = _read_text(status_path)
    if raw is None:
        return None
    for line in raw.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return None


def read_cpu_times(path: str = "/proc/stat") -> Optional[Tuple[float, float]]:
    """(busy, total) jiffies across all cores."""
    raw = _read_text(path)
    if raw is None:
        return None
    fields = [float(x) for x in raw.splitlines()[0].split()[1:]]
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0.0)
    total = sum(fields)
    return total - idle, total


def read_fan_state(base: str = COOLING_GLOB_DIR) -> Optional[int]:
    """Current state of a fan cooling device (Pi 5 'pwm-fan'), or None if none is exposed."""
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return None
    for name in names:
        if name.startswith("cooling_device") and "fan" in (_read_text(os.path.join(base, name, "type")) or ""):
            raw = _read_text(os.path.join(base, name, "cur_state"))
            return int(raw) if raw is not None and raw.lstrip("-").isdigit() else None
    return None


def system_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "device_model": (_read_text("/proc/device-tree/model") or UNAVAILABLE).replace("\x00", ""),
        "cpu_count": os.cpu_count(),
        "cpu_max_freq_mhz": (lambda v: int(v) / 1000.0 if v and v.isdigit() else UNAVAILABLE)(
            _read_text("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        ),
        "cpu_governor": _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or UNAVAILABLE,
        "loadavg_at_start": _read_text("/proc/loadavg") or UNAVAILABLE,
        "fan_cooling_device_exposed": read_fan_state() is not None,
        "ambient_temperature": "not measured",
    }
    meminfo = _read_text("/proc/meminfo")
    info["mem_total_mb"] = (
        round(int(meminfo.splitlines()[0].split()[1]) / 1024.0, 1) if meminfo else UNAVAILABLE
    )
    for module in ("tensorflow", "keras", "numpy", "pandas", "scipy"):
        try:
            info[f"{module}_version"] = __import__(module).__version__
        except Exception:  # noqa: BLE001 -- version lookup is informational only
            info[f"{module}_version"] = UNAVAILABLE
    return info


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


class Sampler(threading.Thread):
    """Records one row of hardware metrics every `interval_s` until stopped."""

    def __init__(
        self,
        interval_s: float = 2.0,
        phase: str = "",
        extra: Optional[Callable[[], Dict[str, object]]] = None,
        t0: Optional[float] = None,
    ):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.phase = phase
        self.extra = extra
        self.rows: List[Dict[str, object]] = []
        self._halt = threading.Event()
        # t0 lets the caller share one clock with its own timestamps (perf_counter based).
        self._t0 = time.perf_counter() if t0 is None else t0
        self._last_cpu = read_cpu_times()
        self._last_proc = (time.perf_counter(), time.process_time())
        self._last_throttle_poll = float("-inf")
        self._throttled: Optional[int] = None

    def sample_once(self) -> Dict[str, object]:
        now = time.perf_counter()
        cpu = read_cpu_times()
        system_busy = None
        if cpu is not None and self._last_cpu is not None and cpu[1] > self._last_cpu[1]:
            system_busy = 100.0 * (cpu[0] - self._last_cpu[0]) / (cpu[1] - self._last_cpu[1])
        self._last_cpu = cpu

        proc_now = time.process_time()
        wall = now - self._last_proc[0]
        proc_cpu = 100.0 * (proc_now - self._last_proc[1]) / wall if wall > 0 else None
        self._last_proc = (now, proc_now)

        if now - self._last_throttle_poll >= 5.0:  # also when vcgencmd is missing: at most one try per 5 s
            self._throttled = read_throttled()
            self._last_throttle_poll = now

        row: Dict[str, object] = {
            "t_s": round(now - self._t0, 3),
            "unix_s": round(time.time(), 3),
            "phase": self.phase,
            "cpu_temp_c": read_cpu_temp_c(),
            "cpu_freq_mhz": read_cpu_freq_mhz(),
            "throttled_raw": self._throttled,
            "system_cpu_busy_pct": system_busy,
            "process_cpu_pct": proc_cpu,
            "rss_mb": read_rss_mb(),
            "fan_state": read_fan_state(),
        }
        if self.extra is not None:
            row.update(self.extra())
        return row

    def run(self) -> None:
        while not self._halt.wait(self.interval_s):
            self.rows.append(self.sample_once())

    def stop(self) -> List[Dict[str, object]]:
        self._halt.set()
        self.join(timeout=10)
        self.rows.append(self.sample_once())
        return self.rows


# ---------------------------------------------------------------------------
# Metric calculations (pure functions)
# ---------------------------------------------------------------------------


def latency_stats(values_ms: Sequence[float]) -> Dict[str, object]:
    v = np.asarray(values_ms, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean_ms": float(v.mean()),
        "median_ms": float(np.median(v)),
        "p95_ms": float(np.percentile(v, 95)),
        "p99_ms": float(np.percentile(v, 99)),
        "max_ms": float(v.max()),
        "min_ms": float(v.min()),
        "std_ms": float(v.std()),
    }


def linear_slope(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Least-squares slope dy/dx, or None with fewer than 3 points / no variation in x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.ptp(x) == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def series(rows: List[Dict[str, object]], key: str) -> Tuple[np.ndarray, np.ndarray]:
    pairs = [(r["t_s"], r[key]) for r in rows if r.get(key) is not None]
    if not pairs:
        return np.empty(0), np.empty(0)
    t, y = zip(*pairs)
    return np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)


def summarize_metric(rows: List[Dict[str, object]], key: str) -> object:
    t, y = series(rows, key)
    if y.size == 0:
        return UNAVAILABLE
    return {"first": float(y[0]), "last": float(y[-1]), "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean())}


def thermal_summary(rows: List[Dict[str, object]]) -> Dict[str, object]:
    t, temp = series(rows, "cpu_temp_c")
    if temp.size == 0:
        return {"temperature_c": UNAVAILABLE}
    slope = linear_slope(t / 60.0, temp)
    return {
        "temperature_c": {
            "initial": float(temp[0]),
            "maximum": float(temp.max()),
            "final": float(temp[-1]),
            "mean": float(temp.mean()),
            "trend_c_per_min": slope,
            "n_samples": int(temp.size),
        }
    }


def throttle_summary(rows: List[Dict[str, object]]) -> Dict[str, object]:
    # int(): rows re-read from the time-series CSV carry the bit field as a float.
    raw = [int(r["throttled_raw"]) for r in rows if r.get("throttled_raw") is not None]
    if not raw:
        return {"status": UNAVAILABLE}
    now_bits = 0xF
    sticky_bits = 0xF0000
    any_now = any(v & now_bits for v in raw)
    first, last = raw[0], raw[-1]
    new_sticky = (last & sticky_bits) & ~(first & sticky_bits)
    freq_t, freq = series(rows, "cpu_freq_mhz")
    return {
        "status": "measured",
        "throttled_raw_first": hex(first),
        "throttled_raw_last": hex(last),
        "any_throttle_flag_active_at_a_sample": bool(any_now),
        "n_samples_with_active_flag": int(sum(1 for v in raw if v & now_bits)),
        "flags_first": decode_throttled(first),
        "flags_last": decode_throttled(last),
        "new_since_boot_flags_during_run": bool(new_sticky),
        "min_cpu_freq_mhz": float(freq.min()) if freq.size else UNAVAILABLE,
        "note": (
            "Active flags are sampled every 5 s, so a shorter event could be missed. 'since_boot' flags are "
            "cumulative since power-on: if one was already set at the start it cannot be attributed to this run. "
            "min_cpu_freq_mhz covers idle samples too: the 'ondemand' governor lowers the clock when idle, so a "
            "value below the maximum is not by itself throttling; compare the under-load frequency per configuration."
        ),
    }


def bucket_table(
    window_t_s: np.ndarray, latency_ms: np.ndarray, rows: List[Dict[str, object]], bucket_s: float = 60.0
) -> List[Dict[str, object]]:
    """Per-bucket latency next to the temperature and frequency seen in that bucket."""
    if window_t_s.size == 0:
        return []
    table = []
    n_buckets = int(window_t_s.max() // bucket_s) + 1
    for b in range(n_buckets):
        lo, hi = b * bucket_s, (b + 1) * bucket_s
        mask = (window_t_s >= lo) & (window_t_s < hi)
        if not mask.any():
            continue
        entry: Dict[str, object] = {
            "minute": b,
            "n_windows": int(mask.sum()),
            "mean_latency_ms": float(latency_ms[mask].mean()),
            "p95_latency_ms": float(np.percentile(latency_ms[mask], 95)),
        }
        in_bucket = [r for r in rows if lo <= r["t_s"] < hi]
        for key, label in (("cpu_temp_c", "temp_c"), ("cpu_freq_mhz", "freq_mhz")):
            vals = [r[key] for r in in_bucket if r.get(key) is not None]
            entry[f"mean_{label}"] = float(np.mean(vals)) if vals else UNAVAILABLE
            entry[f"max_{label}"] = float(np.max(vals)) if vals else UNAVAILABLE
        table.append(entry)
    return table


def latency_vs_temperature(
    window_t_s: np.ndarray, latency_ms: np.ndarray, rows: List[Dict[str, object]]
) -> Dict[str, object]:
    """Descriptive only. Time and temperature move together, so this cannot separate a thermal effect
    from any other change over time."""
    t, temp = series(rows, "cpu_temp_c")
    if temp.size < 3 or window_t_s.size < 10:
        return {"status": UNAVAILABLE}
    temp_at_window = np.interp(window_t_s, t, temp)
    out: Dict[str, object] = {"status": "measured"}
    if np.ptp(temp_at_window) > 0 and np.ptp(latency_ms) > 0:
        from scipy.stats import spearmanr

        rho, p_value = spearmanr(temp_at_window, latency_ms)
        out["spearman_rho"] = float(rho)
        out["spearman_p"] = float(p_value)
    else:
        out["spearman_rho"] = None
    lo_cut, hi_cut = np.percentile(temp_at_window, [25, 75])
    cool, hot = latency_ms[temp_at_window <= lo_cut], latency_ms[temp_at_window >= hi_cut]
    out["coolest_quartile"] = {"temp_max_c": float(lo_cut), **latency_stats(cool)} if cool.size else None
    out["hottest_quartile"] = {"temp_min_c": float(hi_cut), **latency_stats(hot)} if hot.size else None
    five = 300.0
    if window_t_s.max() < 2 * five:  # shorter runs would compare overlapping windows
        out["first_5_min_mean_ms"] = out["last_5_min_mean_ms"] = UNAVAILABLE
        return out
    first, last = latency_ms[window_t_s < five], latency_ms[window_t_s >= window_t_s.max() - five]
    out["first_5_min_mean_ms"] = float(first.mean())
    out["last_5_min_mean_ms"] = float(last.mean())
    return out


# ---------------------------------------------------------------------------
# Parity against the offline results
# ---------------------------------------------------------------------------


def load_reference(path: str) -> Dict[Tuple[str, str], Dict[str, object]]:
    ref: Dict[Tuple[str, str], Dict[str, object]] = {}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ref[(row["fusion_config"], row["observation_id"])] = {
                "predicted_class": int(row["predicted_class"]),
                "decision": row["decision"],
                **{f: (float(row[f]) if row[f] != "" else float("nan")) for f in SCORE_FIELDS},
            }
    return ref


class ParityTracker:
    """Compares each processed record with the offline result for the same observation id."""

    def __init__(self, config: str, reference: Dict[Tuple[str, str], Dict[str, object]], tolerance: float = SCORE_TOLERANCE):
        self.config, self.reference, self.tolerance = config, reference, tolerance
        self.n_compared = 0
        self.n_id_not_in_reference = 0
        self.n_class_mismatch = 0
        self.n_decision_mismatch = 0
        self.n_score_outside_tolerance = 0
        self.max_abs_diff = {f: 0.0 for f in SCORE_FIELDS}

    def update(self, record: Dict[str, object]) -> None:
        expected = self.reference.get((self.config, str(record["observation_id"])))
        if expected is None:
            self.n_id_not_in_reference += 1
            return
        self.n_compared += 1
        if int(record["predicted_class"]) != expected["predicted_class"]:
            self.n_class_mismatch += 1
        if record["decision"] != expected["decision"]:
            self.n_decision_mismatch += 1
        outside = False
        for field in SCORE_FIELDS:
            got, want = float(record[field]), float(expected[field])
            if np.isnan(got) and np.isnan(want):
                continue
            if np.isnan(got) != np.isnan(want):
                outside = True
                self.max_abs_diff[field] = float("inf")
                continue
            diff = abs(got - want)
            self.max_abs_diff[field] = max(self.max_abs_diff[field], diff)
            outside = outside or diff > self.tolerance
        self.n_score_outside_tolerance += int(outside)

    def result(self) -> Dict[str, object]:
        passed = (
            self.n_compared > 0
            and self.n_id_not_in_reference == 0
            and self.n_class_mismatch == 0
            and self.n_decision_mismatch == 0
            and self.n_score_outside_tolerance == 0
        )
        return {
            "passed": bool(passed),
            "score_tolerance": self.tolerance,
            "n_compared": self.n_compared,
            "n_id_not_in_reference": self.n_id_not_in_reference,
            "n_class_mismatch": self.n_class_mismatch,
            "n_decision_mismatch": self.n_decision_mismatch,
            "n_score_outside_tolerance": self.n_score_outside_tolerance,
            "max_abs_diff": self.max_abs_diff,
        }


def build_reference(windows_path: str, results_csv: str, out_path: str) -> int:
    """Offline expected values for every (config, demo observation id). Laptop-side helper."""
    import pandas as pd

    ids = set(np.load(windows_path)["observation_id"].astype(str))
    cols = ["fusion_config", "observation_id", "predicted_class", "decision", *SCORE_FIELDS]
    df = pd.read_csv(results_csv, usecols=cols)
    df = df[df["observation_id"].isin(ids)]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.9g")
    return len(df)


# ---------------------------------------------------------------------------
# Worker: one configuration, one process
# ---------------------------------------------------------------------------


def account_observations(
    records_by_action: Dict[str, int], n_offered: int, n_skipped: int, n_processed: int, n_failed: int = 0
) -> Dict[str, object]:
    """Every offered window is processed, skipped for a missing modality, or failed with an exception;
    every processed window has exactly one action."""
    action_total = sum(records_by_action.values())
    return {
        "offered": n_offered,
        "processed": n_processed,
        "skipped_missing_modality": n_skipped,
        "failed_with_exception": n_failed,
        "action_counts": records_by_action,
        "offered_equals_processed_plus_skipped_plus_failed": n_offered == n_processed + n_skipped + n_failed,
        "every_processed_window_has_one_action": action_total == n_processed,
    }


def pending_accounting(action_counts: Dict[str, int], pending_final: int, dropped_for_capacity: int, max_pending: int, first_overflow_window: Optional[int]) -> Dict[str, object]:
    """Kept messages (BUFFERED + DEFERRED) must equal what is still pending plus what was evicted at the cap."""
    kept = action_counts.get("BUFFERED", 0) + action_counts.get("DEFERRED", 0)
    return {
        "max_pending": max_pending,
        "messages_kept": kept,
        "pending_at_end": pending_final,
        "evicted_at_capacity": dropped_for_capacity,
        "overflow_occurred": dropped_for_capacity > 0,
        "first_overflow_at_processed_window": first_overflow_window,
        "kept_equals_pending_plus_evicted": kept == pending_final + dropped_for_capacity,
        "note": "Evicted messages are counted, never silent. No retry was attempted during the benchmark.",
    }


def _identity(record: Dict[str, object]) -> Tuple:
    """Deterministic fields of a record (channel outcomes depend on the running index, so they are excluded)."""

    def clean(v: float):
        return None if np.isnan(v) else float(v)

    return (
        str(record["observation_id"]), int(record["predicted_class"]), str(record["decision"]),
        *(clean(float(record[f])) for f in SCORE_FIELDS),
    )


def replay_loop(
    data,
    config: str,
    duration_s: float,
    reference: Dict[Tuple[str, str], Dict[str, object]],
    sample_interval_s: float = 2.0,
    max_windows: Optional[int] = None,
    runtime_factory: Optional[Callable[[str], object]] = None,
) -> Dict[str, object]:
    """Replay the saved windows in a loop for `duration_s` seconds and measure everything."""
    from src.multimodal_pipeline import observation_schema as schema

    if runtime_factory is None:
        from src.edge.runtime import EdgeRuntime

        runtime_factory = EdgeRuntime
    runtime = runtime_factory(config)
    needs_current = "motor_current" in runtime.modalities
    needs_temp = "temperature" in runtime.modalities
    n_total = len(data["observation_id"])
    if n_total == 0:
        raise ValueError("windows file holds no observations")

    progress = {"done": 0}
    t0 = time.perf_counter()  # one clock for the sampler rows and the window timestamps
    sampler = Sampler(
        interval_s=sample_interval_s,
        phase=config,
        extra=lambda: {"pending_messages": len(runtime.pending), "windows_done": progress["done"]},
        t0=t0,
    )
    parity = ParityTracker(config, reference)
    first_pass: Dict[int, Tuple] = {}
    repeat_compared = repeat_mismatch = 0
    action_counts: Dict[str, int] = {}
    latencies: List[float] = []
    stamps: List[float] = []
    n_skipped = n_offered = 0
    n_exceptions, first_error = 0, None
    first_overflow_window: Optional[int] = None
    first_overflow_t: Optional[float] = None
    seen_dropped = 0
    passes = 0

    sampler.start()
    stop = False
    while not stop:
        runtime.reset()
        prev_condition = None
        for i in range(n_total):
            if time.perf_counter() - t0 >= duration_s or (max_windows is not None and len(latencies) >= max_windows):
                stop = True
                break
            n_offered += 1
            condition = str(data["condition_code"][i])
            if condition != prev_condition:
                runtime.reset()
                prev_condition = condition
            if (needs_current and not bool(data["has_current"][i])) or (needs_temp and not bool(data["has_temperature"][i])):
                n_skipped += 1
                continue
            try:
                record = runtime.process_window(
                    vibration=data["vibration"][i],
                    current=data["current"][i] if needs_current else None,
                    temperature_mean=data["temperature_mean"][i] if needs_temp else None,
                    observation_id=str(data["observation_id"][i]),
                    sequence_index=int(data["window_index"][i]),
                )
            except Exception as exc:  # noqa: BLE001 -- a benchmark must report a crash, not hide it
                n_exceptions += 1
                first_error = first_error or repr(exc)
                if n_exceptions >= 10:
                    stop = True
                    break
                continue
            now = time.perf_counter() - t0
            latencies.append(float(record["latency_ms"]))
            stamps.append(now)
            progress["done"] = len(latencies)
            action_counts[record["action"]] = action_counts.get(record["action"], 0) + 1
            parity.update(record)

            identity = _identity(record)
            if i in first_pass:
                repeat_compared += 1
                repeat_mismatch += int(identity != first_pass[i])
            else:
                first_pass[i] = identity

            if runtime.pending_dropped_for_capacity > seen_dropped:
                seen_dropped = runtime.pending_dropped_for_capacity
                if first_overflow_window is None:
                    first_overflow_window, first_overflow_t = len(latencies), now
        else:
            passes += 1
    elapsed = time.perf_counter() - t0
    rows = sampler.stop()
    peak_rss = read_peak_rss_mb()

    lat = np.asarray(latencies)
    ts = np.asarray(stamps)
    window_ms = schema.WINDOW_DURATION_SECONDS * 1000.0
    rss_t, rss = series(rows, "rss_mb")
    after_warm = rss_t >= 120.0
    after_cap = rss_t >= first_overflow_t if first_overflow_t is not None else np.zeros(rss_t.shape, dtype=bool)

    summary = {
        "configuration": config,
        "duration_requested_s": duration_s,
        "elapsed_s": round(elapsed, 3),
        "complete_passes_over_demo_windows": passes,
        "observations": account_observations(action_counts, n_offered, n_skipped, len(latencies), n_exceptions),
        "latency": latency_stats(lat),
        "first_window_ms": float(lat[0]) if lat.size else None,
        "max_ms_excluding_first_20_windows": float(lat[20:].max()) if lat.size > 20 else None,
        "throughput_windows_per_s": float(len(lat) / elapsed) if elapsed > 0 else None,
        "window_duration_ms": window_ms,
        "share_of_windows_slower_than_one_window_duration": float((lat > window_ms).mean()) if lat.size else None,
        "mean_latency_as_fraction_of_window_duration": float(lat.mean() / window_ms) if lat.size else None,
        "realtime_note": "Descriptive only. No arrival schedule, deadline queue or concurrent load was tested.",
        "cpu": {
            "process_cpu_pct": summarize_metric(rows, "process_cpu_pct"),
            "system_cpu_busy_pct": summarize_metric(rows, "system_cpu_busy_pct"),
            "cpu_count": os.cpu_count(),
            "note": "process_cpu_pct can exceed 100 (multi-threaded: 100 = one core).",
        },
        "memory": {
            "peak_rss_mb": peak_rss if peak_rss is not None else UNAVAILABLE,
            "rss_mb": summarize_metric(rows, "rss_mb"),
            "rss_growth_mb_per_min_after_120s": _or_unavailable(linear_slope(rss_t[after_warm] / 60.0, rss[after_warm])),
            "rss_growth_mb_per_min_after_pending_cap_reached": _or_unavailable(
                linear_slope(rss_t[after_cap] / 60.0, rss[after_cap])
            ),
        },
        "pending_messages": pending_accounting(
            action_counts, len(runtime.pending), runtime.pending_dropped_for_capacity,
            runtime.max_pending, first_overflow_window,
        ),
        "exceptions": {"count": n_exceptions, "first": first_error},
        "determinism": {
            "repeat_windows_compared": repeat_compared,
            "repeat_windows_differing_from_first_pass": repeat_mismatch,
            "status": "not_evaluated" if repeat_compared == 0 else ("passed" if repeat_mismatch == 0 else "failed"),
            "passed": (repeat_mismatch == 0) if repeat_compared > 0 else None,
            "fields": "observation_id, predicted_class, decision, " + ", ".join(SCORE_FIELDS),
        },
        "parity_vs_offline": parity.result(),
        "thermal": thermal_summary(rows),
        "throttling": throttle_summary(rows),
        "cpu_freq_mhz": summarize_metric(rows, "cpu_freq_mhz"),
        "fan_state": summarize_metric(rows, "fan_state"),
        "latency_vs_temperature": latency_vs_temperature(ts, lat, rows),
        "per_minute": bucket_table(ts, lat, rows),
    }
    return {"summary": summary, "timeseries": rows}


def _or_unavailable(value: object) -> object:
    return UNAVAILABLE if value is None else value


def run_worker(
    config: str,
    windows_path: str,
    reference_path: str,
    duration_s: float,
    out_dir: str,
    sample_interval_s: float = 2.0,
    max_windows: Optional[int] = None,
) -> Dict[str, object]:
    data = np.load(windows_path, allow_pickle=False)
    result = replay_loop(
        data, config, duration_s, load_reference(reference_path),
        sample_interval_s=sample_interval_s, max_windows=max_windows,
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"worker_{config}.json"), "w", encoding="utf-8") as handle:
        json.dump(result["summary"], handle, indent=2, default=str)
    write_timeseries(os.path.join(out_dir, f"worker_{config}_timeseries.csv"), result["timeseries"])
    return result["summary"]


TIMESERIES_COLUMNS = [
    "phase", "t_s", "unix_s", "cpu_temp_c", "cpu_freq_mhz", "throttled_raw", "system_cpu_busy_pct",
    "process_cpu_pct", "rss_mb", "fan_state", "pending_messages", "windows_done",
]


def write_timeseries(path: str, rows: List[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIMESERIES_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in TIMESERIES_COLUMNS})


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def idle_phase(label: str, seconds: float, interval_s: float = 2.0) -> List[Dict[str, object]]:
    sampler = Sampler(interval_s=interval_s, phase=label)
    sampler.start()
    time.sleep(seconds)
    return sampler.stop()


def run_all(
    windows_path: str,
    reference_path: str,
    duration_s: float,
    out_dir: str,
    idle_s: float,
    work_dir: str,
    configs: Sequence[str] = CONFIGS,
    max_windows: Optional[int] = None,
) -> Dict[str, object]:
    started = time.time()
    info = system_info()
    all_rows: List[Dict[str, object]] = []
    per_config: Dict[str, object] = {}
    errors: Dict[str, str] = {}

    def add(rows: List[Dict[str, object]]) -> None:
        # Real wall-clock timeline: gaps such as worker start-up and model loading stay visible.
        for row in rows:
            row = dict(row)
            row["t_s"] = round(row["unix_s"] - started, 3)
            all_rows.append(row)

    add(idle_phase("idle_baseline", idle_s))
    for i, config in enumerate(configs):
        cmd = [
            sys.executable, "-m", "src.edge.benchmark", "--worker", config, "--windows", windows_path,
            "--reference", reference_path, "--duration", str(duration_s), "--work-dir", work_dir,
        ]
        if max_windows is not None:
            cmd += ["--max-windows", str(max_windows)]
        env = dict(os.environ, MPLBACKEND="Agg", TF_CPP_MIN_LOG_LEVEL="2")
        summary_path = os.path.join(work_dir, f"worker_{config}.json")
        try:
            # A stuck worker must not lose the configurations that already finished.
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=duration_s + 600)
        except subprocess.TimeoutExpired:
            errors[config] = f"worker timed out after {duration_s + 600:.0f} s"
        else:
            if proc.returncode != 0 or not os.path.exists(summary_path):
                errors[config] = (proc.stderr or proc.stdout)[-2000:]
        if config not in errors:
            with open(summary_path, "r", encoding="utf-8") as handle:
                per_config[config] = json.load(handle)
            with open(os.path.join(work_dir, f"worker_{config}_timeseries.csv"), "r", encoding="utf-8", newline="") as handle:
                rows = []
                for r in csv.DictReader(handle):
                    rows.append({k: (None if v == "" else (v if k == "phase" else float(v))) for k, v in r.items()})
                add(rows)
        if i < len(configs) - 1:
            add(idle_phase(f"cooldown_after_{config}", idle_s))
    add(idle_phase("final_cooldown", idle_s))

    artifact = {
        "task": 50,
        "title": "Raspberry Pi long-duration performance and thermal benchmark",
        "measured_on": "Raspberry Pi (hardware in 'system'); not laptop measurements",
        "system": info,
        "workload": {
            "windows_file": windows_path,
            "description": "Real saved sensor windows replayed back to back (maximum rate) in a loop; no sleep between windows.",
            "duration_per_configuration_s": duration_s,
            "idle_phase_s": idle_s,
            "configurations": list(configs),
            "order": list(configs),
            "started_unix": started,
            "wall_clock_total_s": round(time.time() - started, 1),
        },
        "configurations": per_config,
        "worker_errors": errors,
        "overall_thermal": {**thermal_summary(all_rows), "throttling": throttle_summary(all_rows)},
        "limitations": LIMITATIONS,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ARTIFACT_NAME), "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, default=str)
    write_timeseries(os.path.join(out_dir, TIMESERIES_NAME), all_rows)
    return artifact


LIMITATIONS = [
    "Sustained maximum-rate replay of saved windows, not live acquisition: no sensor I/O, no arrival schedule, no concurrent workload.",
    "No real-time or deadline guarantee is made or tested. The share of windows slower than one window's duration is descriptive only.",
    "Ambient temperature was not measured and the cooling hardware is not known; a fan is reported only if the OS exposes one.",
    "Configurations ran back to back with short idle gaps, so heat from one run carries into the next; temperature and run order are confounded.",
    "Latency vs temperature is descriptive: elapsed time and temperature rise together, so a thermal effect cannot be separated from other drift.",
    "Throttle flags are sampled every 5 s; 'since boot' flags are cumulative and cannot be attributed to this run if already set at the start.",
    "Default OS background services were running on the device; their load is not controlled.",
    "Duration is one session of the length recorded in the workload block; it says nothing about hours-to-days stability.",
    "The pending-message cap (10,000) is the deployed default. Overflow evicts the oldest message and is counted.",
    "Energy and power were not measured; the FSO link is still a simulation.",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-reference", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker", choices=CONFIGS)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--results-csv", default=os.path.join("data", "processed", "multimodal", "multimodal_voi_integration_results.csv"))
    parser.add_argument("--duration", type=float, default=900.0, help="seconds per configuration")
    parser.add_argument("--idle", type=float, default=120.0, help="seconds per idle/cool-down phase")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--work-dir", default=os.path.join("results", "edge", "_work"))
    parser.add_argument("--max-windows", type=int, default=None, help="testing aid: stop a worker after this many windows")
    args = parser.parse_args()

    if args.build_reference:
        n = build_reference(args.windows, args.results_csv, args.reference)
        print(f"Wrote {n} reference rows to {args.reference}")
    elif args.worker:
        print(json.dumps(run_worker(args.worker, args.windows, args.reference, args.duration, args.work_dir, max_windows=args.max_windows), indent=2, default=str)[:600])
    elif args.run:
        art = run_all(args.windows, args.reference, args.duration, args.out_dir, args.idle, args.work_dir, max_windows=args.max_windows)
        print(json.dumps({k: art[k] for k in ("workload", "worker_errors")}, indent=2, default=str))
    else:
        parser.print_help()
