"""Continuous edge service for systemd (Task 53).

SIMULATED INPUT: no sensor is connected yet. The service replays saved demo windows in a loop at the
rate they were recorded (one per 80 ms). Message ids contain "simulated". Real acquisition replaces
`demo_windows`; the rest stays.

A thin loop around EdgeRuntime and MessageQueue, which are used as they are. Opening the queue recovers
whatever an earlier process left, and fails if another process uses the same queue.

    python -m src.edge.service --windows data/edge_demo/windows.npz --queue-db data/edge_queue/messages.sqlite3

SIGTERM and SIGINT: the current window is finished, every message is on disk, the queue is closed, exit 0.
Exit 78: wrong configuration, a restart cannot help. Exit 1: anything else, worth another try.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import sqlite3
import sys
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from src.communication.fso_channel import PRESETS, ChannelCondition
from src.communication.message_queue import BufferPolicy, MessageQueue
from src.edge.runtime import EdgeRuntime
from src.multimodal_pipeline import fusion as fu

logger = logging.getLogger(__name__)

EXIT_OK, EXIT_RETRY, EXIT_CONFIG = 0, 1, 78
WINDOW_PERIOD_MS = 80.0
MAX_CONSECUTIVE_FAILURES = 50  # 4 s of windows at the normal rate: not a bad window but a broken runtime
REPORT_EVERY_S = 60.0


def notify(state: str) -> None:
    """Tell systemd about this process (sd_notify protocol). Does nothing when not started by systemd."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode(), address)
    except OSError as exc:
        logger.warning("systemd notification failed: %s", exc)


def demo_windows(path: str, modalities: Sequence[str]) -> Iterator[Tuple[bool, Dict[str, object]]]:
    """Saved windows, again and again: (a new recording starts, arguments for process_window)."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}  # decompress once, not per window
    usable = np.ones(len(data["observation_id"]), dtype=bool)
    if "motor_current" in modalities:
        usable &= data["has_current"].astype(bool)
    if "temperature" in modalities:
        usable &= data["has_temperature"].astype(bool)
    if not usable.any():
        raise ValueError(f"{path} has no window with all of {tuple(modalities)}")

    def replay() -> Iterator[Tuple[bool, Dict[str, object]]]:
        while True:
            condition = None
            for i in np.flatnonzero(usable):
                new_recording, condition = data["condition_code"][i] != condition, data["condition_code"][i]
                yield bool(new_recording), {
                    "vibration": data["vibration"][i],
                    "current": data["current"][i] if "motor_current" in modalities else None,
                    "temperature_mean": data["temperature_mean"][i] if "temperature" in modalities else None,
                    "sequence_index": int(data["window_index"][i]),
                }

    return replay()


def _report(runtime: EdgeRuntime, counts: Dict[str, int]) -> None:
    try:
        s = runtime.queue.stats()
    except sqlite3.Error as exc:  # the runtime keeps working without the disk, so must the service
        logger.error("queue statistics unavailable: %s", exc)
        return
    text = (
        f"SIMULATED INPUT, {counts['windows']} windows ({counts['failed']} failed, {counts['late']} late); "
        f"queue: {s['undelivered']} waiting, {s['delivered']} delivered, {s['failed']} given up, "
        f"{s['dropped_for_capacity']} dropped, {len(runtime.pending)} in memory only"
    )
    logger.info(text)
    logger.info("buffer, since the queue was created: %d released, %d expired; %d important messages dropped",
                s["released"], s["expired"], s["important_dropped"])
    notify(f"STATUS={text}")


def _loop(runtime: EdgeRuntime, windows: Iterator, period_s: float, stopping: List[str], counts: Dict[str, int]) -> None:
    consecutive = 0
    next_window = time.monotonic()
    next_report = next_window + REPORT_EVERY_S
    while not stopping:
        new_recording, window = next(windows)
        if new_recording:
            runtime.reset()
        try:
            observation_id = f"{runtime.fusion_config}_simulated_r{runtime.queue.run_id}_{counts['windows']:08d}"
            runtime.process_window(observation_id=observation_id, **window)
            consecutive = 0
        except Exception as exc:
            counts["failed"] += 1
            consecutive += 1
            if consecutive == 1:
                logger.exception("window could not be processed")
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(f"{consecutive} windows in a row failed") from exc
        counts["windows"] += 1
        runtime.service_queue()
        notify("WATCHDOG=1")  # only after a completed pass, so a hang anywhere above is noticed

        now = time.monotonic()
        if now >= next_report:
            _report(runtime, counts)
            next_report = now + REPORT_EVERY_S
        next_window += period_s
        if now > next_window:
            counts["late"] += 1
            next_window = now  # do not catch up with a burst
        while not stopping and (wait := next_window - time.monotonic()) > 0:
            time.sleep(min(wait, 0.5))


def _store_pending(runtime: EdgeRuntime, tries: int = 10) -> bool:
    """Move messages the disk refused earlier into the queue, without sending anything."""
    for attempt in range(tries):
        runtime.service_queue(limit=0)
        if not runtime.pending:
            return True
        if attempt < tries - 1:
            time.sleep(0.5)
    logger.error("%d messages could not be stored and are lost with this process", len(runtime.pending))
    return False


def run(args: argparse.Namespace, stopping: List[str]) -> int:
    modalities = fu.FUSION_CONFIGS[args.config]
    windows = demo_windows(args.windows, modalities)
    # Before the models: a second instance fails here at once instead of loading 600 MB first.
    with MessageQueue(os.path.realpath(args.queue_db), buffer=BufferPolicy()) as queue:
        runtime = EdgeRuntime(args.config, channel=PRESETS[ChannelCondition(args.channel)], queue=queue)
        counts = {"windows": 0, "failed": 0, "late": 0}
        stored = False
        try:
            if not stopping:
                logger.info("started: SIMULATED INPUT from %s, %s, one window per %g ms, link %s, %d messages waiting",
                            args.windows, args.config, args.period_ms, args.channel, len(queue))
                notify(f"READY=1\nSTATUS=SIMULATED INPUT, {len(queue)} messages waiting")
                try:
                    _loop(runtime, windows, args.period_ms / 1000.0, stopping, counts)
                except Exception as exc:  # the configuration worked, so main() must not blame it
                    raise RuntimeError("failed while running") from exc
        finally:
            notify("STOPPING=1")
            logger.info("stopping: %s", stopping[0] if stopping else "error")
            stored = _store_pending(runtime)
            _report(runtime, counts)
    logger.info("queue closed")
    return EXIT_OK if stored else EXIT_RETRY


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Continuous edge service. SIMULATED INPUT: replays saved windows.")
    parser.add_argument("--windows", required=True, help="npz file made by src.edge.make_demo_windows")
    parser.add_argument("--queue-db", required=True, help="SQLite file that keeps undelivered messages")
    parser.add_argument("--config", default="vibration_only", choices=list(fu.FUSION_CONFIGS))
    parser.add_argument("--channel", default="CLEAR", choices=[c.value for c in ChannelCondition])
    parser.add_argument("--period-ms", type=float, default=WINDOW_PERIOD_MS)
    args = parser.parse_args(argv)
    if not args.period_ms > 0:
        parser.error("--period-ms must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    stopping: List[str] = []  # a list, not a threading.Event: setting an Event from a signal handler can deadlock
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda received, _frame: stopping.append(signal.Signals(received).name))
    try:
        return run(args, stopping)
    except (FileNotFoundError, KeyError, ValueError, sqlite3.NotSupportedError) as exc:
        logger.error("configuration problem, not worth a restart: %s: %s", type(exc).__name__, exc)
        return EXIT_CONFIG
    except sqlite3.OperationalError as exc:
        in_use = "locked" in str(exc)
        logger.error("queue %s: %s", args.queue_db, "already used by another process" if in_use else exc)
        return EXIT_RETRY
    except Exception:
        logger.exception("stopped by an error")
        return EXIT_RETRY
    finally:
        # The queue is closed. Python restores the default handlers while it exits, so a repeated signal
        # would still kill the process and replace its exit code.
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, signal.SIG_IGN)


if __name__ == "__main__":
    sys.exit(main())
