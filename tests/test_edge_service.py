"""Tests for the continuous edge service (Task 53). Every database lives in tmp_path.

Most tests replace only the models: the queue, the communication code and the signals are real.
Tests of real processes and of the systemd socket need a POSIX system (they run on the Pi).
"""

import _thread
import logging
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from src.communication.message_queue import EnqueueStatus, MessageQueue
from src.edge import service
from src.edge.runtime import EdgeRuntime
from tests.test_message_queue import ROOT, make

DEMO = os.path.join(ROOT, "data", "edge_demo", "windows.npz")
UNIT = os.path.join(ROOT, "deploy", "semantisense@.service")
needs_demo = pytest.mark.skipif(not os.path.exists(DEMO), reason="demo windows not present")
posix = pytest.mark.skipif(os.name != "posix", reason="needs POSIX signals and Unix sockets")
DECISIONS = ("BUFFER", "SUMMARY", "BUFFER", "DISCARD")


class NoModels(EdgeRuntime):
    """The real runtime without models: window i gets DECISIONS[i % 4]. `script(i)` runs inside window i."""

    made = []

    def __init__(self, fusion_config, channel, queue):
        self.fusion_config, self.channel, self.queue = fusion_config, channel, queue
        self.base_seed, self.max_pending, self.pending, self.n_processed = 42, 10_000, [], 0
        self.ids, self._prev_fused = [], None
        NoModels.made.append(self)

    def process_window(self, observation_id, **window):
        i = len(self.ids)
        self.ids.append(observation_id)
        type(self).script(i)
        self._communicate_durably(make(observation_id, DECISIONS[i % 4]), seed=i)
        self.n_processed += 1
        return Record(observation_id=observation_id)


class Record(dict):
    """A dict that can be weakly referenced, to see whether anyone keeps it."""

    alive = weakref.WeakSet()
    __hash__ = object.__hash__

    def __init__(self, **fields):
        super().__init__(fields)
        Record.alive.add(self)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """(run(script, *extra arguments) -> exit code, queue path, notifications in order)."""
    npz, db, told = str(tmp_path / "w.npz"), str(tmp_path / "queue" / "q.sqlite3"), []
    np.savez(
        npz, observation_id=np.array(list("abcdef")), condition_code=np.array(list("xxxyyy")), window_index=np.arange(6),
        vibration=np.arange(6), current=np.arange(6) * 10, temperature_mean=np.arange(6) * 100,
        has_current=np.array([1, 0, 1, 1, 0, 1], bool), has_temperature=np.array([1, 1, 0, 1, 1, 0], bool),
    )
    old = {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(service, "EdgeRuntime", NoModels)
    monkeypatch.setattr(service, "notify", told.append)
    NoModels.made.clear()

    def run(script, *extra):
        monkeypatch.setattr(NoModels, "script", staticmethod(script), raising=False)
        return service.main(["--windows", npz, "--queue-db", db, "--period-ms", "1", *extra])

    yield run, db, told
    for number, handler in old.items():
        signal.signal(number, handler)


def stop_in(n, number=signal.SIGTERM):
    return lambda i: signal.raise_signal(number) if i == n else None


def stored(db):
    with MessageQueue(db) as q:
        return [(m.message.observation_id, m.message.message_type, m.state) for m in q.messages()], q.stats()


# ---------------------------------------------------------------- shutdown and restart


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_signal_finishes_the_current_window_and_closes_the_queue(env, number):
    run, db, told = env
    assert run(stop_in(6, number), "--channel", "UNAVAILABLE") == service.EXIT_OK
    (runtime,) = NoModels.made
    assert runtime.n_processed == 7  # the window that was interrupted is complete, and no other was started
    assert sorted(os.listdir(os.path.dirname(db))) == ["q.sqlite3", "q.sqlite3.lock"]  # closed: no log left behind
    messages, stats = stored(db)
    assert [m[0] for m in messages] == [i for n, i in enumerate(runtime.ids) if DECISIONS[n % 4] != "DISCARD"]
    assert stats["accounting_ok"] and stats["interrupted"] == 0 and stats["recoveries"] == []


def test_held_messages_survive_restarts_and_are_released_only_at_the_policy_rate(env, monkeypatch, caplog):
    run, db, _ = env
    now = [0.0]
    monkeypatch.setattr(service, "MessageQueue", lambda path, **options: MessageQueue(path, clock=lambda: now[0], **options))
    expected = []
    for opens in range(1, 4):
        assert run(stop_in(7)) == service.EXIT_OK  # link CLEAR, but no second has passed
        runtime = NoModels.made[-1]
        expected += [i for n, i in enumerate(runtime.ids) if DECISIONS[n % 4] == "BUFFER"]
        with MessageQueue(db) as q:
            held = [m for m in q.messages() if m.message.message_type == "BUFFERED"]
            assert [m.message.observation_id for m in held] == expected
            assert {(m.state, m.attempts, m.deferrals) for m in held} == {("PENDING", 0, 0)}
            assert q.stats()["dropped_for_capacity"] == q.stats()["failed"] == 0
    ids = [i for r in NoModels.made for i in r.ids]
    assert len(set(ids)) == len(ids) == 24  # no id repeats after a restart

    def script(i):
        now[0] += 0.25  # 41 windows are 10.25 s
        stop_in(40)(i)

    with caplog.at_level(logging.INFO):
        assert run(script) == service.EXIT_OK
    with MessageQueue(db) as q:
        assert 8 <= q.stats()["released"] <= 10 and q.stats()["accounting_ok"]
        assert f"{q.stats()['released']} released, 0 expired; 0 important messages dropped" in caplog.text


def test_simulated_input_is_named_as_such(env, caplog):
    run, _, told = env
    with caplog.at_level(logging.INFO):
        run(stop_in(3))
    assert all("_simulated_" in i and "live" not in i for i in NoModels.made[0].ids)
    assert "SIMULATED INPUT" in caplog.text
    assert all("SIMULATED INPUT" in t for t in told if "STATUS=" in t)


def test_messages_held_in_memory_are_stored_before_exit(env, monkeypatch):
    run, db, _ = env
    disk, real = {"ok": False}, MessageQueue.enqueue
    monkeypatch.setattr(MessageQueue, "enqueue", lambda q, m: real(q, m) if disk["ok"] else EnqueueStatus.STORAGE_ERROR)
    monkeypatch.setattr(service.time, "sleep", lambda s: disk.update(ok=s == 0.5))  # the disk works again during shutdown
    assert run(stop_in(5), "--channel", "UNAVAILABLE") == service.EXIT_OK
    runtime = NoModels.made[0]
    assert runtime.pending == []
    disk["ok"] = True
    assert [m[0] for m in stored(db)[0]] == [i for n, i in enumerate(runtime.ids) if DECISIONS[n % 4] != "DISCARD"]


def test_messages_that_cannot_be_stored_are_reported_not_hidden(env, monkeypatch, caplog):
    run, _, _ = env
    monkeypatch.setattr(MessageQueue, "enqueue", lambda q, m: EnqueueStatus.STORAGE_ERROR)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    assert run(stop_in(5), "--channel", "UNAVAILABLE") == service.EXIT_RETRY
    assert "5 messages could not be stored" in caplog.text


def test_more_signals_during_shutdown_do_not_interrupt_it(env, monkeypatch):
    run, db, told = env
    monkeypatch.setattr(service, "notify", lambda t: (told.append(t), t == "STOPPING=1" and [signal.raise_signal(n) for n in (signal.SIGTERM, signal.SIGINT)]))
    assert run(stop_in(6), "--channel", "UNAVAILABLE") == service.EXIT_OK
    for number in (signal.SIGTERM, signal.SIGINT):  # also while Python exits, when it would restore the default
        assert signal.getsignal(number) is signal.SIG_IGN
    messages, stats = stored(db)
    assert len(messages) == 6 and stats["accounting_ok"] and sorted(os.listdir(os.path.dirname(db)))[0] == "q.sqlite3"


def test_results_do_not_accumulate_in_memory(env):
    run, db, _ = env
    kept = []

    def script(i):
        kept.append(len(Record.alive))
        stop_in(400)(i)

    assert run(script) == service.EXIT_OK
    assert len(kept) == 401 and max(kept) <= 1
    assert NoModels.made[0].pending == []


def test_signal_while_starting_stops_before_the_first_window(env, monkeypatch):
    run, db, told = env

    class SlowToLoad(NoModels):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(service, "EdgeRuntime", SlowToLoad)
    assert run(lambda i: None) == service.EXIT_OK
    assert NoModels.made[0].ids == [] and not any("READY=1" in t for t in told)


# ---------------------------------------------------------------- one instance, errors


def test_second_instance_on_the_same_queue_is_refused(env, caplog):
    run, db, told = env
    with MessageQueue(db) as owner:
        owner.enqueue(make("mine"))
        assert run(lambda i: None) == service.EXIT_RETRY
        assert NoModels.made == [] and told == []  # refused before the models are loaded, never READY
        assert len(owner) == 1 and owner.damaged_files() == []
    assert "already used by another process" in caplog.text


def test_queue_is_free_again_after_the_owner_leaves(env):
    run, db, _ = env
    with MessageQueue(db) as owner:
        owner.enqueue(make("mine", "BUFFER"))
        assert run(lambda i: None) == service.EXIT_RETRY
    assert run(stop_in(2)) == service.EXIT_OK  # the refused start left no lock behind
    MessageQueue(db, lock_timeout_s=0.1).close()  # nor did the normal stop
    assert stored(db)[0][0] == ("mine", "BUFFERED", "PENDING")


@pytest.mark.parametrize("error", [ValueError, KeyError, FileNotFoundError])
def test_error_while_running_is_retried_and_frees_the_queue(env, monkeypatch, error):
    run, db, told = env

    def broken(self, **kwargs):
        if kwargs != {"limit": 0}:  # not the call that stores pending messages at exit
            raise error("unexpected")
        return []

    monkeypatch.setattr(NoModels, "service_queue", broken)
    assert run(lambda i: None) == service.EXIT_RETRY  # these types mean "configuration" only before READY
    assert "STOPPING=1" in told
    MessageQueue(db, lock_timeout_s=0.1).close()


def test_wrong_configuration_is_not_retried(env, tmp_path, monkeypatch):
    run, db, told = env
    assert run(lambda i: None, "--windows", str(tmp_path / "missing.npz")) == service.EXIT_CONFIG
    with MessageQueue(db) as q:
        q._db.execute("PRAGMA user_version = 99")
    assert run(lambda i: None) == service.EXIT_CONFIG  # queue written by a newer version
    for bad in (["--config", "nope"], ["--period-ms", "0"], ["--period-ms", "nan"]):
        with pytest.raises(SystemExit) as exit_info:
            run(lambda i: None, *bad)
        assert exit_info.value.code == 2
    assert told == []


def test_missing_model_closes_the_queue_and_is_not_retried(env, monkeypatch):
    run, db, _ = env

    def missing(*args, **kwargs):
        raise FileNotFoundError("vibration_encoder.keras")

    monkeypatch.setattr(service, "EdgeRuntime", missing)
    assert run(lambda i: None) == service.EXIT_CONFIG
    MessageQueue(db, lock_timeout_s=0.1).close()


def test_failed_recovery_stops_the_service_before_anything_is_sent(env, monkeypatch):
    run, _, told = env

    def broken(*args, **kwargs):
        raise service.sqlite3.DatabaseError("recovered queue failed verification")

    monkeypatch.setattr(service, "MessageQueue", broken)
    assert run(lambda i: None) == service.EXIT_RETRY
    assert NoModels.made == [] and told == []


def test_one_bad_window_is_counted_and_skipped(env, caplog):
    run, db, told = env

    def script(i):
        if i == 2:
            raise ValueError("bad window")
        stop_in(6)(i)

    with caplog.at_level(logging.INFO):
        assert run(script, "--channel", "UNAVAILABLE") == service.EXIT_OK
    assert NoModels.made[0].n_processed == 6
    assert "7 windows (1 failed" in caplog.text and "bad window" in caplog.text


def test_only_bad_windows_end_the_service_so_that_it_is_restarted(env):
    run, db, told = env

    def script(i):
        if i >= 4:
            raise ValueError("always bad")

    assert run(script, "--channel", "UNAVAILABLE") == service.EXIT_RETRY  # not EXIT_CONFIG, although it is a ValueError
    assert len(NoModels.made[0].ids) == 4 + service.MAX_CONSECUTIVE_FAILURES
    assert len(stored(db)[0]) == 3


# ---------------------------------------------------------------- systemd protocol, pace, input


def test_notifications_follow_the_real_state(env):
    run, _, told = env
    assert run(stop_in(4)) == service.EXIT_OK
    assert told[:-1] == ["READY=1\nSTATUS=SIMULATED INPUT, 0 messages waiting"] + ["WATCHDOG=1"] * 5 + ["STOPPING=1"]
    assert re.fullmatch(
        r"STATUS=SIMULATED INPUT, 5 windows \(0 failed, \d+ late\); "
        r"queue: \d+ waiting, \d+ delivered, 0 given up, 0 dropped, 0 in memory only", told[-1])


def test_a_hanging_window_sends_no_watchdog_signal(env):
    run, _, told = env
    seen = []

    def script(i):
        if i == 3:
            before = told.count("WATCHDOG=1")
            time.sleep(0.3)
            seen.append((before, told.count("WATCHDOG=1")))
            signal.raise_signal(signal.SIGTERM)

    run(script)
    assert seen == [(3, 3)]


def test_notify_without_systemd_does_nothing(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    service.notify("READY=1")


@pytest.mark.parametrize("address, expected", [("/run/systemd/notify", "/run/systemd/notify"), ("@abstract", "\0abstract")])
def test_notify_sends_one_datagram_to_the_systemd_socket(monkeypatch, address, expected):
    sent = []

    class Socket:
        def __init__(self, family, kind):
            sent.append((family, kind))

        __enter__, __exit__ = lambda self: self, lambda self, *exc: None

        def sendto(self, data, to):
            sent.append((data, to))

    monkeypatch.setenv("NOTIFY_SOCKET", address)
    monkeypatch.setattr(service.socket, "AF_UNIX", "unix", raising=False)
    monkeypatch.setattr(service.socket, "socket", Socket)
    service.notify("READY=1\nSTATUS=ok")
    assert sent == [("unix", socket.SOCK_DGRAM), (b"READY=1\nSTATUS=ok", expected)]


def test_windows_keep_the_pace_and_do_not_catch_up_in_a_burst(env, monkeypatch, caplog):
    run, _, _ = env
    now, starts = [1000.0], []
    monkeypatch.setattr(service.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(service.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))

    def script(i):
        starts.append(round((now[0] - 1000) * 1000))
        now[0] += 0.3 if i == 3 else 0.01  # one window takes 300 ms
        stop_in(6)(i)

    with caplog.at_level(logging.INFO):
        run(script, "--period-ms", "80")
    assert starts == [0, 80, 160, 240, 540, 620, 700]
    assert "1 late" in caplog.text


def test_demo_windows_repeat_and_skip_windows_without_the_needed_sensors(env, tmp_path):
    def take(n, *modalities):
        replay = service.demo_windows(str(tmp_path / "w.npz"), modalities)
        return [(new, int(w["vibration"]), w["current"], w["temperature_mean"], w["sequence_index"]) for new, w in (next(replay) for _ in range(n))]

    assert [x[:2] for x in take(8, "vibration")] == [(True, 0), (False, 1), (False, 2), (True, 3), (False, 4), (False, 5), (True, 0), (False, 1)]
    assert take(3, "vibration", "motor_current", "temperature") == [(True, 0, 0, 0, 0), (True, 3, 30, 300, 3), (True, 0, 0, 0, 0)]


def test_unit_file_matches_the_program(monkeypatch):
    with open(UNIT, encoding="utf-8") as handle:
        unit = dict(line.strip().split("=", 1) for line in handle if "=" in line and not line.startswith("#"))
    command = shlex.split(unit["ExecStart"])
    assert command[1:3] == ["-m", "src.edge.service"]
    seen = []
    monkeypatch.setattr(service, "run", lambda args, stopping: seen.append(args) or 0)
    old = {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGINT)}
    try:
        assert service.main(command[3:]) == 0
    finally:
        for number, handler in old.items():
            signal.signal(number, handler)
    assert (seen[0].period_ms, seen[0].channel) == (80.0, "CLEAR")
    assert os.path.dirname(seen[0].queue_db) == unit["ReadWritePaths"].split("/semantisense/")[1]
    assert unit["RestartPreventExitStatus"].split() == ["2", str(service.EXIT_CONFIG)]
    assert unit["Type"] == "notify" and int(unit["WatchdogSec"]) == 60


# ---------------------------------------------------------------- real models


@needs_demo
def test_real_runtime_stops_cleanly_and_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    db, old = str(tmp_path / "q.sqlite3"), {n: signal.getsignal(n) for n in (signal.SIGTERM, signal.SIGINT)}
    counts = []
    try:
        for _ in range(2):
            told = []

            def notify(state):
                told.append(state)
                if told.count("WATCHDOG=1") == 100 and state == "WATCHDOG=1":
                    threading.Timer(0.01, _thread.interrupt_main, (signal.SIGTERM,)).start()  # arrives at any point

            monkeypatch.setattr(service, "notify", notify)
            assert service.main(["--windows", DEMO, "--queue-db", db, "--period-ms", "5"]) == 0
            messages, stats = stored(db)
            assert stats["accounting_ok"] and stats["recoveries"] == [] and stats["duplicates"] == 0
            assert messages and all(m[0].startswith("vibration_only_simulated_r") for m in messages)
            counts.append(len(messages))
    finally:
        for number, handler in old.items():
            signal.signal(number, handler)
    assert 0 < counts[0] < counts[1]


def start(db, env=None, *extra):
    return subprocess.Popen(
        [sys.executable, "-B", "-m", "src.edge.service", "--windows", DEMO, "--queue-db", db, "--period-ms", "10", *extra],
        cwd=ROOT, env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", **(env or {})}, stderr=subprocess.PIPE, text=True,
    )


@needs_demo
def test_real_processes_second_is_refused_and_a_killed_one_leaves_no_lock(tmp_path):
    db = str(tmp_path / "q" / "q.sqlite3")
    before = 0
    for _ in range(2):  # the second round starts on what the killed process left behind
        p = start(db, None, "--channel", "UNAVAILABLE")
        try:
            assert any("started: SIMULATED INPUT" in line for line in p.stderr)
            second = start(db)
            assert "already used by another process" in second.communicate(timeout=120)[1] and second.returncode == 1
            assert p.poll() is None
            time.sleep(1)
        finally:
            p.kill()
            p.communicate(timeout=30)
        messages, stats = stored(db)  # opens at once: the system released the lock
        assert len(messages) > before and stats["accounting_ok"] and stats["recoveries"] == []
        assert len({m[0] for m in messages}) == len(messages)
        before = len(messages)


@posix
@needs_demo
def test_real_process_systemd_socket_signals_kill_and_second_instance(tmp_path):
    db, address = str(tmp_path / "q" / "q.sqlite3"), str(tmp_path / "s")
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as systemd:
        systemd.bind(address)
        systemd.settimeout(60)

        def receive(until, n=1):
            got = []
            while sum(until in g for g in got) < n:
                got.append(systemd.recv(4096).decode())
            return got

        def read_until_exit(p, also_send=None):
            """Like systemd, keep reading until the process is gone: its notifications wait for a reader."""
            got, deadline = [], time.monotonic() + 30
            systemd.settimeout(0.01)
            while time.monotonic() < deadline:
                ended = p.poll() is not None
                if also_send and not ended:
                    p.send_signal(also_send)  # an impatient user or supervisor
                try:
                    got.append(systemd.recv(4096).decode())
                except socket.timeout:
                    if ended:
                        break
            systemd.settimeout(60)
            return got

        confirmed = 0
        for number, code in ((signal.SIGTERM, 0), (signal.SIGINT, 0), (signal.SIGKILL, -9), (signal.SIGTERM, 0)):
            p = start(db, {"NOTIFY_SOCKET": address}, "--channel", "UNAVAILABLE")
            try:
                assert re.fullmatch(r"READY=1\nSTATUS=SIMULATED INPUT, \d+ messages waiting", receive("READY=1")[0])
                receive("WATCHDOG=1", 150)
                if number is signal.SIGINT:
                    second = start(db)
                    assert "already used by another process" in second.communicate(timeout=60)[1] and second.returncode == 1
                    assert p.poll() is None
                p.send_signal(number)
                last = read_until_exit(p, signal.SIGTERM if code == 0 else None)
                assert p.wait(30) == code
                log = p.stderr.read()
            finally:
                p.kill()
            assert ("queue closed" in log) == (code == 0)
            if code == 0:
                assert last[-2] == "STOPPING=1" and set(last[:-2]) <= {"WATCHDOG=1"}
                assert re.match(r"STATUS=SIMULATED INPUT, \d+ windows \(0 failed", last[-1])
            else:
                assert set(last) <= {"WATCHDOG=1"}
            messages, stats = stored(db)
            assert stats["accounting_ok"] and stats["recoveries"] == [] and len(messages) > confirmed
            assert len({m[0] for m in messages}) == len(messages)
            confirmed = len(messages)
