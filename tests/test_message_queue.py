"""Tests for the durable message queue (Task 52). Every database lives in tmp_path."""

import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE, ChannelCondition, ChannelParameters, transmit
from src.communication.message import build_message
from src.communication.message_queue import (
    EnqueueStatus,
    MessageQueue,
    MessageState,
    OverflowPolicy,
    RetryPolicy,
    message_id,
)
from src.voi.voi_engine import VoIEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = VoIEngine()
FACTORS = {  # novelty, uncertainty, relevance, temporal, cost -> canonical decision
    "DISCARD": (0.0, 0.0, 0.0, 0.0, 1.0),
    "BUFFER": (0.5, 0.5, 0.3, 0.3, 0.5),
    "SUMMARY": (0.8, 0.8, 0.7, 0.7, 0.3),
    "TRANSMIT": (1.0, 1.0, 1.0, 1.0, 0.0),
}
ALWAYS_LOST = ChannelParameters(ChannelCondition.DEGRADED, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def make(obs, decision="SUMMARY", novelty=None):
    factors = list(FACTORS[decision])
    if novelty is not None:
        factors[0] = novelty
    message = build_message(
        ENGINE.compute(*factors), observation_id=str(obs), dataset="kaist", experiment_id="cfg",
        predicted_condition="Normal", sequence_index=7,
    )
    assert message.decision == decision
    return message


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


class Link:
    """Scripted channel plus a receiver that ignores ids it has already seen."""

    def __init__(self, outcome="DELIVERED"):
        self.outcome, self.sent, self.accepted = outcome, [], {}

    def __call__(self, item):
        self.sent.append(item.message.observation_id)
        if self.outcome in ("DELIVERED", "DELAYED"):
            self.accepted.setdefault(message_id(item.message), item.message)
        return self.outcome


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "queue" / "messages.sqlite3")


def observations(queue, *states):
    return [m.message.observation_id for m in queue.messages(*states)]


# ---------------------------------------------------------------- persistence


def test_messages_survive_reopen_unchanged_and_in_order(path):
    originals = [make(i, d) for i, d in enumerate(["BUFFER", "SUMMARY", "TRANSMIT"] * 5)]
    with MessageQueue(path) as q:
        assert [q.enqueue(m) for m in originals] == [EnqueueStatus.STORED] * 15
    with MessageQueue(path) as q:
        restored = [m.message for m in q.messages()]
        assert restored == originals  # dataclass equality: every field, types included
        assert [m.to_json() for m in restored] == [m.to_json() for m in originals]
        assert q.stats()["opens"] == 2 and q.stats()["accounting_ok"]


def test_discard_is_never_queued(path):
    with MessageQueue(path) as q, pytest.raises(ValueError):
        q.enqueue(make("d", "DISCARD"))


WRITER = """
import sys; sys.path.insert(0, {root!r})
from tests.test_message_queue import make
from src.communication.message_queue import MessageQueue
q = MessageQueue(sys.argv[1], capacity=100000)
for i in range(100000):
    q.enqueue(make(i)); print(i, flush=True)
"""


def test_every_confirmed_message_survives_a_hard_kill(path):
    """The child prints an id only after enqueue returned; SIGKILL/TerminateProcess gives it no chance to clean up."""
    p = subprocess.Popen([sys.executable, "-c", WRITER.format(root=ROOT), path], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    confirmed = [p.stdout.readline().strip() for _ in range(60)]
    p.kill()
    confirmed += p.stdout.read().split()
    p.wait()
    with MessageQueue(path) as q:
        stored = observations(q)
        assert stored[: len(confirmed)] == confirmed  # nothing lost, order kept
        assert len(stored) - len(confirmed) <= 1  # at most the one stored but not yet printed
        assert q.stats()["accounting_ok"]


def test_power_cut_leaves_committed_messages_and_drops_only_the_torn_write(path, tmp_path):
    """Simulated reboot: copy the files as they are on disk (no close, no checkpoint), then tear the log's tail."""
    q = MessageQueue(path)
    for i in range(20):
        q.enqueue(make(i))
    cut = tmp_path / "after_power_cut"
    shutil.copytree(os.path.dirname(path), cut)
    q.close()
    copy = str(cut / "messages.sqlite3")
    wal = copy + "-wal"
    assert os.path.getsize(wal) > 0
    with open(wal, "r+b") as handle:
        handle.truncate(os.path.getsize(wal) - 100)  # the last commit was only half written
    with MessageQueue(copy) as restored:
        assert observations(restored) == [str(i) for i in range(19)]
        assert restored.damaged_files() == []
        assert restored.enqueue(make(19)) is EnqueueStatus.STORED
        assert restored.stats()["accounting_ok"]


def test_failure_inside_a_transaction_changes_nothing(path, monkeypatch):
    with MessageQueue(path, capacity=1) as q:
        q.enqueue(make("keep", "BUFFER"))
        before = q.stats()
        real = q._log_drop

        def fail_after_delete(*args):
            real(*args)
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(q, "_log_drop", fail_after_delete)  # fires after the old message was deleted
        assert q.enqueue(make("new", "TRANSMIT")) is EnqueueStatus.STORAGE_ERROR
        assert observations(q) == ["keep"]
        assert {k: v for k, v in q.stats().items() if "storage" not in k} == {k: v for k, v in before.items() if "storage" not in k}


def test_unreadable_row_fails_alone_and_does_not_block_the_rest(path):
    with MessageQueue(path) as q:
        for i in range(3):
            q.enqueue(make(i))
        q._db.execute("UPDATE messages SET body = '{broken' WHERE seq = 1")
        link = Link()
        q.deliver(link)
        assert link.sent == ["1", "2"]
        assert q.state_of(message_id(make(0))) == "FAILED"
        assert q.stats()["accounting_ok"]


def test_second_process_cannot_open_the_same_queue(path):
    with MessageQueue(path):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            MessageQueue(path, lock_timeout_s=0.1)


def test_newer_schema_is_refused_not_overwritten(path):
    with MessageQueue(path) as q:
        q.enqueue(make(1))
        q._db.execute("PRAGMA user_version = 99")
    with pytest.raises(sqlite3.NotSupportedError):
        MessageQueue(path)
    assert sorted(os.listdir(os.path.dirname(path))) == ["messages.sqlite3", "messages.sqlite3.lock"]
    db = sqlite3.connect(path)
    assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1
    db.close()


# ---------------------------------------------------------------- delivery


def test_delayed_is_not_a_confirmation(path):
    """The message stays on disk, is retried with backoff, and only DELIVERED removes it."""
    clock, link = Clock(), Link("DELAYED")
    with MessageQueue(path, clock=clock) as q:
        q.enqueue(make("x"))
        q.deliver(link)
        (item,) = q.messages()
        assert (item.state, item.attempts, item.message) == ("RETRYING", 1, make("x"))
        assert (q.stats()["delivered"], q.stats()["unacknowledged_attempts"]) == (0, 1)
        assert q.deliver(link) == 0  # backoff applies
    with MessageQueue(path) as q:
        link.outcome = "DELIVERED"
        assert q.deliver(link) == 1 and len(q) == 0 and q.stats()["delivered"] == 1
    assert link.sent == ["x", "x"] and len(link.accepted) == 1  # the receiver keeps one copy


def test_acknowledged_messages_are_never_sent_again(path):
    link = Link()
    with MessageQueue(path) as q:
        for i in range(5):
            q.enqueue(make(i))
        assert q.deliver(link) == 5
        assert q.deliver(link, ignore_backoff=True, release_held=True) == 0
        assert len(q) == 0
    with MessageQueue(path) as q:  # nor after a restart
        assert q.deliver(link, ignore_backoff=True, release_held=True) == 0
        assert q.stats()["delivered"] == 5 and q.stats()["accounting_ok"]
    assert link.sent == list("01234")


def test_backoff_doubles_up_to_its_limit_and_then_the_message_fails(path):
    clock, link = Clock(), Link("LOST")
    with MessageQueue(path, clock=clock, retry=RetryPolicy(max_attempts=5, base_delay_s=1, max_delay_s=4)) as q:
        q.enqueue(make("x"))
        waits = []
        while q.state_of(message_id(make("x"))) != "FAILED":
            assert q.deliver(link) == 1
            start = clock.now
            while len(link.sent) < 5 and q.deliver(Link("NOT_ATTEMPTED")) == 0 and clock.now - start < 100:
                clock.now += 0.5
                if q._db.execute("SELECT due FROM messages").fetchone()[0] <= clock.now:
                    break
            waits.append(clock.now - start)
        assert waits[:4] == [1, 2, 4, 4]
        clock.now += 1e6
        assert q.deliver(link, ignore_backoff=True) == 0  # permanently failed, and distinguishable from pending
        assert len(link.sent) == 5 and len(q) == 0
        assert observations(q, MessageState.FAILED) == ["x"]
        assert (q.stats()["failed"], q.stats()["unacknowledged_attempts"], q.stats()["accounting_ok"]) == (1, 5, True)


def test_backoff_never_overflows():
    assert RetryPolicy().delay_s(10**6) == 300.0
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay_s=10, max_delay_s=1)


def test_long_link_outage_never_uses_up_the_retry_budget(path):
    clock = Clock()
    with MessageQueue(path, clock=clock, retry=RetryPolicy(max_attempts=2)) as q:
        q.enqueue(make("x"))
        for _ in range(50):
            assert q.deliver(Link("NOT_ATTEMPTED")) == 1
            clock.now += 301
        (item,) = q.messages()
        assert (item.state, item.attempts, item.deferrals) == ("PENDING", 0, 50)
        link = Link()
        assert q.deliver(link) == 1 and link.sent == ["x"]


def test_attempts_survive_a_restart_but_the_wait_does_not(path):
    """The old process's monotonic clock means nothing to the new one, so messages are due at once."""
    with MessageQueue(path, clock=lambda: 1e9, retry=RetryPolicy(max_attempts=2)) as q:
        q.enqueue(make("x"))
        q.deliver(Link("LOST"))
    with MessageQueue(path, clock=lambda: 5.0, retry=RetryPolicy(max_attempts=2)) as q:
        assert q.messages()[0].attempts == 1
        assert q.deliver(Link("LOST")) == 1
        assert q.state_of(message_id(make("x"))) == "FAILED"


def test_crash_while_sending_resends_and_the_receiver_removes_the_duplicate(path):
    class Crash(BaseException):
        pass

    link, seen = Link(), []

    def crash_on_third(item):
        if len(seen) == 2:
            raise Crash
        seen.append(link(item))
        return seen[-1]

    q = MessageQueue(path)
    for i in range(4):
        q.enqueue(make(i))
    q._record = lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("power lost"))  # results never reach the disk
    with pytest.raises(Crash):
        q.deliver(crash_on_third)
    q.close()
    with MessageQueue(path) as q:
        assert q.stats()["interrupted"] == 4
        assert {m.state for m in q.messages()} == {"RETRYING"}
        assert {m.attempts for m in q.messages()} == {0}  # unknown outcome is not a failed attempt
        q.deliver(link)
        assert q.stats()["delivered"] == 4 and q.stats()["accounting_ok"]
    assert link.sent == ["0", "1", "0", "1", "2", "3"]  # at least once, not exactly once
    assert [m.observation_id for m in link.accepted.values()] == list("0123")


def test_sender_exception_is_one_failed_attempt_and_others_still_go(path):
    with MessageQueue(path) as q:
        for i in range(3):
            q.enqueue(make(i))

        def send(item):
            if item.message.observation_id == "1":
                raise OSError("laser driver")
            return "DELIVERED"

        assert q.deliver(send) == 3
        (left,) = q.messages()
        assert (left.message.observation_id, left.state, left.attempts) == ("1", "RETRYING", 1)


def test_duplicates_are_stored_and_sent_once(path):
    link = Link()
    with MessageQueue(path) as q:
        q.enqueue(make("a"))
        assert q.enqueue(make("a")) is EnqueueStatus.DUPLICATE
        assert q.enqueue(make("a", "TRANSMIT")) is EnqueueStatus.DUPLICATE  # first copy wins, the conflict is counted
        q.deliver(link)
    with MessageQueue(path) as q:
        assert q.enqueue(make("a")) is EnqueueStatus.DUPLICATE  # still known after delivery and restart
        assert q.deliver(link) == 0
        assert (q.stats()["duplicates"], q.stats()["duplicates_with_different_content"]) == (3, 1)
    assert link.sent == ["a"]


def test_message_ids_cannot_collide_across_fields():
    a = build_message(ENGINE.compute(*FACTORS["SUMMARY"]), observation_id="c", dataset="a/b", experiment_id="x")
    b = build_message(ENGINE.compute(*FACTORS["SUMMARY"]), observation_id="c", dataset="a", experiment_id="b/x")
    assert message_id(a) != message_id(b)


def test_order_is_arrival_order_across_batches_and_held_messages_wait(path):
    link = Link()
    with MessageQueue(path) as q:
        for i in range(130):
            q.enqueue(make(i, "BUFFER" if i % 3 == 0 else "SUMMARY"))
        assert q.deliver(link, limit=10, batch_size=4) == 10
        q.deliver(link, batch_size=7)
        assert link.sent == [str(i) for i in range(130) if i % 3]
        q.deliver(link, release_held=True, batch_size=7)
        assert link.sent[-44:] == [str(i) for i in range(130) if i % 3 == 0]


def test_real_simulated_channel_delivers_everything_and_the_receiver_can_remove_duplicates(path):
    clock, accepted, confirmed = Clock(), [], []
    with MessageQueue(path, clock=clock, retry=RetryPolicy(max_attempts=50)) as q:
        for i in range(200):
            q.enqueue(make(i))

        def send(item):
            outcome = transmit(item.message, DEGRADED, seed=item.seq * 7919 + item.attempts + item.deferrals).outcome
            if outcome in ("DELIVERED", "DELAYED"):
                accepted.append(item.message.observation_id)
            if outcome == "DELIVERED":
                confirmed.append(item.message.observation_id)
            return outcome

        while len(q):
            q.deliver(send)
            clock.now += 301
        stats = q.stats()
    assert sorted(confirmed, key=int) == [str(i) for i in range(200)]  # each confirmed once, then never sent again
    assert set(accepted) == set(confirmed) and len(accepted) > len(confirmed)  # DELAYED ones arrived twice
    assert stats["delivered"] == 200 and stats["failed"] == 0 and stats["unacknowledged_attempts"] > 0 and stats["deferrals"] > 0


# ---------------------------------------------------------------- capacity


def test_full_queue_drops_the_least_valuable_and_reports_it(path, caplog):
    with MessageQueue(path, capacity=3) as q:
        for obs, novelty in (("low", 0.70), ("high", 0.90), ("mid", 0.80)):
            q.enqueue(make(obs, novelty=novelty))
        assert q.enqueue(make("better", novelty=0.85)) is EnqueueStatus.STORED_AFTER_EVICTION
        assert q.enqueue(make("worse", novelty=0.71)) is EnqueueStatus.REJECTED_FULL
        assert q.enqueue(make("tie", novelty=0.80)) is EnqueueStatus.REJECTED_FULL  # never swap for equal value
        assert observations(q) == ["high", "mid", "better"]  # order of the survivors is unchanged
        stats = q.stats()
        assert (stats["evicted_for_capacity"], stats["rejected_at_capacity"], stats["dropped_for_capacity"]) == (1, 2, 3)
        assert stats["accounting_ok"] and stats["undelivered"] == 3
        assert [(json.loads(d["message_id"])[2], d["reason"]) for d in q.drops()] == [
            ("low", "EVICTED_LOWEST_VOI"), ("worse", "REJECTED_FULL"), ("tie", "REJECTED_FULL"),
        ]
    assert caplog.text.count("message queue full") == 1  # warned, without one log line per drop


def test_reject_new_policy_never_touches_stored_messages(path):
    with MessageQueue(path, capacity=2, overflow="REJECT_NEW") as q:
        q.enqueue(make(0, "BUFFER"))
        q.enqueue(make(1, "BUFFER"))
        assert q.enqueue(make(2, "TRANSMIT")) is EnqueueStatus.REJECTED_FULL
        assert observations(q) == ["0", "1"]


def test_delivered_messages_free_capacity(path):
    with MessageQueue(path, capacity=2) as q:
        for i in range(10):
            assert q.enqueue(make(i)) is EnqueueStatus.STORED
            q.deliver(Link())


def test_history_is_bounded(path):
    with MessageQueue(path, history_limit=5, retry=RetryPolicy(max_attempts=1)) as q:
        for i in range(20):
            q.enqueue(make(i))
            q.deliver(Link("DELIVERED" if i % 2 else "LOST"))
        rows = dict(q._db.execute("SELECT state, COUNT(*) FROM messages GROUP BY state"))
        assert rows == {"DELIVERED": 5, "FAILED": 5}
        assert (q.stats()["delivered"], q.stats()["failed"], q.stats()["accounting_ok"]) == (10, 10, True)


def test_disk_full_is_reported_keeps_stored_messages_and_recovers(path):
    """max_page_count makes SQLite itself return SQLITE_FULL, the same error as a full disk."""
    with MessageQueue(path, max_db_bytes=100 * 1024) as q:
        stored = []
        for i in range(500):
            status = q.enqueue(make(i))
            if status is EnqueueStatus.STORAGE_ERROR:
                break
            stored.append(str(i))
        assert stored and status is EnqueueStatus.STORAGE_ERROR
        assert "full" in q.stats()["last_storage_error"] and q.storage_errors == 1
        assert observations(q) == stored and q.stats()["accounting_ok"]
        assert os.path.getsize(path) <= 100 * 1024
        link = Link()
        q.deliver(link)  # sending still works and frees space
        assert link.sent == stored
        assert q.enqueue(make("after")) is EnqueueStatus.STORED


def test_unrecordable_result_is_reported_and_sent_again(path, monkeypatch):
    link = Link()
    with MessageQueue(path) as q:
        q.enqueue(make("x"))
        with monkeypatch.context() as m:
            m.setattr(q, "_record", lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("disk I/O error")))
            q.deliver(link)
        assert q.storage_errors == 1 and len(q) == 1
        q.deliver(link)
        assert link.sent == ["x", "x"] and len(link.accepted) == 1 and len(q) == 0


def test_memory_and_disk_stay_bounded_while_the_queue_overflows(path):
    with MessageQueue(path, capacity=300) as q:
        rng = random.Random(0)

        def fill(start, n):
            for i in range(start, start + n):
                q.enqueue(make(i, novelty=rng.uniform(0.5, 1.0)))

        fill(0, 600)
        size = os.path.getsize(path) + os.path.getsize(path + "-wal")
        tracemalloc.start()
        fill(600, 1400)  # allocations level off at ~0.3 MB within the first 1000 messages
        base = tracemalloc.get_traced_memory()[0]
        fill(2000, 2000)
        growth = tracemalloc.get_traced_memory()[0] - base
        tracemalloc.stop()
        assert len(q) == 300 and q.stats()["accounting_ok"]
        assert growth < 100_000  # 2000 more messages of ~1.5 kB each would be 3 MB
        assert os.path.getsize(path) + os.path.getsize(path + "-wal") < size + 5 * 1024 * 1024


# ---------------------------------------------------------------- edge runtime

DEMO = os.path.join(ROOT, "data", "edge_demo", "windows.npz")
needs_demo = pytest.mark.skipif(not os.path.exists(DEMO), reason="demo windows not present")


@pytest.fixture(scope="module")
def demo():
    with np.load(DEMO) as z:
        return {k: z[k] for k in z.files}


def feed(runtime, demo, indices, ids=True):
    return [
        runtime.process_window(
            vibration=demo["vibration"][i],
            observation_id=str(demo["observation_id"][i]) if ids else None,
            sequence_index=int(demo["window_index"][i]),
        )
        for i in indices
    ]


@needs_demo
def test_queue_does_not_change_any_prediction_score_or_first_outcome(path, demo):
    from src.edge.runtime import EdgeRuntime

    plain = feed(EdgeRuntime("vibration_only"), demo, range(240))
    with MessageQueue(path) as q:
        durable = feed(EdgeRuntime("vibration_only", queue=q), demo, range(240))
    for a, b in zip(plain, durable):
        b.pop("queue_status", None)
        a.pop("latency_ms"), b.pop("latency_ms")
        np.testing.assert_equal(b, a)


@needs_demo
def test_runtime_restart_restores_pending_and_drains_when_the_link_returns(path, demo):
    from src.edge.runtime import EdgeRuntime

    with MessageQueue(path) as q:
        records = feed(EdgeRuntime("vibration_only", channel=UNAVAILABLE, queue=q), demo, range(240))
        kept = [r["observation_id"] for r in records if r["action"] in ("BUFFERED", "DEFERRED")]
        assert kept and observations(q) == kept
    with MessageQueue(path) as q:
        runtime = EdgeRuntime("vibration_only", channel=CLEAR, queue=q)
        assert observations(q) == kept
        automatic = runtime.service_queue()
        assert automatic and all(r["decision"] in ("SUMMARY", "TRANSMIT") for r in automatic)  # BUFFER stays held
        for _ in range(8):
            runtime.retry_pending()
        stats = runtime.summary()["queue"]
        assert (stats["delivered"], stats["failed"], stats["undelivered"]) == (len(kept), 0, 0)
        # Replaying the same windows sends nothing a second time.
        again = feed(runtime, demo, range(240))
        assert {r["queue_status"] for r in again if r["decision"] in ("BUFFER", "SUMMARY", "TRANSMIT")} == {"DUPLICATE"}


@needs_demo
def test_generated_ids_do_not_repeat_after_a_restart(path, demo):
    from src.edge.runtime import EdgeRuntime

    ids = []
    for _ in range(2):
        with MessageQueue(path) as q:
            ids += [r["observation_id"] for r in feed(EdgeRuntime("vibration_only", queue=q), demo, range(60, 80), ids=False)]
            assert q.stats()["duplicates"] == 0
    assert len(set(ids)) == 40
    assert EdgeRuntime("vibration_only").process_window(demo["vibration"][0])["observation_id"] == "vibration_only_live_00000000"


@needs_demo
def test_runtime_keeps_working_without_the_disk_and_stores_later(path, demo, monkeypatch):
    from src.edge.runtime import EdgeRuntime

    with MessageQueue(path) as q:
        runtime = EdgeRuntime("vibration_only", channel=UNAVAILABLE, queue=q)
        with monkeypatch.context() as m:
            m.setattr(q, "_enqueue", lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("disk I/O error")))
            records = feed(runtime, demo, range(240))
        kept = [r["observation_id"] for r in records if r["action"] in ("BUFFERED", "DEFERRED")]
        assert kept and [m.observation_id for m in runtime.pending] == kept and len(q) == 0
        assert "STORAGE_ERROR" in {r.get("queue_status") for r in records}
        runtime.service_queue()
        assert observations(q) == kept and runtime.pending == []


@needs_demo
def test_lost_message_is_retried_until_acknowledged(path, demo):
    from src.edge.runtime import EdgeRuntime

    with MessageQueue(path) as q:
        runtime = EdgeRuntime("vibration_only", channel=ALWAYS_LOST, queue=q)
        records = feed(runtime, demo, range(240))
        lost = [r["observation_id"] for r in records if (r["channel_outcome"] or {}).get("outcome") == "LOST"]
        assert lost and observations(q, MessageState.RETRYING) == lost
        runtime.retry_pending(channel=CLEAR)
        runtime.retry_pending(channel=CLEAR)
        assert all(q.state_of(message_id_of(o)) == "DELIVERED" for o in lost)


def message_id_of(observation_id):
    return json.dumps(["multimodal_kaist", "vibration_only", observation_id])


def test_service_queue_needs_a_queue():
    from src.edge.runtime import EdgeRuntime

    with pytest.raises(RuntimeError, match="no durable queue"):
        EdgeRuntime("vibration_only").service_queue()
