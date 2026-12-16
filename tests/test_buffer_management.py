"""Buffer management: release, expiry, capacity and the schema upgrade (Task 54). Every database lives in tmp_path."""

import json
import logging
import random
import sqlite3

import pytest

from src.communication import queue_storage as storage
from src.communication.fso_channel import CLEAR, DEGRADED, UNAVAILABLE
from src.communication.message_queue import BufferPolicy, EnqueueStatus, MessageQueue, RetryPolicy
from tests.test_edge_service import NoModels
from tests.test_message_queue import Clock, Link, make
from tests.test_queue_recovery import PAGE, crashed_copy, fill, overwrite, root_page, rows

POLICY = BufferPolicy()  # 1 message per second, 15 minutes


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "queue" / "q.db")


def clock_at(now):
    clock = Clock()
    clock.now = now
    return clock


def open_queue(path, clock, **options):
    return MessageQueue(path, clock=clock, buffer=options.pop("buffer", POLICY), **options)


def crash(queue):
    """What a killed process leaves: nothing is saved on the way out, the system frees the locks."""
    queue._db.close()
    queue._lock.close()


def state(queue, obs):
    return queue.state_of(json.dumps(["kaist", "cfg", obs]))


def counts(queue, *names):
    stats = queue.stats()
    assert stats["accounting_ok"]
    return tuple(stats[n] for n in names)


# ---------------------------------------------------------------- schema 1 to 2


def make_v1(path):
    """Turn a closed schema 2 file into what Task 52 wrote."""
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE messages DROP COLUMN born")
    db.execute("DELETE FROM counters WHERE name IN ('released', 'expired', 'important_dropped', 'service_ms')")
    db.execute("PRAGMA user_version = 1")
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()


@pytest.fixture
def v1(path):
    with MessageQueue(path, retry=RetryPolicy(max_attempts=2)) as q:
        fill(q)
        before, stats = [r[:-1] for r in rows(q)], q.stats()
    make_v1(path)
    return path, before, stats


def check_upgraded(q, before, stats):
    assert [r[:-1] for r in rows(q)] == before and {r[-1] for r in rows(q)} == {0}
    new = q.stats()
    old_names = [n for n in storage.COUNTERS if n not in storage._ADDED_IN_2 and n != "opens"]
    assert {n: new[n] for n in old_names} == {n: stats[n] for n in old_names}
    assert (new["released"], new["expired"], new["important_dropped"]) == (0, 0, 0) and new["accounting_ok"]
    assert q._db.execute("PRAGMA user_version").fetchone()[0] == 2


def test_upgrade_keeps_everything_and_starts_the_lifetime_now(v1):
    path, before, stats = v1
    clock = clock_at(5000.0)
    with open_queue(path, clock) as q:
        check_upgraded(q, before, stats)
        assert q.stats()["recoveries"] == []
        clock.now += 899
        q.service_buffer()
        assert counts(q, "expired") == (0,)
    clock = clock_at(7.0)
    with open_queue(path, clock) as q:  # the second start does not upgrade, or start the lifetime, again
        clock.now += 1
        q.service_buffer()
        waiting = sum(r[3] == 1 and r[4] in ("PENDING", "RETRYING") for r in before)
        assert counts(q, "expired") == (waiting,) and waiting > 0


def test_interrupted_upgrade_changes_nothing(v1, monkeypatch):
    path, before, stats = v1
    real = storage.migrate

    def dies(db):
        real(db)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(storage, "migrate", dies)
        with pytest.raises(KeyboardInterrupt):
            MessageQueue(path)
    db = sqlite3.connect(path)
    assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    assert "born" not in [r[1] for r in db.execute("PRAGMA table_info(messages)")]
    db.close()
    with MessageQueue(path) as q:
        check_upgraded(q, before, stats)


@pytest.mark.parametrize("page", ["first", "messages_by_voi", "record"])
def test_damaged_schema_1_file_is_recovered_into_schema_2(v1, page):
    path, before, stats = v1
    lost = 0
    if page == "record":
        with open(path, "rb") as handle:
            data = handle.read()
        victim = next(r for r in before if r[4] == "PENDING")
        overwrite(path, data.index(victim[9].encode()) + 40, b"\x00")
        lost = 1
    else:
        overwrite(path, 0 if page == "first" else (root_page(path, page) - 1) * PAGE, b"\xff" * PAGE)
    with MessageQueue(path) as q:
        (report,) = q.stats()["recoveries"]
        assert (report["recovered"], report["skipped"]) == (len(before) - lost, lost)
        assert report["counters_recovered"] == (page != "first")  # they were not in Task 52 either
        assert q.stats()["accounting_ok"] and {r[-1] for r in rows(q)} == {0}
        assert len([r for r in rows(q) if r[:-1] in before]) == len(before) - lost


# ---------------------------------------------------------------- release: order, rate, link


def test_release_is_best_first_with_arrival_order_for_equal_scores(path):
    clock, link = clock_at(0.0), Link()
    with open_queue(path, clock) as q:
        for obs, novelty in (("a", 0.5), ("b", 0.7), ("c", 0.5), ("d", 0.7), ("e", 0.6)):
            q.enqueue(make(obs, "BUFFER", novelty=novelty))
        for _ in range(5):
            clock.now += 1
            assert q.service_buffer(link) == 1
        assert link.sent == ["b", "d", "e", "a", "c"]
        assert counts(q, "released", "delivered", "undelivered") == (5, 5, 0)


def test_at_most_one_release_per_second_whatever_happened_before(path):
    clock, times = clock_at(0.0), []

    def send(item):
        clock.now += 0.3  # a slow send must not shorten the next gap
        times.append(clock.now)
        return "DELIVERED"

    q = open_queue(path, clock)
    for i in range(100):
        q.enqueue(make(i, "BUFFER"))
    for _ in range(100):
        clock.now += 0.08
        q.service_buffer(send)
    clock.now += 600  # an outage of ten minutes is not made up for
    for step in range(100):
        clock.now += 0.08
        q.service_buffer(send)
        if step == 50:  # nor does a restart allow an extra one
            crash(q)
            q = open_queue(path, clock)
    assert min(b - a for a, b in zip(times, times[1:])) >= 1.0
    assert 10 <= len(times) <= 22
    q.close()


def test_important_messages_go_first_and_only_ready_ones_block_the_buffer(path):
    clock, link = clock_at(0.0), Link()
    with open_queue(path, clock) as q:
        q.enqueue(make("held", "BUFFER"))
        q.enqueue(make("summary", "SUMMARY"))
        q.enqueue(make("full", "TRANSMIT"))
        q.enqueue(make("summary2", "SUMMARY"))
        clock.now += 1
        assert q.service_buffer(link) == 0 and link.sent == []
        assert q.deliver(link, by_voi=True, limit=1) == 1 and q.deliver(Link("LOST"), by_voi=True, only=json.dumps(["kaist", "cfg", "summary"])) == 1
        q.deliver(link, by_voi=True)
        assert link.sent == ["full", "summary2"]
        clock.now += 0.5  # "summary" waits for its retry: the link is free
        assert q.service_buffer(link) == 0  # the interval of the blocked call has not passed
        q.deliver(Link("LOST"), ignore_backoff=True)
        clock.now += 1
        assert q.service_buffer(link) == 1 and link.sent[-1] == "held"


def test_by_voi_sends_each_message_once_per_call_across_batches(path):
    clock, link = clock_at(0.0), Link("LOST")
    rng = random.Random(54)
    with open_queue(path, clock) as q:
        values = [rng.choice([0.7, 0.8, 0.9]) for _ in range(40)]
        for i, novelty in enumerate(values):
            q.enqueue(make(i, novelty=novelty))
        assert q.deliver(link, by_voi=True, ignore_backoff=True, batch_size=7) == 40
    assert [int(o) for o in link.sent] == sorted(range(40), key=lambda i: (-values[i], i))


class Runtime(NoModels):
    """The real service_queue() with real queue and channel; no models."""

    def __init__(self, channel, queue):
        super().__init__("cfg", channel, queue)


def drive(runtime, clock, seconds):
    """Like the service loop: one call per 80 ms. Returns the observation ids that were sent."""
    sent = []
    for _ in range(round(seconds / 0.08)):
        clock.now += 0.08
        sent += [r["observation_id"] for r in runtime.service_queue() if r["action"] == "ATTEMPTED"]
    return sent


def test_outage_and_recovery(path):
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        runtime = Runtime(UNAVAILABLE, q)
        for i in range(50):
            q.enqueue(make(f"b{i}", "BUFFER"))
            q.enqueue(make(f"s{i}", "SUMMARY", novelty=0.8 + i / 1000))
        assert drive(runtime, clock, 400) == [] and counts(q, "released", "undelivered") == (0, 100)
        runtime.channel = DEGRADED
        assert not any(o.startswith("b") for o in drive(runtime, clock, 5))  # only a CLEAR link releases BUFFER
        runtime.channel = UNAVAILABLE
        drive(runtime, clock, 300)
        waiting = {o for o in (f"s{i}" for i in range(50)) if state(q, o) not in ("DELIVERED", "FAILED")}
        assert waiting
        runtime.channel = CLEAR
        first = drive(runtime, clock, 0.4)  # at once, although the backoff had grown to minutes
        important = [o for o in first if o.startswith("s")]
        assert set(important) == waiting and important == sorted(important, key=lambda o: -int(o[1:]))
        assert first[: len(important)] == important and len(first) - len(important) <= 1
        released = [o for o in drive(runtime, clock, 20) if o.startswith("b")]
        assert 15 <= len(released) <= 20


def test_nothing_is_released_while_the_service_stops(path):
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        q.enqueue(make("held", "BUFFER"))
        clock.now += 60
        assert Runtime(CLEAR, q).service_queue(limit=0) == [] and state(q, "held") == "PENDING"


# ---------------------------------------------------------------- expiry


def test_expiry_is_exact_and_final(path):
    clock, link = clock_at(0.0), Link()
    with open_queue(path, clock) as q:
        for decision in ("BUFFER", "SUMMARY", "TRANSMIT"):
            q.enqueue(make(decision, decision))
        clock.now = 899.999
        q.service_buffer()
        assert state(q, "BUFFER") == "PENDING"
        clock.now = 901.0
        assert q.service_buffer(link) == 0 and link.sent == []  # no service_buffer() call removed it before
        q.deliver(link, release_held=True, ignore_backoff=True)
        assert sorted(link.sent) == ["SUMMARY", "TRANSMIT"]  # these never expire
        assert state(q, "BUFFER") == "EXPIRED" and counts(q, "expired", "released", "undelivered") == (1, 0, 0)
        assert q.enqueue(make("BUFFER", "BUFFER")) is EnqueueStatus.DUPLICATE  # it cannot come back
    with open_queue(path, clock_at(3.0)) as q:
        assert q.deliver(link, release_held=True, ignore_backoff=True) == 0 and counts(q, "expired") == (1,)


def test_expiry_works_without_a_link_and_only_for_waiting_buffer_messages(path):
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        q.enqueue(make("old", "BUFFER"))
        clock.now = 500.0
        q.enqueue(make("young", "BUFFER"))
        q.enqueue(make("summary"))
        clock.now = 950.0
        q.service_buffer(None)
        assert [state(q, o) for o in ("old", "young", "summary")] == ["EXPIRED", "PENDING", "PENDING"]


def test_message_that_expires_while_its_claim_is_stored_is_not_sent(path):
    clock, link = clock_at(0.0), Link()
    with open_queue(path, clock) as q:
        q.enqueue(make("late", "BUFFER"))
        clock.now = 899.9
        claim = q._claim

        def slow(*args):
            batch = claim(*args)
            clock.now += 0.3  # the SD card needed 300 ms
            return batch

        q._claim = slow
        assert q.service_buffer(link) == 0 and link.sent == []
        assert state(q, "late") == "EXPIRED" and counts(q, "expired", "released") == (1, 0)


@pytest.mark.parametrize("stop", [MessageQueue.close, crash])
def test_lifetime_continues_after_a_restart_and_ignores_the_wall_clock(path, monkeypatch, stop):
    from src.communication import message_queue

    wall = iter([1e9, 5.0, 2e9, 3.0] * 100)
    monkeypatch.setattr(message_queue.time, "time", lambda: next(wall))
    used = 0.0
    for run, start in enumerate((1000.0, 5.0, 80_000.0)):  # every boot has its own monotonic clock
        clock = clock_at(start)
        q = open_queue(path, clock)
        if run == 0:
            q.enqueue(make("x", "BUFFER"))
        for _ in range(29):
            clock.now += 10
            q.service_buffer()
        used += 290
        assert state(q, "x") == "PENDING"
        stop(q)
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        clock.now = 900 - used - 1
        q.service_buffer()
        assert state(q, "x") == "PENDING"
        clock.now = 900 - used + 1
        q.service_buffer()
        assert state(q, "x") == "EXPIRED"


def test_recovery_keeps_ages_counters_and_expired_ids(tmp_path):
    path = str(tmp_path / "q" / "q.db")
    clock = clock_at(0.0)
    q = open_queue(path, clock, capacity=20)
    for i in range(10):
        q.enqueue(make(f"old{i}", "BUFFER"))
    clock.now = 2.0
    q.service_buffer(Link())
    clock.now = 600.0
    for i in range(10):
        q.enqueue(make(f"new{i}", "BUFFER"))
    clock.now = 901.0
    q.service_buffer()
    q.close()
    overwrite(path, (root_page(path, "messages_by_due") - 1) * PAGE, b"\xff" * PAGE)
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        assert len(q.stats()["recoveries"]) == 1 and counts(q, "released", "expired", "undelivered") == (1, 9, 10)
        assert state(q, "old5") == "EXPIRED" and q.enqueue(make("old5", "BUFFER")) is EnqueueStatus.DUPLICATE
        clock.now = 598.0
        q.service_buffer()
        assert counts(q, "undelivered") == (10,)
        clock.now = 600.0
        q.service_buffer()
        assert counts(q, "undelivered", "expired") == (0, 19)


# ---------------------------------------------------------------- interruption and duplicates


class Killed(BaseException):
    pass


def test_interrupted_release_is_counted_once_and_repeated_with_the_same_id(path):
    receiver, ids = [], []

    def dies(item):
        receiver.append(item.message.observation_id)
        ids.append(item.message_id)
        raise Killed

    for _ in range(3):
        clock = clock_at(0.0)
        q = open_queue(path, clock)
        q.enqueue(make("x", "BUFFER"))
        clock.now = 1.5
        with pytest.raises(Killed):
            q.service_buffer(dies)
        assert state(q, "x") == "IN_FLIGHT"
        crash(q)
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        assert counts(q, "released", "interrupted", "delivered") == (1, 3, 0)
        link = Link()
        for _ in range(5):
            clock.now += 1.5
            q.service_buffer(link)
        assert link.sent == ["x"]  # acknowledged once, then never again
        assert counts(q, "released", "delivered", "undelivered") == (1, 1, 0)
        assert q.enqueue(make("x", "BUFFER")) is EnqueueStatus.DUPLICATE
    assert receiver == ["x"] * 3 and len(set(ids)) == 1  # at least once: the receiver can tell by the id


def test_unacknowledged_release_is_retried_within_the_rate_and_expires(path):
    clock, link = clock_at(0.0), Link("LOST")
    with open_queue(path, clock, retry=RetryPolicy(max_attempts=100)) as q:
        q.enqueue(make("x", "BUFFER"))
        for _ in range(1000):
            clock.now += 1
            q.service_buffer(link)
        assert 5 < len(link.sent) < 15  # backoff 1, 2, 4 ... 300 s
        assert state(q, "x") == "EXPIRED" and counts(q, "released", "expired", "failed") == (1, 1, 0)


# ---------------------------------------------------------------- capacity


def test_full_queue_gives_up_buffer_messages_first_and_reports_important_losses(path, caplog):
    clock = clock_at(0.0)
    with open_queue(path, clock, capacity=3) as q:
        q.enqueue(make("b", "BUFFER"))
        q.enqueue(make("s1", novelty=0.8))
        q.enqueue(make("s2", novelty=0.9))
        assert q.enqueue(make("t1", "TRANSMIT")) is EnqueueStatus.STORED_AFTER_EVICTION
        assert state(q, "b") is None and counts(q, "evicted_for_capacity", "important_dropped") == (1, 0)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert q.enqueue(make("t2", "TRANSMIT")) is EnqueueStatus.STORED_AFTER_EVICTION  # s1 goes
        assert q.enqueue(make("s3", novelty=0.7)) is EnqueueStatus.REJECTED_FULL
        assert q.enqueue(make("b2", "BUFFER")) is EnqueueStatus.REJECTED_FULL
        assert counts(q, "dropped_for_capacity", "important_dropped") == (4, 2)
        assert "s1" in next(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    with open_queue(path, clock_at(0.0)) as q:
        assert counts(q, "important_dropped") == (2,)


def test_expired_messages_make_room_before_anything_is_dropped(path):
    clock = clock_at(0.0)
    with open_queue(path, clock, capacity=3) as q:
        q.enqueue(make("b", "BUFFER"))
        clock.now = 901.0
        q.enqueue(make("s1"))
        q.enqueue(make("s2"))
        assert q.enqueue(make("low", "BUFFER")) is EnqueueStatus.STORED
        assert counts(q, "expired", "dropped_for_capacity", "undelivered") == (1, 0, 3)


def test_expired_ids_are_kept_up_to_the_history_limit(path):
    clock = clock_at(0.0)
    with open_queue(path, clock, history_limit=5) as q:
        for i in range(20):
            q.enqueue(make(i, "BUFFER"))
        clock.now = 901.0
        q.service_buffer()
        assert len(rows(q)) == 5 and counts(q, "expired", "undelivered") == (20, 0)


# ---------------------------------------------------------------- everything together


@pytest.mark.parametrize("options", [{}, {"release_per_s": 0}, {"ttl_s": -1}, {"ttl_s": float("nan")}, {"release_per_s": float("inf")}])
def test_policy_values_are_checked(options):
    if options:
        with pytest.raises(ValueError):
            BufferPolicy(**options)
    else:
        assert (POLICY.release_per_s, POLICY.ttl_s) == (1.0, 900.0)


def test_without_a_policy_nothing_is_released_or_expires(path):
    clock, link = clock_at(0.0), Link()
    with MessageQueue(path, clock=clock) as q:
        q.enqueue(make("x", "BUFFER"))
        clock.now = 1e7
        assert q.service_buffer(link) == 0 and Runtime(CLEAR, q).service_queue() == []
        assert q.deliver(link, release_held=True) == 1  # explicit release, as before


def test_idle_calls_do_not_write(path):
    clock = clock_at(0.0)
    with open_queue(path, clock) as q:
        runtime = Runtime(CLEAR, q)
        before = q._db.total_changes
        drive(runtime, clock, 60)
        assert q._db.total_changes == before


def test_random_life_with_crashes_keeps_every_rule(path):
    rng, total, born, sends, acknowledged = random.Random(54), 0.0, {}, [], set()
    n = released = 0
    for _ in range(12):
        clock = clock_at(rng.uniform(0, 1e5))
        start = clock.now
        q = open_queue(path, clock, capacity=150, buffer=BufferPolicy(1.0, 30.0))
        at_open = q._now_ms() / 1000
        up = rng.random() < 0.7

        def send(item):
            now = at_open + clock.now - start
            obs = item.message.observation_id
            sends.append((now, obs))
            assert obs not in acknowledged
            assert now - born[obs] < 30.001
            if rng.random() < 0.01:
                raise Killed
            if rng.random() < 0.8:
                acknowledged.add(obs)
                return "DELIVERED"
            return "LOST"

        try:
            for _ in range(rng.randrange(200, 900)):
                clock.now += 0.08
                if rng.random() < 0.6:
                    born[str(n)] = at_open + clock.now - start
                    q.enqueue(make(n, "BUFFER", novelty=rng.choice([0.5, 0.6, 0.7])))
                    n += 1
                q.service_buffer(send if up else None)
        except Killed:
            pass
        stats = q.stats()
        assert stats["accounting_ok"] and stats["undelivered"] <= 150 and stats["released"] >= released
        released = stats["released"]
        crash(q)
    with open_queue(path, clock_at(0.0)) as q:
        assert counts(q, "released") == (len({obs for _, obs in sends}),)  # each message counted once
        assert counts(q, "delivered") == (len(acknowledged),) and counts(q, "expired")[0] > 100
        assert len(sends) > len(acknowledged) > 50
    assert min(b[0] - a[0] for a, b in zip(sends, sends[1:])) >= 0.999


def test_crashed_log_of_the_new_schema_is_restored(tmp_path):
    path, expected, _ = crashed_copy(tmp_path)
    with MessageQueue(path) as q:
        assert rows(q) == expected and q.stats()["recoveries"] == []
