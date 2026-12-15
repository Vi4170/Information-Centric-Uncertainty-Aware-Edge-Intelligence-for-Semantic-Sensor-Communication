"""Recovery of damaged message queues (Task 52). Every database lives in tmp_path."""

import hashlib
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys

import pytest

from src.communication import queue_storage as storage
from src.communication.message_queue import EnqueueStatus, MessageQueue, RetryPolicy
from tests.test_message_queue import ROOT, Clock, Link, make

PAGE = 4096
FRAME = PAGE + 24


def rows(path_or_queue):
    """Everything recovery must preserve, for every record."""
    sql = f"SELECT {storage._ROW} FROM messages ORDER BY seq"
    if isinstance(path_or_queue, MessageQueue):
        return path_or_queue._db.execute(sql).fetchall()
    db = sqlite3.connect(path_or_queue)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def fill(queue, start=0, n=60):
    """A queue in mid-life: delivered, failed, retrying, deferred and held messages."""
    for i in range(start, start + n):
        queue.enqueue(make(i, ("BUFFER", "SUMMARY", "TRANSMIT")[i % 3], novelty=None if i % 3 != 1 else 0.7 + i % 7 / 50))
    outcomes = {1: "DELIVERED", 4: "LOST", 5: "NOT_ATTEMPTED", 7: "DELAYED"}
    for _ in range(2):
        queue.deliver(lambda m: outcomes.get(int(m.message.observation_id) % 9, "DELIVERED"), ignore_backoff=True, limit=30)


def crashed_copy(tmp_path, checkpoint=None, after=0, n=60):
    """The files of a process that died without closing, plus the rows it had committed.

    checkpoint: None = all pages still in the log; "TRUNCATE" = log emptied before the last
    `after` messages; "PASSIVE" = log copied into the database but not emptied."""
    live = tmp_path / "live"
    q = MessageQueue(str(live / "q.db"), retry=RetryPolicy(max_attempts=2))
    fill(q, n=n)
    if checkpoint:
        assert q._db.execute(f"PRAGMA wal_checkpoint({checkpoint})").fetchone()[0] == 0
    for i in range(1000, 1000 + after):
        q.enqueue(make(i))
    expected, stats = rows(q), q.stats()
    dead = tmp_path / "dead"
    shutil.copytree(live, dead)
    q.close()
    return str(dead / "q.db"), expected, stats


def overwrite(path, offset, data):
    with open(path, "r+b") as handle:
        handle.seek(offset)
        handle.write(data)


def root_page(path, name):
    probe = path + ".probe"
    shutil.copyfile(path, probe)
    if os.path.exists(path + "-wal"):
        shutil.copyfile(path + "-wal", probe + "-wal")
    db = sqlite3.connect(probe)
    page = db.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]
    db.close()
    os.remove(probe)
    return page


def contents(path):
    out = {}
    for suffix in ("", "-wal"):
        if os.path.exists(path + suffix):
            with open(path + suffix, "rb") as handle:
                out[suffix] = hashlib.sha256(handle.read()).hexdigest()
    return out


# ---------------------------------------------------------------- index and table damage


@pytest.mark.parametrize("index", ["messages_by_voi", "messages_by_due", "sqlite_autoindex_messages_1"])
def test_index_damage_loses_nothing(tmp_path, index):
    path, expected, stats = crashed_copy(tmp_path, "TRUNCATE")
    overwrite(path, (root_page(path, index) - 1) * PAGE, b"\xff" * PAGE)
    original = contents(path)
    with MessageQueue(path) as q:
        assert rows(q) == expected  # ids, order, VoI, states, attempts, deferrals, outcomes, timestamps, content
        new = q.stats()
        (report,) = new["recoveries"]
        assert (report["recovered"], report["skipped"], report["unrecoverable"]) == (len(expected), 0, 0)
        assert not report["unrecoverable_is_estimate"]
        assert {k: new[k] for k in storage.COUNTERS if k != "opens"} == {k: stats[k] for k in storage.COUNTERS if k != "opens"}
        assert new["accounting_ok"]
        assert q.damaged_files()[0] == path + ".corrupt-0"
    assert contents(path + ".corrupt-0") == original  # the evidence is byte for byte the damaged file


def test_table_damage_recovers_the_rest_and_reports_the_loss(tmp_path):
    path, expected, stats = crashed_copy(tmp_path, "TRUNCATE", n=200)
    with open(path, "rb") as handle:
        data = handle.read()
    leaf = next(p for p in range(3, len(data) // PAGE) if data[p * PAGE] == 13 and b"kaist" in data[p * PAGE : (p + 1) * PAGE])
    overwrite(path, leaf * PAGE, b"\x00" * PAGE)
    with MessageQueue(path) as q:
        got, new = rows(q), q.stats()
        (report,) = new["recoveries"]
        lost = [r for r in expected if r not in got]
        assert 0 < len(lost) < 20 and [r for r in expected if r in got] == got
        lost_waiting = sum(r[4] in ("PENDING", "RETRYING") for r in lost)
        assert report["skipped"] + report["unrecoverable"] >= lost_waiting == new["lost_to_damage"]
        assert report["recovered"] == len(got) and report["unreadable_places"] > 0
        assert new["accounting_ok"] and new["accepted"] == stats["accepted"]


def test_one_damaged_record_is_skipped_reported_and_never_sent(tmp_path):
    """A flipped byte inside a record passes SQLite's own integrity check; the checksum catches it."""
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE")
    with open(path, "rb") as handle:
        data = handle.read()
    at = data.index(b'"novelty": ')
    while True:  # the file also holds remains of deleted text; find a live record
        overwrite(path, at + 13, bytes([data[at + 13] ^ 1]))
        changed = [b for a, b in zip(rows(path), expected) if a != b]
        if changed and changed[0][4] == "PENDING":
            break
        overwrite(path, at + 13, data[at + 13 : at + 14])
        at = data.index(b'"novelty": ', at + 1)
    (damaged,) = changed
    db = sqlite3.connect(path)
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    db.close()
    with MessageQueue(path) as q:
        (report,) = q.stats()["recoveries"]
        assert (report["recovered"], report["skipped"], report["unrecoverable"]) == (len(expected) - 1, 1, 0)
        assert rows(q) == [r for r in expected if r[0] != damaged[0]]
        assert [d["message_id"] for d in q.drops() if d["reason"] == "SKIPPED_IN_RECOVERY"] == [damaged[1]]
        link = Link()
        q.deliver(link, release_held=True, ignore_backoff=True)
        assert json.loads(damaged[1])[2] not in link.sent
        assert q.stats()["accounting_ok"]


def test_damaged_delivery_metadata_is_reset_but_the_message_is_kept(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE")
    victim = next(r for r in expected if r[4] == "PENDING")
    db = sqlite3.connect(path)
    db.execute("UPDATE messages SET state = 'GARBAGE', attempts = -5, deferrals = 'x', voi = 0.999, created_unix = -1 WHERE seq = ?", (victim[0],))
    db.commit()
    db.close()
    with MessageQueue(path) as q:
        row = next(r for r in rows(q) if r[0] == victim[0])
        assert row[:3] == victim[:3]  # position, id, and the VoI from the checksummed message
        assert (row[4], row[5], row[6], row[8]) == ("RETRYING", 0, 0, 0.0)
        assert row[9] == victim[9]
        assert q.stats()["recoveries"][0]["metadata_reset"] == 1


def test_file_that_is_not_a_database(tmp_path):
    path = str(tmp_path / "q.db")
    with open(path, "wb") as handle:
        handle.write(b"this is not a database" * 500)
    with MessageQueue(path) as q:
        (report,) = q.stats()["recoveries"]
        assert (report["recovered"], report["unrecoverable"], report["counters_recovered"]) == (0, None, False)  # unknown, not 0
        assert q.enqueue(make(1)) is EnqueueStatus.STORED
    with open(path + ".corrupt-0", "rb") as handle:
        assert handle.read() == b"this is not a database" * 500


# ---------------------------------------------------------------- log damage


def test_damage_in_the_middle_of_the_log_is_not_silently_truncated(tmp_path):
    """SQLite on its own drops every message committed after the damaged place, without any error."""
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    overwrite(path + "-wal", 32 + 5 * FRAME + 1000, b"\xff" * 200)
    plain = str(tmp_path / "plain.db")
    for suffix in ("", "-wal"):
        shutil.copyfile(path + suffix, plain + suffix)
    db = sqlite3.connect(plain)
    assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] < len(expected) - 15
    db.close()

    original = contents(path)
    with MessageQueue(path) as q:
        assert rows(q) == expected
        (report,) = q.stats()["recoveries"]
        assert report["reason"] == "damaged write-ahead log"
        assert (report["recovered"], report["skipped"], report["unrecoverable"]) == (len(expected), 0, 0)
    assert contents(path + ".corrupt-0") == original


@pytest.mark.parametrize("offset, size", [(0, 32), (16, 4), (32 + 2 * FRAME + 16, 8), (32 + 3 * FRAME, 4), (32 + 3 * FRAME + 8, 4)])
def test_damaged_log_header_checksum_page_number_and_salt(tmp_path, offset, size):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    overwrite(path + "-wal", offset, b"\x5a" * size)
    with MessageQueue(path) as q:
        assert rows(q) == expected


def test_damage_in_a_log_already_copied_to_the_database_does_not_bring_back_old_data(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "PASSIVE")
    frames = (os.path.getsize(path + "-wal") - 32) // FRAME
    overwrite(path + "-wal", 32 + (frames - 2) * FRAME + 500, b"\xff" * 100)
    with MessageQueue(path) as q:
        assert rows(q) == expected


@pytest.mark.parametrize("main_file", ["empty", "missing"])
def test_log_without_its_database_is_recovered(tmp_path, main_file):
    """SQLite would delete this log, with every message in it."""
    path, expected, _ = crashed_copy(tmp_path)
    os.remove(path)
    if main_file == "empty":
        open(path, "wb").close()
    original = contents(path)
    with MessageQueue(path) as q:
        assert rows(q) == expected
    assert contents(path + ".corrupt-0") == original


def test_first_page_and_schema_gone(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE")
    overwrite(path, 0, b"\x00" * PAGE)
    with MessageQueue(path) as q:
        assert rows(q) == expected


def test_normal_crash_is_not_mistaken_for_damage(tmp_path, caplog):
    for checkpoint in (None, "PASSIVE", "TRUNCATE"):
        path, expected, _ = crashed_copy(tmp_path / str(checkpoint), checkpoint, after=5)
        with open(path + "-wal", "rb") as handle:
            wal = handle.read()
        written = [i for i in range((len(wal) - 32) // FRAME) if wal[32 + i * FRAME + 8 : 32 + i * FRAME + 16] == wal[16:24]]
        # An interrupted last write: the only commit that may go. Behind it can be frames of an older log.
        overwrite(path + "-wal", 32 + (written[-1] + 1) * FRAME - 100, bytes(100))
        with MessageQueue(path) as q:
            assert rows(q) == expected[:-1]
            assert q.damaged_files() == [] and q.stats()["recoveries"] == []
        assert "last write is incomplete" in caplog.text
        caplog.clear()


# ---------------------------------------------------------------- interruption and repetition


def damage(path):
    overwrite(path, (root_page(path, "messages_by_voi") - 1) * PAGE, b"\xff" * PAGE)
    overwrite(path + "-wal", 32 + 5 * FRAME + 1000, b"\xff" * 200)


class Killed(BaseException):
    pass


def test_recovery_interrupted_at_every_file_operation(tmp_path, monkeypatch):
    """Stop before the 1st, 2nd, 3rd ... file operation; the next start must always end up with the same queue."""
    source, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    damage(source)
    original = contents(source)
    step, interruptions = 0, 0
    while True:
        folder = tmp_path / f"run{step}"
        shutil.copytree(os.path.dirname(source), folder)
        path = str(folder / "q.db")
        calls = {"n": 0}

        def guarded(real):
            def call(*args, **kwargs):
                if calls["n"] == step:
                    raise Killed
                calls["n"] += 1
                return real(*args, **kwargs)
            return call

        with monkeypatch.context() as m:
            for module, name in ((os, "replace"), (os, "remove"), (shutil, "copyfile"), (storage, "_write_synced"), (storage, "_salvage"), (storage, "_verify")):
                m.setattr(module, name, guarded(getattr(module, name)))
            try:
                q = MessageQueue(path)
            except Killed:
                q = None
                interruptions += 1
        if q is None:
            q = MessageQueue(path)
        assert rows(q) == expected, step
        assert q.enqueue(make("new")) is EnqueueStatus.STORED
        assert len(q.stats()["recoveries"]) == 1 and q.stats()["accounting_ok"]
        q.close()
        with MessageQueue(path) as q:  # and once more: nothing is recovered or added twice
            assert rows(q)[:-1] == expected and len(q.stats()["recoveries"]) == 1
        assert contents(path + ".corrupt-0") == original, step
        leftovers = [f for f in os.listdir(folder) if not f.startswith("q.db.corrupt-0")]
        assert sorted(leftovers) == ["q.db", "q.db.lock"], step
        if calls["n"] < step:
            break
        step += 1
    assert interruptions >= 12


CHILD = """
import os, sys
sys.path.insert(0, {root!r})
from src.communication import queue_storage as s
from src.communication.message_queue import MessageQueue
real = getattr(s, sys.argv[2])
def die(*a, **k):
    if sys.argv[3] == 'after': real(*a, **k)
    os._exit(9)
setattr(s, sys.argv[2], die)
MessageQueue(sys.argv[1])
"""


@pytest.mark.parametrize("function, when", [("preserve", "after"), ("_salvage", "before"), ("_salvage", "after"), ("_verify", "before")])
def test_process_killed_during_recovery(tmp_path, function, when):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    damage(path)
    original = contents(path)
    for _ in range(1 if function == "preserve" else 3):  # a crash loop must not pile up copies either
        assert subprocess.run([sys.executable, "-c", CHILD.format(root=ROOT), path, function, when], cwd=ROOT).returncode == 9
    with MessageQueue(path) as q:
        assert rows(q) == expected
        assert all(f.startswith(path + ".corrupt-0") for f in q.damaged_files())
    assert contents(path + ".corrupt-0") == original


def test_failed_verification_blocks_the_queue_and_keeps_the_evidence(tmp_path, monkeypatch):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    damage(path)
    original = contents(path)
    with monkeypatch.context() as m:
        m.setattr(storage, "find_damage", lambda db: "bad copy")
        for _ in range(2):
            with pytest.raises(storage.RecoveryError, match="verification"):
                MessageQueue(path)  # no queue object, so nothing can be sent
    with MessageQueue(path) as q:
        assert rows(q) == expected
    assert contents(path + ".corrupt-0") == original


def test_disk_full_while_preserving_changes_nothing(tmp_path, monkeypatch):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    overwrite(path + "-wal", 32 + 5 * FRAME + 1000, b"\xff" * 200)
    original = contents(path)
    with monkeypatch.context() as m:
        m.setattr(shutil, "copyfile", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        with pytest.raises(OSError, match="No space"):
            MessageQueue(path)
    assert contents(path) == original
    with MessageQueue(path) as q:
        assert rows(q) == expected


def test_second_process_cannot_interfere_with_a_queue_in_use(tmp_path):
    """Its log looks unfinished from outside; only the lock tells that the owner is alive."""
    path = str(tmp_path / "q.db")
    with MessageQueue(path) as q:
        fill(q)
        before = rows(q)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            MessageQueue(path, lock_timeout_s=0.1)
        assert rows(q) == before and q.damaged_files() == []


def test_newer_schema_is_not_rewritten_by_recovery(tmp_path):
    live = tmp_path / "live"
    q = MessageQueue(str(live / "q.db"))
    q._db.execute("PRAGMA user_version = 99")
    fill(q)
    shutil.copytree(live, tmp_path / "dead")
    q.close()
    path = str(tmp_path / "dead" / "q.db")
    overwrite(path + "-wal", 32 + 40 * FRAME + 1000, b"\xff" * 200)
    original = contents(path)
    with pytest.raises(sqlite3.DatabaseError, match="newer"):
        MessageQueue(path)
    assert contents(path) == original


# ---------------------------------------------------------------- using a recovered queue


def test_recovered_messages_are_delivered_once_and_delivered_ones_are_not_sent_again(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE", after=20)
    damage(path)
    waiting = [json.loads(r[1])[2] for r in expected if r[4] in ("PENDING", "RETRYING")]
    link = Link()
    with MessageQueue(path) as q:
        q.deliver(link, release_held=True, ignore_backoff=True)
        assert link.sent == waiting
        assert len(q) == 0 and q.stats()["accounting_ok"]
        delivered = next(r for r in expected if r[4] == "DELIVERED")
        assert q.enqueue(make(json.loads(delivered[1])[2])) is EnqueueStatus.DUPLICATE
    with MessageQueue(path) as q:
        assert q.deliver(link, release_held=True, ignore_backoff=True) == 0


def test_retry_budget_continues_after_recovery(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE")
    once = [r for r in expected if r[4] == "RETRYING" and r[5] == 1]
    assert once
    overwrite(path, (root_page(path, "messages_by_due") - 1) * PAGE, b"\xff" * PAGE)
    with MessageQueue(path, clock=Clock(), retry=RetryPolicy(max_attempts=2)) as q:
        q.deliver(Link("LOST"), release_held=True)
        assert all(q.state_of(r[1]) == "FAILED" for r in once)


def test_second_damage_keeps_both_copies_and_both_reports(tmp_path):
    path, expected, _ = crashed_copy(tmp_path, "TRUNCATE")
    for n in (1, 2):
        overwrite(path, (root_page(path, "messages_by_voi") - 1) * PAGE, b"\xff" * PAGE)
        with MessageQueue(path) as q:
            assert rows(q) == expected
            assert len(q.stats()["recoveries"]) == n
            assert {f for f in q.damaged_files() if not f.endswith("-wal")} == {f"{path}.corrupt-{i}" for i in range(n)}


def test_generated_ids_stay_unique_when_the_whole_file_is_lost(tmp_path):
    path = str(tmp_path / "q.db")
    ids = set()
    for _ in range(3):
        with MessageQueue(path) as q:
            ids.add(q.run_id)
        with open(path, "wb") as handle:
            handle.write(b"x" * 9000)
    assert len(ids) == 3


@pytest.mark.parametrize("seed", [*range(30), 1028, 1114, 1146])  # the last three once reported a wrong loss as exact
def test_random_damage_never_invents_hides_or_alters_a_message(tmp_path, caplog, seed):
    rng = random.Random(seed)
    path, expected, _ = crashed_copy(tmp_path, rng.choice([None, "PASSIVE", "TRUNCATE"]), after=rng.choice([0, 10]))
    for _ in range(rng.randint(1, 4)):
        target = rng.choice([p for p in (path, path + "-wal") if os.path.getsize(p)])
        size = rng.choice([1, 16, 512, PAGE])
        overwrite(target, rng.randrange(max(1, os.path.getsize(target) - size)), bytes(rng.randrange(256) for _ in range(size)))
    original = contents(path)
    with MessageQueue(path) as q:
        got, stats = rows(q), q.stats()
        assert q.deliver(Link("NOT_ATTEMPTED"), release_held=True, ignore_backoff=True) == len(q)
    position = {r[1]: r[0] for r in expected}
    for r in got:  # content is never altered; at worst a delivered message is waiting again
        assert r[0] == position[r[1]] and r[9] in (None, make_by_id(r[1]))
        assert (r[9] is None) == (r[4] == "DELIVERED")
    assert [r[0] for r in got] == sorted({r[0] for r in got}) and stats["accounting_ok"]
    missing = [r for r in expected if r[4] in ("PENDING", "RETRYING") and r[1] not in {g[1] for g in got}]
    if stats["recoveries"]:
        assert contents(path + ".corrupt-0") == original
        (report,) = stats["recoveries"]
        if not report["unrecoverable_is_estimate"]:
            assert stats["lost_to_damage"] == len(missing)
    else:
        assert len(missing) <= 1  # damage to only the last write cannot be told from a power cut ...
        assert got == expected or "last write is incomplete" in caplog.text  # ... but it is never silent


def make_by_id(mid):
    i = int(json.loads(mid)[2])
    if i >= 1000:
        return make(i).to_json()
    return make(i, ("BUFFER", "SUMMARY", "TRANSMIT")[i % 3], novelty=None if i % 3 != 1 else 0.7 + i % 7 / 50).to_json()
