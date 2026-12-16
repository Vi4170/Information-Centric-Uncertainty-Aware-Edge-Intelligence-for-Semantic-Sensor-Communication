"""On-disk format of the durable message queue, and recovery of damaged files (Task 52).

message_queue.py uses this module; nothing else should. Recovery works like this:

    1. preserve()  copies the database and its -wal/-shm files, untouched, to <queue>.corrupt-N.
    2. A marker file makes that decision durable. From here on every start repeats steps 3-5
       from the copies until they succeed, so an interruption at any point is harmless.
    3. The readable pages of the copies are combined into a scratch image and scanned.
    4. Records that pass validation go into a new database, which is checked as a whole.
    5. Only then does it replace the damaged one, the marker is removed, and the queue opens.

Nothing can be sent before step 5, because the queue object does not exist until then.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import struct
import time
import zlib
from enum import Enum
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from src.communication.message import CommunicationMessage, MessageType

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
COUNTERS = (
    "accepted",
    "duplicates",
    "duplicates_with_different_content",
    "evicted_for_capacity",
    "rejected_at_capacity",
    "delivered",
    "failed",
    "unacknowledged_attempts",
    "deferrals",
    "interrupted",
    "lost_to_damage",
    "opens",
    # since schema 2 (Task 54)
    "released",  # BUFFER messages sent at least once, or interrupted while being sent
    "expired",
    "important_dropped",  # SUMMARY/TRANSMIT among the evicted and rejected ones
    "service_ms",  # not a count: total time the queue has been open, the clock for message ages
)
_ADDED_IN_2 = COUNTERS[-4:]
FINISHED = ("delivered", "failed", "evicted_for_capacity", "lost_to_damage", "expired")  # accepted = undelivered + these
_SCHEMA = (
    # seq: arrival order, never reused. held: 1 = BUFFER decision, sent only when released explicitly.
    # attempts: sends with or without an acknowledgement. deferrals: link down, nothing was sent.
    # due: monotonic clock of the current process, reset on open. created_unix: information only,
    # because the Pi's clock can be wrong after boot. crc: covers message_id and body.
    # born: service_ms when stored. It is last, so that rows of schema 1 read as 0 under this schema too.
    """CREATE TABLE messages (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id TEXT NOT NULL UNIQUE,
        voi REAL,
        held INTEGER NOT NULL,
        state TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        deferrals INTEGER NOT NULL DEFAULT 0,
        due REAL NOT NULL DEFAULT 0,
        last_outcome TEXT,
        created_unix REAL NOT NULL,
        body TEXT,
        crc INTEGER NOT NULL,
        born INTEGER NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX messages_by_due ON messages (state, held, due)",
    "CREATE INDEX messages_by_voi ON messages (state, voi)",
    "CREATE TABLE counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)",
    "CREATE TABLE drop_log (n INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT, voi REAL, reason TEXT, unix REAL)",
    "CREATE TABLE recoveries (n INTEGER PRIMARY KEY, report TEXT NOT NULL)",
)
_ROW = "seq, message_id, voi, held, state, attempts, deferrals, last_outcome, created_unix, body, crc, born"
_SUFFIXES = ("", "-wal", "-shm")
_MAX_PROBES = 200_000


class MessageState(str, Enum):
    PENDING = "PENDING"
    IN_FLIGHT = "IN_FLIGHT"
    RETRYING = "RETRYING"
    DELIVERED = "DELIVERED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class RecoveryError(sqlite3.DatabaseError):
    """Recovery could not be completed. The preserved copies are untouched and the next start tries again."""


def message_id(message: CommunicationMessage) -> str:
    """Stable id: the same observation from the same experiment always gets the same id."""
    return json.dumps([message.dataset, message.experiment_id, message.observation_id])


def record_crc(mid: str, body: Optional[str]) -> int:
    return zlib.crc32(json.dumps([mid, body]).encode())


def load_message(mid: object, body: object, crc: object) -> Optional[CommunicationMessage]:
    """The stored message, or None if the record does not match its checksum or cannot be rebuilt."""
    if not isinstance(mid, str) or not isinstance(body, str) or record_crc(mid, body) != crc:
        return None
    try:
        message = CommunicationMessage(**json.loads(body))
    except (TypeError, ValueError):
        return None
    return message if message_id(message) == mid else None


def decode_text(raw: bytes) -> str:
    """For sqlite3's text_factory. Damaged text must reach validation instead of raising while reading."""
    return raw.decode("utf-8", "replace")


def create_schema(db: sqlite3.Connection) -> None:
    for statement in _SCHEMA:
        db.execute(statement)
    db.executemany("INSERT INTO counters VALUES (?, 0)", [(name,) for name in COUNTERS])
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def migrate(db: sqlite3.Connection) -> None:
    """Schema 1 to 2, inside the caller's transaction: all of it or nothing.

    The age of the stored messages was never recorded, so their lifetime starts now.
    """
    db.execute("ALTER TABLE messages ADD COLUMN born INTEGER NOT NULL DEFAULT 0")
    db.executemany("INSERT INTO counters VALUES (?, 0)", [(name,) for name in _ADDED_IN_2])
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def _columns(db: sqlite3.Connection) -> str:
    names = [r[1] for r in _rows_or_nothing(db, "PRAGMA table_info(messages)")]
    return _ROW.replace("born", "0") if names and "born" not in names else _ROW


# ---------------------------------------------------------------------- files


def _sync_folder(path: str) -> None:
    if os.name == "posix":  # makes renames and removals durable; Windows has no equivalent
        fd = os.open(os.path.dirname(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_synced(path: str, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _remove(*paths: str) -> None:
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def _read(path: str) -> bytes:
    if not os.path.exists(path):
        return b""
    with open(path, "rb") as handle:
        return handle.read()


def _marker(path: str) -> str:
    return path + ".recovering"


def damaged_files(path: str) -> List[str]:
    folder, name = os.path.split(path)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.startswith(name + ".corrupt-"))


def recovery_pending(path: str) -> bool:
    return os.path.exists(_marker(path))


def preserve(path: str, reason: str) -> None:
    """Copy the damaged files byte for byte and commit to recovering from the copies.

    Call it before SQLite closes the database: closing writes the log into the damaged file.
    Until the marker exists nothing has changed, so an interruption just means starting again.
    """
    files = [s for s in _SUFFIXES if os.path.exists(path + s)]
    for suffix in _SUFFIXES:
        _remove(f"{path}.copying{suffix}")
    for suffix in files:
        shutil.copyfile(path + suffix, f"{path}.copying{suffix}")
        with open(f"{path}.copying{suffix}", "rb+") as handle:
            os.fsync(handle.fileno())
    n = 0
    while any(os.path.exists(f"{path}.corrupt-{n}{s}") for s in _SUFFIXES):
        n += 1
    marker = {"target": f"{os.path.basename(path)}.corrupt-{n}", "files": files, "reason": reason, "unix": time.time()}
    _write_synced(_marker(path) + ".tmp", json.dumps(marker).encode())
    _sync_folder(path)
    os.replace(_marker(path) + ".tmp", _marker(path))
    _sync_folder(path)


# ---------------------------------------------------------------------- write-ahead log


def _wal_checksum(data: bytes, s0: int, s1: int, order: str) -> Tuple[int, int]:
    words = struct.unpack(f"{order}{len(data) // 4}I", data)
    for a, b in zip(words[::2], words[1::2]):
        s0 = (s0 + a + s1) & 0xFFFFFFFF
        s1 = (s1 + b + s0) & 0xFFFFFFFF
    return s0, s1


class _Log(NamedTuple):
    damaged: bool
    page_size: int
    n_pages: int = 0  # size of the database after the last commit
    pages: List[Tuple[int, bytes]] = []  # intact committed pages, in log order
    n_bad: int = 0  # damaged frames before the last intact commit
    torn_tail: bool = False  # something unfinished or unreadable after it


def _read_wal(wal: bytes, page_size: int) -> _Log:
    """Every intact committed page of a write-ahead log, including those behind a damaged place.

    SQLite stops at the first bad frame and silently drops everything behind it. That is right for
    an interrupted last write, but not for damage in the middle. A frame's checksum continues the
    one stored in the frame before, so every frame can still be checked on its own.
    """
    if not wal:
        return _Log(False, page_size)
    header_ok, order, salts, previous = False, "<", None, (0, 0)
    if len(wal) >= 32:
        magic, _, size, _, salt1, salt2, c0, c1 = struct.unpack(">8I", wal[:32])
        previous = (c0, c1)
        if magic in (0x377F0682, 0x377F0683):
            file_order = ">" if magic & 1 else "<"
            if _wal_checksum(wal[:24], 0, 0, file_order) == previous:
                header_ok, order, salts, page_size = True, file_order, (salt1, salt2), size
    frames = []
    for start in range(32, len(wal) - 24 - page_size + 1, 24 + page_size):
        page_no, commit, f1, f2, c0, c1 = struct.unpack(">6I", wal[start : start + 24])
        page = wal[start + 24 : start + 24 + page_size]
        ok = page_no > 0 and _wal_checksum(wal[start : start + 8] + page, *previous, order) == (c0, c1)
        previous = (c0, c1)
        frames.append((ok, (f1, f2), page_no, commit, page))
    if salts is None:  # unreadable header: the newest log generation has the highest salt
        salts = max((f[1] for f in frames if f[0]), default=None)
    good = [ok and salt == salts for ok, salt, *_ in frames]
    last_commit = max((i for i, f in enumerate(frames) if good[i] and f[3]), default=-1)
    damaged = not header_ok or not all(good[: last_commit + 1])
    pages = [(frames[i][2], frames[i][4]) for i in range(last_commit + 1) if good[i]]
    n_bad = good[: last_commit + 1].count(False)
    torn_tail = any(f[1] == salts for f in frames[last_commit + 1 :]) or (len(wal) - 32) % (24 + page_size) != 0
    return _Log(damaged, page_size, frames[last_commit][3] if last_commit >= 0 else 0, pages, n_bad, torn_tail)


def _page_size(main: bytes) -> int:
    if main[:16] == b"SQLite format 3\0":
        size = struct.unpack(">H", main[16:18])[0]
        size = 65536 if size == 1 else size
        if 512 <= size <= 65536 and size & (size - 1) == 0:
            return size
    return 4096


def log_damage(path: str) -> Optional[str]:
    """Damage that SQLite would hide by deleting or shortening the log. Reads files only."""
    if not os.path.exists(path + "-wal") or not os.path.getsize(path + "-wal"):
        return None
    if not os.path.exists(path) or not os.path.getsize(path):
        return "write-ahead log without its database"
    with open(path, "rb") as handle:
        page_size = _page_size(handle.read(18))
    log = _read_wal(_read(path + "-wal"), page_size)
    if log.torn_tail and not log.damaged:
        # Normal after a power cut: that write was never confirmed to the caller. Damage to a finished
        # last write looks exactly the same, so say it instead of leaving it to SQLite to drop silently.
        logger.warning("message queue %s: the last write is incomplete and is discarded", path)
    return "damaged write-ahead log" if log.damaged else None


# ---------------------------------------------------------------------- recovery


def _build_image(damaged: str, work: str) -> bool:
    """The damaged database with every intact committed page of its log applied. True if parts of the log are missing."""
    main = _read(damaged)
    _, page_size, n_pages, pages, n_bad, torn_tail = _read_wal(_read(damaged + "-wal"), _page_size(main))
    newest = dict(pages)
    stale = sum(main[(n - 1) * page_size : n * page_size] != page for n, page in newest.items())
    if n_bad and stale <= n_bad and stale < len(newest):
        # The log had already been copied into the database. Pages that differ are those whose newest
        # version was in a bad frame; the database has it, and the log would bring back an older one.
        pages = []
    image = bytearray(main)
    size = max(n_pages * page_size, -(-len(main) // page_size) * page_size, page_size)
    image.extend(bytes(size - len(image)))
    for number, page in pages:
        if number * page_size <= size:
            image[(number - 1) * page_size : number * page_size] = page
    _write_synced(work, bytes(image))
    if not _has_messages_table(work):
        # Only the first page (header and schema) is gone. Every queue is created by the same statements,
        # so an empty one has the same first page except for the size.
        template = sqlite3.connect(":memory:", isolation_level=None)
        template.execute(f"PRAGMA page_size = {page_size}")
        create_schema(template)
        template.execute("VACUUM INTO ?", (work + ".template",))
        template.close()
        first = bytearray(_read(work + ".template")[:page_size])
        _remove(work + ".template")
        first[28:32] = struct.pack(">I", size // page_size)
        image[:page_size] = first
        _write_synced(work, bytes(image))
    return n_bad > 0 or torn_tail


def _open_image(work: str) -> sqlite3.Connection:
    db = sqlite3.connect(Path(work).as_uri() + "?immutable=1", uri=True)
    db.text_factory = decode_text
    return db


def _has_messages_table(work: str) -> bool:
    db = _open_image(work)
    try:
        return db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'messages'").fetchone()[0] == 1
    except sqlite3.DatabaseError:
        return False
    finally:
        db.close()


def _rows_or_nothing(db: sqlite3.Connection, sql: str) -> List[tuple]:
    rows = []
    try:
        for row in db.execute(sql):
            rows.append(row)
    except sqlite3.DatabaseError:
        pass
    return rows


def _scan_messages(db: sqlite3.Connection, gaps: List[int]) -> Iterator[tuple]:
    """Every readable row in order, without using indexes. Unreadable places are skipped and noted in gaps."""
    known = [r[0] for sql in ("SELECT MAX(seq) FROM messages NOT INDEXED", "SELECT seq FROM sqlite_sequence WHERE name = 'messages'")
             for r in _rows_or_nothing(db, sql) if isinstance(r[0], int)]
    last, probes = max(known, default=10_000), 0
    columns = _columns(db)
    after = 0
    while after <= last and probes < _MAX_PROBES:
        try:
            for row in db.execute(f"SELECT {columns} FROM messages NOT INDEXED WHERE seq > ? ORDER BY seq", (after,)):
                if row[0] <= after:
                    raise sqlite3.DatabaseError("rows out of order")
                after = row[0]
                yield row
            return
        except sqlite3.DatabaseError:
            probes += 1
            after += 1
            gaps.append(after)


def _validated(row: Sequence) -> Optional[Tuple[tuple, bool]]:
    """(clean row, whether delivery metadata had to be reset), or None if the message cannot be trusted."""
    seq, mid, voi, held, state, attempts, deferrals, last_outcome, created, body, crc, born = row
    finished = (MessageState.DELIVERED.value, MessageState.EXPIRED.value)
    if body is None:  # what is left of a delivered or expired message: its id, so that it is not sent again
        if not isinstance(mid, str) or record_crc(mid, None) != crc:
            return None
        good_state = state if state in finished else MessageState.DELIVERED.value
        good_voi = voi if isinstance(voi, float) else None
        good_held = held if held in (0, 1) else 0
    else:
        message = load_message(mid, body, crc)
        if message is None or message.message_type == MessageType.NONE.value:
            return None
        waiting = {s.value for s in MessageState} - set(finished)
        good_state = state if state in waiting else MessageState.RETRYING.value  # it may have been sent
        number = isinstance(message.voi_score, (int, float)) and not math.isnan(message.voi_score)
        good_voi = float(message.voi_score) if number else None
        good_held = int(message.message_type == MessageType.BUFFERED.value)

    def count(value: object) -> int:
        return value if isinstance(value, int) and 0 <= value < 2**31 else 0

    clean = (
        seq, mid, good_voi, good_held, good_state, count(attempts), count(deferrals),
        last_outcome if isinstance(last_outcome, str) else None,
        created if isinstance(created, float) and 0 <= created < 1e11 else 0.0,
        body, crc,
        born if isinstance(born, int) and 0 <= born < 10**12 else 0,
    )
    return clean, clean != tuple(row)


def find_damage(db: sqlite3.Connection) -> Optional[str]:
    """Check an open queue completely: SQLite's structures, every record's checksum, then the counters."""
    problem = db.execute("PRAGMA integrity_check(1)").fetchone()[0]
    if problem != "ok":
        return problem
    columns, newest = _columns(db), 0
    for row in db.execute(f"SELECT {columns} FROM messages"):
        if _validated(row) != (row, False):
            return f"record {row[0]} is damaged"
        newest = max(newest, row[-1])
    counters = dict(db.execute("SELECT name, value FROM counters"))
    if columns != _ROW and not set(counters) & set(_ADDED_IN_2):
        counters.update(dict.fromkeys(_ADDED_IN_2, 0))  # schema 1
    if set(counters) != set(COUNTERS) or not all(isinstance(v, int) and v >= 0 for v in counters.values()):
        return "counters are damaged"
    undelivered = db.execute("SELECT COUNT(*) FROM messages WHERE state IN ('PENDING', 'RETRYING', 'IN_FLIGHT')").fetchone()[0]
    if counters["accepted"] != undelivered + sum(counters[c] for c in FINISHED):
        return "counters do not match the messages"
    if newest > counters["service_ms"]:
        return "a message is newer than the queue's clock"
    return None


def _salvage(work: str, new: str, marker: Dict[str, object], log_incomplete: bool) -> Dict[str, object]:
    """Copy every valid record from the image into a new database. Returns the report stored with it."""
    source = _open_image(work)
    target = sqlite3.connect(new, isolation_level=None)
    digest, seen, gaps = hashlib.sha256(), set(), []
    by_state = {s.value: 0 for s in MessageState}
    skipped, reset, newest = [], 0, 0
    try:
        version = source.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RecoveryError(f"{marker['target']}: schema {version} is newer than {SCHEMA_VERSION}")
        target.execute("PRAGMA synchronous = FULL")
        target.execute("BEGIN IMMEDIATE")
        create_schema(target)
        for row in _scan_messages(source, gaps):
            result = _validated(row)
            if result is None or result[0][1] in seen:
                skipped.append(row)
                continue
            clean, was_reset = result
            seen.add(clean[1])
            reset += was_reset
            by_state[clean[4]] += 1
            digest.update(repr(clean).encode())
            target.execute(f"INSERT INTO messages ({_ROW}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", clean)
            newest = max(newest, clean[-1])
        undelivered = by_state["PENDING"] + by_state["RETRYING"] + by_state["IN_FLIGHT"]

        counters = {n: v for n, v in _rows_or_nothing(source, "SELECT name, value FROM counters NOT INDEXED")
                    if n in COUNTERS and isinstance(v, int) and v >= 0}
        if set(counters) == set(COUNTERS) - set(_ADDED_IN_2):
            counters.update(dict.fromkeys(_ADDED_IN_2, 0))  # schema 1
        counters_ok = len(counters) == len(COUNTERS)
        lost: Optional[int] = None  # unknown without the counters
        estimate = True
        if counters_ok:
            finished = sum(counters[c] for c in FINISHED)
            lost = counters["accepted"] - finished - undelivered
            # With parts of the log missing the counters can be older than the messages, or the reverse.
            estimate = log_incomplete or not 0 <= lost <= len(skipped) + len(gaps)
            if lost < 0:  # the record of some deliveries is gone: those messages are waiting again
                counters["delivered"] = max(0, counters["delivered"] + lost)
                finished = sum(counters[c] for c in FINISHED)
                counters["accepted"], lost = finished + undelivered, 0
            counters["lost_to_damage"] += lost
        else:
            counters = {"accepted": sum(by_state.values()), "delivered": by_state["DELIVERED"],
                        "failed": by_state["FAILED"], "expired": by_state["EXPIRED"]}
        counters["service_ms"] = max(newest, counters.get("service_ms", 0))  # the clock never runs backwards
        target.executemany("UPDATE counters SET value = ? WHERE name = ?", [(v, n) for n, v in counters.items()])

        for n, mid, voi, reason, unix in _rows_or_nothing(source, "SELECT n, message_id, voi, reason, unix FROM drop_log ORDER BY n"):
            target.execute("INSERT OR IGNORE INTO drop_log VALUES (?, ?, ?, ?, ?)", (n, mid, voi, reason, unix))
        for row in skipped:
            target.execute(
                "INSERT INTO drop_log (message_id, voi, reason, unix) VALUES (?, NULL, 'SKIPPED_IN_RECOVERY', ?)",
                (str(row[1])[:500], marker["unix"]),
            )
        earlier = [r for r in _rows_or_nothing(source, "SELECT n, report FROM recoveries ORDER BY n") if _is_json(r[1])]
        target.executemany("INSERT OR IGNORE INTO recoveries VALUES (?, ?)", earlier)

        skipped_waiting = sum(row[4] not in ("DELIVERED", "EXPIRED") for row in skipped)
        report = {
            "reason": marker["reason"],
            "unix": marker["unix"],
            "damaged_file": marker["target"],
            "recovered": sum(by_state.values()),
            "recovered_undelivered": undelivered,
            "recovered_by_state": by_state,
            "skipped": len(skipped),  # readable, but failed validation
            "unrecoverable": None if lost is None else max(0, lost - skipped_waiting),  # undelivered and not even readable
            "unrecoverable_is_estimate": estimate,
            "unreadable_places": len(gaps),
            "metadata_reset": reset,
            "counters_recovered": counters_ok,
        }
        target.execute("INSERT INTO recoveries (report) VALUES (?)", (json.dumps(report),))
        target.execute("COMMIT")
        _verify(target, digest.digest(), report["recovered"])
        return report
    finally:
        source.close()
        target.close()


def _is_json(text: object) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (TypeError, ValueError):
        return False


def _verify(db: sqlite3.Connection, expected: bytes, n_expected: int) -> None:
    """Read the new database back: sound as a whole, and every record exactly as it was validated."""
    problem = find_damage(db)
    digest, n = hashlib.sha256(), 0
    for row in db.execute(f"SELECT {_ROW} FROM messages ORDER BY seq"):
        n += 1
        digest.update(repr(row).encode())
    if problem is not None or n != n_expected or digest.digest() != expected:
        raise RecoveryError(f"recovered queue failed verification ({problem}, {n} of {n_expected} records)")


def recover(path: str) -> Dict[str, object]:
    """Replace the damaged queue by a verified one built from the preserved copies. Safe to repeat."""
    try:
        marker = json.loads(_read(_marker(path)))
        kept = os.path.join(os.path.dirname(path), marker["target"])
        files = marker["files"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RecoveryError(f"{_marker(path)} is unreadable; see {path}.corrupt-* and {path}.copying*") from exc
    for suffix in files:
        if os.path.exists(f"{path}.copying{suffix}"):
            os.replace(f"{path}.copying{suffix}", kept + suffix)
        if not os.path.exists(kept + suffix):
            raise RecoveryError(f"preserved file {kept + suffix} is missing")
    _sync_folder(path)

    work, new = path + ".work", path + ".new"
    _remove(work, work + ".template", new, new + "-journal")
    log_incomplete = _build_image(kept, work)
    report = _salvage(work, new, marker, log_incomplete)
    _remove(work)

    # The old log must go first: SQLite would apply it to the new database.
    _remove(path + "-wal", path + "-shm")
    _sync_folder(path)
    os.replace(new, path)
    _sync_folder(path)
    os.remove(_marker(path))
    _sync_folder(path)
    logger.error("message queue %s was damaged and has been rebuilt: %s", path, report)
    return report
