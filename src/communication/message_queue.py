"""Durable store-and-forward queue for CommunicationMessages (Task 52).

Keeps undelivered messages in one SQLite file so they survive a crash, a kill or a
power cut. It stores Task 43 messages unchanged and decides only WHEN to send them
again; building messages, the VoI decision and the (simulated) channel are untouched.

States:
    PENDING    stored, no failed delivery attempt yet
    IN_FLIGHT  handed to the channel, result not recorded yet
    RETRYING   sent at least once without an acknowledgement, will be sent again
    DELIVERED  acknowledged (only the id is kept, to recognise duplicates)
    FAILED     retry limit reached or unreadable (kept for inspection, never sent again)

Delivery is AT LEAST ONCE, not exactly once. IN_FLIGHT is written before sending, so a
crash between sending and recording the result leads to a second send. A receiver must
ignore ids it has already seen; `message_id()` gives the same stable id on both sides.

Only DELIVERED is an acknowledgement. DELAYED is not: the channel gives no later
confirmation for it and the Task 46 and 47 analyses do not count it as received either, so the
message is kept and sent again; the receiver drops the second copy if the first arrived.
The simulated channel reports synchronously; there is no separate (losable) ack message.

A damaged file is copied aside and its valid messages are restored before the queue
opens (queue_storage.py); stats()["recoveries"] says what was recovered and what was not.

Not thread-safe. The queue is locked to one process: a second opener gets an error
instead of re-sending messages the first one has in flight.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Iterator, List, Optional, Sequence

from src.communication import queue_storage as storage
from src.communication.fso_channel import DeliveryOutcome
from src.communication.message import CommunicationMessage, MessageType
from src.communication.queue_storage import MessageState, load_message, message_id, record_crc

__all__ = [
    "EnqueueStatus",
    "MessageQueue",
    "MessageState",
    "OverflowPolicy",
    "QueuedMessage",
    "RetryPolicy",
    "message_id",
]

logger = logging.getLogger(__name__)

_WAITING = "state IN ('PENDING', 'RETRYING')"
_UNDELIVERED = "state IN ('PENDING', 'RETRYING', 'IN_FLIGHT')"
_ITEM_COLUMNS = "seq, message_id, state, attempts, deferrals, body, crc"
_DROP_LOG_LIMIT = 1000
_LOG_EVERY = 1000  # repeated problems are all counted, but must not flood the device's log


class EnqueueStatus(str, Enum):
    STORED = "STORED"
    STORED_AFTER_EVICTION = "STORED_AFTER_EVICTION"  # queue was full; the least valuable message was dropped
    DUPLICATE = "DUPLICATE"  # id already known: the first copy is kept
    REJECTED_FULL = "REJECTED_FULL"  # queue was full and this message was not worth more than any stored one
    STORAGE_ERROR = "STORAGE_ERROR"  # not stored; the caller still owns the message


class OverflowPolicy(str, Enum):
    """What to give up when the queue is full. Every drop is counted and listed in drops()."""

    DROP_LOWEST_VOI = "DROP_LOWEST_VOI"  # least valuable of (stored + new); on a tie the new one
    REJECT_NEW = "REJECT_NEW"  # never touch stored messages


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff: base, 2*base, 4*base ... capped at max_delay_s. FAILED after max_attempts sends."""

    max_attempts: int = 8
    base_delay_s: float = 1.0
    max_delay_s: float = 300.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if not 0 <= self.base_delay_s <= self.max_delay_s:
            raise ValueError("need 0 <= base_delay_s <= max_delay_s")

    def delay_s(self, attempts: int) -> float:
        return min(self.max_delay_s, self.base_delay_s * 2.0 ** min(max(attempts, 1) - 1, 60))


@dataclass(frozen=True)
class QueuedMessage:
    seq: int
    message_id: str
    state: str
    attempts: int
    deferrals: int
    message: CommunicationMessage


def _load(row: Sequence) -> Optional[QueuedMessage]:
    message = load_message(row[1], row[5], row[6])
    return None if message is None else QueuedMessage(*row[:5], message)


class MessageQueue:
    def __init__(
        self,
        path: str,
        *,
        capacity: int = 10_000,
        overflow: OverflowPolicy = OverflowPolicy.DROP_LOWEST_VOI,
        retry: RetryPolicy = RetryPolicy(),
        history_limit: int = 10_000,
        max_db_bytes: int = 64 * 1024 * 1024,
        clock: Callable[[], float] = time.monotonic,
        lock_timeout_s: float = 5.0,
    ) -> None:
        """Open the queue, creating it if needed, and recover whatever a previous process left.

        capacity: most undelivered messages kept. history_limit: most DELIVERED ids and most
        FAILED messages kept (each); an id older than that is no longer recognised as a duplicate.
        max_db_bytes: hard limit on the database file; reaching it is handled like a full disk.

        Raises sqlite3.Error / OSError if the queue cannot be opened (another process owns it, no
        permission, disk full, recovery not possible). Nothing is discarded in that case.
        """
        if capacity < 1 or history_limit < 0:
            raise ValueError("capacity must be >= 1 and history_limit >= 0")
        self.path = os.path.abspath(path)
        self.capacity, self.overflow, self.retry = capacity, OverflowPolicy(overflow), retry
        self.history_limit, self.max_db_bytes = history_limit, max_db_bytes
        self._clock, self._lock_timeout_s = clock, lock_timeout_s
        self._drops_seen = 0
        self.storage_errors = 0  # this process only: a failing disk cannot count its own failures
        self.last_storage_error: Optional[str] = None
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        # Held until close, and released by the OS if the process dies. The database's own lock is not
        # enough: recovery has to look at the files, and replace them, without SQLite.
        self._lock = sqlite3.connect(self.path + ".lock", timeout=lock_timeout_s, isolation_level=None)
        try:
            self._lock.execute("BEGIN EXCLUSIVE")
            self._db = self._recover_and_open()
        except BaseException:
            self._lock.close()
            raise

    # ------------------------------------------------------------------ opening
    def _recover_and_open(self) -> sqlite3.Connection:
        if not storage.recovery_pending(self.path):
            damage = storage.log_damage(self.path)
            if damage is None:
                try:
                    return self._open()
                except sqlite3.DatabaseError:
                    if not storage.recovery_pending(self.path):
                        raise  # locked, newer schema, not a queue ...: not ours to repair
            else:
                storage.preserve(self.path, damage)
        storage.recover(self.path)
        return self._open()

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=self._lock_timeout_s, isolation_level=None)
        db.text_factory = storage.decode_text
        try:
            db.execute("PRAGMA locking_mode = EXCLUSIVE")
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = FULL")  # a committed message survives a power cut
            db.execute("PRAGMA journal_size_limit = 4194304")
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA max_page_count = {max(1, self.max_db_bytes // page_size)}")
            db.execute("BEGIN IMMEDIATE")  # takes the lock that is then held until close
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > storage.SCHEMA_VERSION:
                raise sqlite3.NotSupportedError(f"{self.path}: schema {version} is newer than {storage.SCHEMA_VERSION}")
            if version == 0:
                if db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]:
                    raise sqlite3.NotSupportedError(f"{self.path} is a database, but not a message queue")
                storage.create_schema(db)
            else:
                problem = storage.find_damage(db)
                if problem is not None:
                    error = sqlite3.DatabaseError(problem)
                    error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
                    raise error
            self._release_in_flight(db)
            db.execute("UPDATE messages SET due = 0 WHERE due != 0")  # the old monotonic clock is meaningless now
            self._count(db, "opens")
            opens = db.execute("SELECT value FROM counters WHERE name = 'opens'").fetchone()[0]
            # For generated ids. The random part keeps them unique even if the counter is lost with the file.
            self.run_id = f"{opens:06d}-{secrets.token_hex(4)}"
            db.execute("COMMIT")
            return db
        except BaseException as exc:
            try:
                code = getattr(exc, "sqlite_errorcode", 0) & 0xFF  # without the extended part
                if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                    storage.preserve(self.path, str(exc))  # before close(), which would change the files
            finally:
                db.close()
            raise

    def damaged_files(self) -> List[str]:
        """Untouched copies of damaged files, kept by this or any earlier process until someone removes them."""
        return storage.damaged_files(self.path)

    def close(self) -> None:
        self._db.close()
        self._lock.close()

    def __enter__(self) -> "MessageQueue":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ helpers
    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:  # SQLite rolls back by itself on some errors (e.g. disk full)
                self._db.execute("ROLLBACK")
            raise

    def _storage_error(self, doing: str, exc: sqlite3.Error) -> None:
        self.storage_errors += 1
        self.last_storage_error = f"{doing}: {exc}"
        if self.storage_errors % _LOG_EVERY == 1:
            logger.error("message queue storage error %d while %s: %s", self.storage_errors, doing, exc)

    @staticmethod
    def _count(db: sqlite3.Connection, name: str, n: int = 1) -> None:
        if n:
            db.execute("UPDATE counters SET value = value + ? WHERE name = ?", (n, name))

    def _release_in_flight(self, db: sqlite3.Connection) -> None:
        """Outcome unknown (crash or storage error while sending): send again, without using up an attempt."""
        n = db.execute(
            "UPDATE messages SET state = 'RETRYING', due = 0, last_outcome = 'INTERRUPTED' WHERE state = 'IN_FLIGHT'"
        ).rowcount
        self._count(db, "interrupted", n)

    @staticmethod
    def _log_drop(db: sqlite3.Connection, mid: str, voi: Optional[float], reason: str) -> None:
        db.execute("INSERT INTO drop_log (message_id, voi, reason, unix) VALUES (?, ?, ?, ?)", (mid, voi, reason, time.time()))
        db.execute("DELETE FROM drop_log WHERE n <= (SELECT MAX(n) FROM drop_log) - ?", (_DROP_LOG_LIMIT,))

    # ------------------------------------------------------------------ storing
    def enqueue(self, message: CommunicationMessage) -> EnqueueStatus:
        """Store one message durably. When this returns STORED*, the message is on disk."""
        if message.message_type == MessageType.NONE.value:
            raise ValueError("a DISCARD message has nothing to send and must not be queued")
        mid, body = message_id(message), message.to_json()
        try:
            with self._transaction() as db:
                status = self._enqueue(db, mid, body, message)
        except sqlite3.Error as exc:
            self._storage_error("storing a message", exc)
            return EnqueueStatus.STORAGE_ERROR
        if status in (EnqueueStatus.STORED_AFTER_EVICTION, EnqueueStatus.REJECTED_FULL):
            self._drops_seen += 1
            if self._drops_seen % _LOG_EVERY == 1:
                logger.warning("message queue full (%d), drop %d: %s for %s", self.capacity, self._drops_seen, status.value, mid)
        return status

    def _enqueue(self, db: sqlite3.Connection, mid: str, body: str, message: CommunicationMessage) -> EnqueueStatus:
        known = db.execute("SELECT body FROM messages WHERE message_id = ?", (mid,)).fetchone()
        if known is not None:
            self._count(db, "duplicates")
            if known[0] is not None and known[0] != body:
                self._count(db, "duplicates_with_different_content")
            return EnqueueStatus.DUPLICATE

        status = EnqueueStatus.STORED
        if db.execute(f"SELECT COUNT(*) FROM messages WHERE {_UNDELIVERED}").fetchone()[0] >= self.capacity:
            victim = None
            if self.overflow is OverflowPolicy.DROP_LOWEST_VOI:
                victim = db.execute(
                    f"SELECT seq, message_id, voi FROM messages WHERE {_WAITING} ORDER BY voi ASC, seq DESC LIMIT 1"
                ).fetchone()
            if victim is None or not (victim[2] is None or message.voi_score > victim[2]):
                self._count(db, "rejected_at_capacity")
                self._log_drop(db, mid, message.voi_score, EnqueueStatus.REJECTED_FULL.value)
                return EnqueueStatus.REJECTED_FULL
            db.execute("DELETE FROM messages WHERE seq = ?", (victim[0],))
            self._count(db, "evicted_for_capacity")
            self._log_drop(db, victim[1], victim[2], "EVICTED_LOWEST_VOI")
            status = EnqueueStatus.STORED_AFTER_EVICTION

        held = int(message.message_type == MessageType.BUFFERED.value)
        db.execute(
            "INSERT INTO messages (message_id, voi, held, state, created_unix, body, crc) VALUES (?, ?, ?, 'PENDING', ?, ?, ?)",
            (mid, message.voi_score, held, time.time(), body, record_crc(mid, body)),
        )
        self._count(db, "accepted")
        return status

    # ------------------------------------------------------------------ sending
    def deliver(
        self,
        send: Callable[[QueuedMessage], str],
        *,
        release_held: bool = False,
        ignore_backoff: bool = False,
        limit: Optional[int] = None,
        only: Optional[str] = None,
        batch_size: int = 50,
    ) -> int:
        """Send waiting messages in arrival order, each at most once per call. Returns how many were tried.

        send: gets the QueuedMessage, returns a DeliveryOutcome value. Raising counts as an
        unacknowledged attempt. release_held: also send BUFFER-decision messages. only: one message id.
        """
        tried, last_seq = 0, -1
        while limit is None or tried < limit:
            size = batch_size if limit is None else min(batch_size, limit - tried)
            try:
                batch = self._claim(last_seq, size, release_held, ignore_backoff, only)
            except sqlite3.Error as exc:
                self._storage_error("claiming messages to send", exc)
                break
            if not batch:
                break
            last_seq = batch[-1].seq
            outcomes: Dict[int, str] = {}
            try:
                for item in batch:
                    try:
                        outcomes[item.seq] = DeliveryOutcome(send(item)).value
                    except Exception as exc:  # noqa: BLE001 -- one bad send must not stop the queue
                        logger.exception("sending %s failed", item.message_id)
                        outcomes[item.seq] = f"ERROR: {exc!r}"[:200]
            finally:
                # Also on KeyboardInterrupt: record what was sent; the rest goes back to RETRYING next time.
                tried += len(outcomes)
                try:
                    self._record(batch, outcomes)
                except sqlite3.Error as exc:
                    # The disk does not know the results: these stay IN_FLIGHT and will be sent again.
                    self._storage_error("recording delivery results", exc)
            if only is not None:
                break
        return tried

    def _claim(
        self, after_seq: int, n: int, release_held: bool, ignore_backoff: bool, only: Optional[str]
    ) -> List[QueuedMessage]:
        where, args = [_WAITING, "seq > ?"], [after_seq]
        if not release_held:
            where.append("held = 0")
        if not ignore_backoff:
            where.append("due <= ?")
            args.append(self._clock())
        if only is not None:
            where.append("message_id = ?")
            args.append(only)
        items = []
        with self._transaction() as db:
            self._release_in_flight(db)  # single owner: anything IN_FLIGHT here was interrupted
            rows = db.execute(
                f"SELECT {_ITEM_COLUMNS} FROM messages WHERE {' AND '.join(where)} ORDER BY seq LIMIT ?", (*args, n)
            ).fetchall()
            for row in rows:
                item = _load(row)
                if item is None:  # must not block everything behind it
                    db.execute("UPDATE messages SET state = 'FAILED', last_outcome = 'UNREADABLE' WHERE seq = ?", (row[0],))
                    self._count(db, "failed")
                    logger.error("stored message %s cannot be read; marked FAILED", row[1])
                else:
                    db.execute("UPDATE messages SET state = 'IN_FLIGHT' WHERE seq = ?", (row[0],))
                    items.append(item)
        return items

    def _record(self, batch: List[QueuedMessage], outcomes: Dict[int, str]) -> None:
        now = self._clock()
        with self._transaction() as db:
            for item in batch:
                outcome = outcomes.get(item.seq)
                if outcome is None:
                    continue  # not reached; stays IN_FLIGHT until released
                if outcome == DeliveryOutcome.DELIVERED.value:
                    db.execute(
                        "UPDATE messages SET state = 'DELIVERED', attempts = attempts + 1, last_outcome = ?, body = NULL, crc = ? WHERE seq = ?",
                        (outcome, record_crc(item.message_id, None), item.seq),
                    )
                    self._count(db, "delivered")
                elif outcome == DeliveryOutcome.NOT_ATTEMPTED.value:
                    # Link down: nothing was sent, so this must never lead to FAILED, however long it lasts.
                    db.execute(
                        "UPDATE messages SET state = ?, deferrals = deferrals + 1, due = ?, last_outcome = ? WHERE seq = ?",
                        (item.state, now + self.retry.delay_s(item.deferrals + 1), outcome, item.seq),
                    )
                    self._count(db, "deferrals")
                else:
                    attempts = item.attempts + 1
                    failed = attempts >= self.retry.max_attempts
                    db.execute(
                        "UPDATE messages SET state = ?, attempts = ?, due = ?, last_outcome = ? WHERE seq = ?",
                        ("FAILED" if failed else "RETRYING", attempts, now + self.retry.delay_s(attempts), outcome, item.seq),
                    )
                    self._count(db, "unacknowledged_attempts")
                    if failed:
                        self._count(db, "failed")
                        logger.error("giving up on %s after %d attempts", item.message_id, attempts)
            for state in ("DELIVERED", "FAILED"):
                db.execute(
                    "DELETE FROM messages WHERE state = ? AND seq <= "
                    "(SELECT seq FROM messages WHERE state = ? ORDER BY seq DESC LIMIT 1 OFFSET ?)",
                    (state, state, self.history_limit),
                )

    # ------------------------------------------------------------------ inspection
    def __len__(self) -> int:
        """Undelivered messages."""
        return self._db.execute(f"SELECT COUNT(*) FROM messages WHERE {_UNDELIVERED}").fetchone()[0]

    def state_of(self, mid: str) -> Optional[str]:
        row = self._db.execute("SELECT state FROM messages WHERE message_id = ?", (mid,)).fetchone()
        return row[0] if row else None

    def messages(self, *states: MessageState) -> List[QueuedMessage]:
        """Readable stored messages (DELIVERED ones keep no content) in arrival order, optionally only some states."""
        wanted = [MessageState(s).value for s in states or MessageState]
        rows = self._db.execute(
            f"SELECT {_ITEM_COLUMNS} FROM messages WHERE body IS NOT NULL AND state IN ({', '.join('?' * len(wanted))}) ORDER BY seq",
            wanted,
        )
        return [item for item in map(_load, rows) if item is not None]

    def drops(self) -> List[Dict[str, object]]:
        """The latest messages lost to overflow, newest last."""
        rows = self._db.execute("SELECT message_id, voi, reason, unix FROM drop_log ORDER BY n")
        return [dict(zip(("message_id", "voi", "reason", "unix"), r)) for r in rows]

    def stats(self) -> Dict[str, object]:
        """Lifetime counters (they survive restarts) plus the current state of the queue.

        Always true: accepted == undelivered + delivered + failed + evicted_for_capacity + lost_to_damage.
        """
        counters = dict(self._db.execute("SELECT name, value FROM counters"))
        by_state = dict(self._db.execute("SELECT state, COUNT(*) FROM messages GROUP BY state"))
        undelivered = sum(by_state.get(s, 0) for s in ("PENDING", "RETRYING", "IN_FLIGHT"))
        finished = sum(counters[c] for c in storage.FINISHED)
        return {
            **counters,
            "dropped_for_capacity": counters["evicted_for_capacity"] + counters["rejected_at_capacity"],
            "undelivered": undelivered,
            "pending": by_state.get("PENDING", 0),
            "retrying": by_state.get("RETRYING", 0) + by_state.get("IN_FLIGHT", 0),
            "capacity": self.capacity,
            "overflow_policy": self.overflow.value,
            "accounting_ok": counters["accepted"] == undelivered + finished,
            "storage_errors_this_process": self.storage_errors,
            "last_storage_error": self.last_storage_error,
            "damaged_files": self.damaged_files(),
            "recoveries": [json.loads(r[0]) for r in self._db.execute("SELECT report FROM recoveries ORDER BY n")],
        }
