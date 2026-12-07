from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, time
from pathlib import Path
from typing import Iterator

from .models import DailyAttendance, Person

_UID_SEPARATORS = re.compile(r"[\s:-]+")
_UID_HEX = re.compile(r"^[0-9A-F]+$")
LATE_AFTER = time(7, 5, 0)
OUT_DEADLINE = time(18, 0, 0)


def normalize_uid(uid: str) -> str:
    """Make reader and manually typed UIDs comparable before database lookup."""
    normalized = _UID_SEPARATORS.sub("", uid).upper()
    if not normalized or not _UID_HEX.fullmatch(normalized) or len(normalized) % 2:
        raise ValueError("Card UID must contain an even number of hexadecimal digits.")
    return normalized


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        # Use a fresh connection per operation; SQLite connections should not be
        # shared with the scanner or camera worker threads.
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            # One person can own many cards; each card UID is globally unique.
            # Face templates stay with the person record, while every scan result
            # gets a separate audit row.
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    grade TEXT NOT NULL,
                    section TEXT NOT NULL,
                    photo_path TEXT NOT NULL,
                    face_template BLOB NOT NULL,
                    face_model_id TEXT NOT NULL DEFAULT 'legacy-unversioned',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS cards (
                    uid TEXT PRIMARY KEY,
                    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS cards_person_id_idx ON cards(person_id);
                CREATE TABLE IF NOT EXISTS verification_events (
                    id INTEGER PRIMARY KEY,
                    uid TEXT NOT NULL,
                    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
                    success INTEGER NOT NULL CHECK (success IN (0, 1)),
                    score REAL,
                    -- NULL means the attempt was card-only or predates latency tracking.
                    latency_ms REAL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS attendance_events (
                    id INTEGER PRIMARY KEY,
                    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
                    attendance_date TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('IN', 'OUT'))
                );
                CREATE INDEX IF NOT EXISTS attendance_date_person_idx
                    ON attendance_events(attendance_date, person_id, id);
                """
            )
            # Existing databases predate model IDs. Mark their templates as
            # unversioned so the UI asks an admin to re-enroll instead of guessing.
            people_columns = {
                str(row["name"]) for row in conn.execute("PRAGMA table_info(people)")
            }
            if "face_model_id" not in people_columns:
                conn.execute(
                    """ALTER TABLE people ADD COLUMN face_model_id TEXT NOT NULL
                       DEFAULT 'legacy-unversioned'"""
                )
            event_columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(verification_events)")
            }
            if "latency_ms" not in event_columns:
                # Keep old audit rows and leave their duration unknown; do not
                # present a fabricated zero as if it were a measured latency.
                conn.execute("ALTER TABLE verification_events ADD COLUMN latency_ms REAL")

    def create_person(
        self,
        name: str,
        grade: str,
        section: str,
        photo_path: Path,
        face_template: bytes,
        card_uids: list[str],
        *,
        face_model_id: str = "legacy-unversioned",
    ) -> Person:
        values = [name.strip(), grade.strip(), section.strip()]
        if not all(values):
            raise ValueError("Name, grade, and section are required.")
        if not photo_path.is_file():
            raise ValueError("The selected photo does not exist.")
        if not face_template:
            raise ValueError("Face template is empty; check the face model.")
        if not face_model_id.strip():
            raise ValueError("Face model identifier is required.")
        uids = [normalize_uid(uid) for uid in card_uids]
        if not uids:
            raise ValueError("Add at least one RFID card.")
        if len(set(uids)) != len(uids):
            raise ValueError("The same card was added more than once.")

        try:
            # Insert the person and all of their cards in one transaction. If a
            # card belongs to someone else, SQLite rolls the whole enrollment back.
            with self.connection() as conn:
                cursor = conn.execute(
                    """INSERT INTO people
                       (name, grade, section, photo_path, face_template, face_model_id)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        *values,
                        str(photo_path),
                        sqlite3.Binary(face_template),
                        face_model_id,
                    ),
                )
                person_id = int(cursor.lastrowid)
                conn.executemany(
                    "INSERT INTO cards (uid, person_id) VALUES (?, ?)",
                    [(uid, person_id) for uid in uids],
                )
        except sqlite3.IntegrityError as exc:
            if "cards.uid" in str(exc):
                raise ValueError("One of those RFID cards is already registered.") from exc
            raise
        return Person(
            person_id,
            *values,
            photo_path,
            face_template,
            face_model_id,
            tuple(uids),
        )

    def find_person_by_card(self, uid: str) -> Person | None:
        normalized = normalize_uid(uid)
        with self.connection() as conn:
            row = conn.execute(
                """SELECT p.* FROM people p
                   JOIN cards c ON c.person_id = p.id WHERE c.uid = ?""",
                (normalized,),
            ).fetchone()
            if row is None:
                return None
            cards = conn.execute(
                "SELECT uid FROM cards WHERE person_id = ? ORDER BY uid",
                (row["id"],),
            ).fetchall()
        return self._person(row, tuple(card["uid"] for card in cards))

    def list_people(self) -> list[Person]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM people ORDER BY name COLLATE NOCASE").fetchall()
            cards_by_person: dict[int, list[str]] = {}
            for row in conn.execute("SELECT person_id, uid FROM cards ORDER BY uid"):
                cards_by_person.setdefault(int(row["person_id"]), []).append(row["uid"])
        return [
            self._person(row, tuple(cards_by_person.get(int(row["id"]), [])))
            for row in rows
        ]

    def get_person(self, person_id: int) -> Person | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
            if row is None:
                return None
            cards = conn.execute(
                "SELECT uid FROM cards WHERE person_id = ? ORDER BY uid",
                (person_id,),
            ).fetchall()
        return self._person(row, tuple(card["uid"] for card in cards))

    def update_person_details(
        self,
        person_id: int,
        name: str,
        grade: str,
        section: str,
    ) -> None:
        values = [name.strip(), grade.strip(), section.strip()]
        if not all(values):
            raise ValueError("Name, grade, and section are required.")
        with self.connection() as conn:
            cursor = conn.execute(
                """UPDATE people SET name = ?, grade = ?, section = ?
                   WHERE id = ?""",
                (*values, person_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Person no longer exists; refresh the people list.")

    def delete_person(self, person_id: int) -> Person:
        """Delete a person and their cards while retaining unlinked audit history."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
            if row is None:
                raise ValueError("Person no longer exists; refresh the people list.")
            cards = conn.execute(
                "SELECT uid FROM cards WHERE person_id = ? ORDER BY uid",
                (person_id,),
            ).fetchall()
            person = self._person(row, tuple(card["uid"] for card in cards))
            conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        return person

    def update_face_template(
        self,
        person_id: int,
        photo_path: Path,
        face_template: bytes,
        face_model_id: str,
    ) -> None:
        if not photo_path.is_file():
            raise ValueError("The selected photo does not exist.")
        if not face_template or not face_model_id.strip():
            raise ValueError("A face template and model identifier are required.")
        with self.connection() as conn:
            cursor = conn.execute(
                """UPDATE people
                   SET photo_path = ?, face_template = ?, face_model_id = ?
                   WHERE id = ?""",
                (
                    str(photo_path),
                    sqlite3.Binary(face_template),
                    face_model_id,
                    person_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("Person no longer exists; refresh the people list.")

    def record_verification(
        self,
        uid: str,
        person_id: int | None,
        success: bool,
        score: float | None,
        detail: str,
        latency_ms: float | None = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO verification_events
                   (uid, person_id, success, score, latency_ms, detail)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                # Card-only rejections pass None; verification workers provide
                # their measured elapsed milliseconds, including camera shutdown.
                (normalize_uid(uid), person_id, int(success), score, latency_ms, detail),
            )

    def record_attendance_scan(
        self,
        person_id: int,
        occurred_at: datetime | None = None,
    ) -> tuple[str, datetime]:
        """Record the next IN/OUT event for a person's local calendar day."""
        local_time = (occurred_at or datetime.now().astimezone()).astimezone()
        attendance_date = local_time.date().isoformat()
        with self.connection() as conn:
            # Serialize the read-then-insert transition so concurrent scans alternate safely.
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute(
                "SELECT 1 FROM people WHERE id = ?",
                (person_id,),
            ).fetchone() is None:
                raise ValueError("Person no longer exists; refresh the people list.")
            previous = conn.execute(
                """SELECT direction FROM attendance_events
                   WHERE person_id = ? AND attendance_date = ?
                   ORDER BY id DESC LIMIT 1""",
                (person_id, attendance_date),
            ).fetchone()
            direction = "OUT" if previous is not None and previous["direction"] == "IN" else "IN"
            conn.execute(
                """INSERT INTO attendance_events
                   (person_id, attendance_date, occurred_at, direction)
                   VALUES (?, ?, ?, ?)""",
                (person_id, attendance_date, local_time.isoformat(timespec="seconds"), direction),
            )
        return direction, local_time

    def daily_attendance(
        self,
        attendance_date: date,
        now: datetime | None = None,
    ) -> list[DailyAttendance]:
        """Summarize every enrolled person for a date, including people with no scans."""
        local_now = (now or datetime.now().astimezone()).astimezone()
        date_key = attendance_date.isoformat()
        people = self.list_people()
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT person_id, occurred_at, direction FROM attendance_events
                   WHERE attendance_date = ? AND person_id IS NOT NULL
                   ORDER BY id""",
                (date_key,),
            ).fetchall()

        events_by_person: dict[int, list[tuple[datetime, str]]] = {}
        for row in rows:
            person_id = int(row["person_id"])
            events_by_person.setdefault(person_id, []).append(
                (datetime.fromisoformat(str(row["occurred_at"])), str(row["direction"]))
            )

        summaries: list[DailyAttendance] = []
        for person in people:
            events = events_by_person.get(person.id, [])
            first_in = next((stamp for stamp, kind in events if kind == "IN"), None)
            final_out = next(
                (stamp for stamp, kind in reversed(events) if kind == "OUT"),
                None,
            )
            unmatched_in = bool(events) and events[-1][1] == "IN"
            overdue = unmatched_in and (
                attendance_date < local_now.date()
                or (
                    attendance_date == local_now.date()
                    and local_now.time().replace(tzinfo=None) >= OUT_DEADLINE
                )
            )
            summaries.append(
                DailyAttendance(
                    person=person,
                    first_in=first_in,
                    final_out=final_out,
                    late=first_in is not None and first_in.time() > LATE_AFTER,
                    unmatched_in=unmatched_in,
                    overdue=overdue,
                )
            )
        return summaries

    def counts(self) -> tuple[int, int, int]:
        with self.connection() as conn:
            people = conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
            cards = conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0]
            events = conn.execute("SELECT COUNT(*) FROM verification_events").fetchone()[0]
        return int(people), int(cards), int(events)

    def recent_events(self) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return conn.execute(
                """SELECT e.*, p.name FROM verification_events e
                   LEFT JOIN people p ON p.id = e.person_id
                   ORDER BY e.id DESC"""
            ).fetchall()

    @staticmethod
    def _person(row: sqlite3.Row, cards: tuple[str, ...]) -> Person:
        return Person(
            int(row["id"]),
            str(row["name"]),
            str(row["grade"]),
            str(row["section"]),
            Path(row["photo_path"]),
            bytes(row["face_template"]),
            str(row["face_model_id"] or "legacy-unversioned"),
            cards,
        )
