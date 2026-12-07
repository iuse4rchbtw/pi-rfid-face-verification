from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Person:
    """One local enrollee and the RFID cards that refer to them."""

    id: int
    name: str
    grade: str
    section: str
    photo_path: Path
    face_template: bytes
    face_model_id: str = "legacy-unversioned"
    cards: tuple[str, ...] = ()


@dataclass(frozen=True)
class FaceMatch:
    """Comparison result; score is cosine similarity for the OpenCV engine."""

    matched: bool
    score: float


@dataclass(frozen=True)
class DailyAttendance:
    """Attendance summary for one enrolled person on one local calendar day."""

    person: Person
    first_in: datetime | None
    final_out: datetime | None
    late: bool
    unmatched_in: bool
    overdue: bool


class RFIDReader(Protocol):
    """Reader interface shared by the mock and PN532 hardware drivers."""

    def read_uid(self, timeout_seconds: float) -> str | None: ...

    def close(self) -> None: ...


class Camera(Protocol):
    """A camera frame source that can be started lazily and closed after use."""

    def capture(self) -> Any: ...

    def close(self) -> None: ...


class FaceEngine(Protocol):
    """Face template creation and live-frame comparison interface."""

    name: str
    template_id: str

    def enroll(self, photo_path: Path) -> bytes: ...

    def verify(self, template: bytes, image: Any) -> FaceMatch: ...
