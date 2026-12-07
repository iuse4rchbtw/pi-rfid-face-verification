from __future__ import annotations

import argparse
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .config import Settings
from .database import Database, normalize_uid
from .faces import DemoFaceEngine, OpenCVSFaceEngine
from .hardware import MockRFIDReader, PN532Reader
from .models import FaceEngine, Person, RFIDReader

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class EnrollmentImage:
    """Image plus grade/section metadata parsed from its directory path."""

    grade: str
    section: str
    last_name: str
    path: Path


@dataclass(frozen=True)
class PreparedEnrollment:
    """A discovered image with a face template ready for a card tap."""

    image: EnrollmentImage
    face_template: bytes


def parse_image_path(image_path: Path, root: Path) -> EnrollmentImage:
    """Read grade and section from folders, ignoring the filename's first token."""
    relative = image_path.relative_to(root)
    if len(relative.parts) != 3:
        raise ValueError("Expected the layout <grade>/<section>/<class number> <last name>.<ext>.")
    grade, section, filename = relative.parts
    filename_parts = Path(filename).stem.split(maxsplit=1)
    if len(filename_parts) != 2 or not filename_parts[1].strip():
        raise ValueError("Filename must include a class number followed by the last name.")
    # Class numbers such as B01 are intentionally discarded; the app stores the
    # surname together with the grade and section read from the parent folders.
    last_name = " ".join(filename_parts[1].split())
    return EnrollmentImage(grade.strip(), section.strip(), last_name, image_path)


def discover_images(root: Path) -> tuple[list[EnrollmentImage], list[str]]:
    """Discover images only at grade/section/image depth and report bad names."""
    if not root.is_dir():
        raise ValueError(f"Image parent folder does not exist: {root}")

    records: list[EnrollmentImage] = []
    issues: list[str] = []
    for grade_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for section_dir in sorted(path for path in grade_dir.iterdir() if path.is_dir()):
            for image_path in sorted(
                path
                for path in section_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ):
                try:
                    records.append(parse_image_path(image_path, root))
                except ValueError as exc:
                    issues.append(f"{image_path}: {exc}")
    return records, issues


def _read_terminal_commands(commands: queue.Queue[str], stop: threading.Event) -> None:
    """Read skip/quit commands separately while the main thread polls RFID."""
    while not stop.is_set():
        try:
            line = input().strip()
        except EOFError:
            commands.put("quit")
            return
        commands.put(line)


def _make_face_engine(settings: Settings) -> FaceEngine:
    if settings.face_engine == "demo":
        return DemoFaceEngine()
    return OpenCVSFaceEngine(
        settings.detector_model,
        settings.recognizer_model,
        settings.face_threshold,
    )


def _make_reader(settings: Settings) -> RFIDReader:
    if settings.rfid_reader == "mock":
        return MockRFIDReader()
    return PN532Reader(
        settings.pn532_i2c_address,
        settings.pn532_req_pin,
        settings.pn532_reset_pin,
    )


def _prepare_enrollments(
    images: list[EnrollmentImage],
    face_engine: FaceEngine,
) -> list[PreparedEnrollment]:
    """Generate embeddings up front so bad photos are skipped before card taps."""
    prepared: list[PreparedEnrollment] = []
    for index, image in enumerate(images, start=1):
        try:
            template = face_engine.enroll(image.path)
        except Exception as exc:
            print(f"Skipping {image.path}: could not read one face ({exc})", file=sys.stderr)
            continue
        prepared.append(PreparedEnrollment(image, template))
        print(
            f"Prepared {index}/{len(images)}: {image.grade}/{image.section}/{image.last_name}"
        )
    return prepared


def _assign_enrollment_names(
    enrollments: list[PreparedEnrollment],
    existing_people: list[Person],
) -> list[str]:
    """Append sequential suffixes to repeated surnames within each grade/section."""
    used_suffixes: dict[tuple[str, str, str], set[int]] = {}
    for person in existing_people:
        match = re.fullmatch(r"(.+?)\s+(\d+)", person.name.strip())
        base_name = person.name.strip()
        suffix = 1
        if match and int(match.group(2)) >= 2:
            base_name = match.group(1)
            suffix = int(match.group(2))
        key = (person.grade.casefold(), person.section.casefold(), base_name.casefold())
        used_suffixes.setdefault(key, set()).add(suffix)

    assigned: list[str] = []
    for enrollment in enrollments:
        image = enrollment.image
        key = (image.grade.casefold(), image.section.casefold(), image.last_name.casefold())
        suffixes = used_suffixes.setdefault(key, set())
        if not suffixes:
            name = image.last_name
            suffixes.add(1)
        else:
            suffix = max(suffixes) + 1
            name = f"{image.last_name} {suffix}"
            suffixes.add(suffix)
        assigned.append(name)
    return assigned


def _command_action(line: str, mock_mode: bool) -> tuple[str, str | None]:
    """Parse terminal controls and mock UID input without mixing them with scans."""
    command = line.strip()
    lowered = command.lower()
    if lowered in {"q", "quit", "exit"}:
        return "quit", None
    if lowered in {"s", "skip", "next"}:
        return "skip", None
    if lowered in {"h", "help", "?"}:
        return "help", None
    if mock_mode:
        candidate = command[4:].strip() if lowered.startswith("uid ") else command
        try:
            return "uid", normalize_uid(candidate)
        except ValueError:
            return "invalid", None
    return "invalid", None


def _wait_for_card(
    reader: RFIDReader,
    commands: queue.Queue[str],
    mock_mode: bool,
    previous_uid: str | None,
    previous_uid_at: float,
) -> tuple[str, str | None, float]:
    """Wait for one distinct card tap or an operator skip/quit command."""
    print("Tap the person's card. Type 'skip' or 'quit' in the terminal if needed.")
    while True:
        try:
            line = commands.get_nowait()
        except queue.Empty:
            line = None
        if line is not None:
            action, uid = _command_action(line, mock_mode)
            if action != "invalid":
                if action == "help":
                    print("Commands: skip/next, quit; mock mode also accepts a UID or 'uid <hex>'.")
                    continue
                if action == "uid":
                    if uid is None:
                        continue
                    return "uid", uid, time.monotonic()
                return action, None, time.monotonic()
            print("Unknown command. Type 'help' to see options.")
            continue

        if mock_mode:
            time.sleep(0.1)
            continue

        uid = reader.read_uid(0.25)
        if uid is None:
            continue
        normalized = normalize_uid(uid)
        now = time.monotonic()
        # A card held against the reader is often returned on every poll. Suppress
        # repeats briefly; database duplicate checks below protect the next record.
        if normalized == previous_uid and now - previous_uid_at < 2.0:
            continue
        return "uid", normalized, now


def register_directory(
    root: Path,
    settings: Settings,
    database: Database,
    reader: RFIDReader,
    face_engine: FaceEngine,
) -> int:
    """Assign one card tap to each prepared face, continuing until the list ends."""
    try:
        return _register_directory(root, settings, database, reader, face_engine)
    finally:
        # Also release I2C resources when the directory is empty or setup fails.
        reader.close()


def _register_directory(
    root: Path,
    settings: Settings,
    database: Database,
    reader: RFIDReader,
    face_engine: FaceEngine,
) -> int:
    images, issues = discover_images(root)
    for issue in issues:
        print(f"Skipping malformed image path: {issue}", file=sys.stderr)
    if not images:
        print(f"No supported face images found in {root}", file=sys.stderr)
        return 1

    print(f"Found {len(images)} image(s). Preparing face templates...")
    prepared = _prepare_enrollments(images, face_engine)
    if not prepared:
        print("No images could be prepared; no cards were registered.", file=sys.stderr)
        return 1

    enrollment_names = _assign_enrollment_names(prepared, database.list_people())
    mock_mode = settings.rfid_reader == "mock"
    if mock_mode:
        print("Mock RFID mode: enter a card UID in the terminal for each image.")
    commands: queue.Queue[str] = queue.Queue()
    stop_commands = threading.Event()
    command_thread = threading.Thread(
        target=_read_terminal_commands,
        args=(commands, stop_commands),
        daemon=True,
    )
    command_thread.start()

    completed = 0
    skipped = 0
    previous_uid: str | None = None
    previous_uid_at = 0.0
    photos_dir = settings.data_dir / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    try:
        for index, (item, enrollment_name) in enumerate(
            zip(prepared, enrollment_names, strict=True),
            start=1,
        ):
            image = item.image
            print(
                f"\n[{index}/{len(prepared)}] "
                f"{image.grade}/{image.section}/{enrollment_name}"
            )
            while True:
                action, uid, previous_uid_at = _wait_for_card(
                    reader,
                    commands,
                    mock_mode,
                    previous_uid,
                    previous_uid_at,
                )
                if action == "quit":
                    print(f"Stopped. Registered {completed}; skipped {skipped}.")
                    return 0
                if action == "skip":
                    skipped += 1
                    print(f"Skipped {image.last_name}.")
                    break
                if uid is None:
                    continue
                previous_uid = uid
                existing = database.find_person_by_card(uid)
                if existing is not None:
                    print(
                        f"Card {uid} is already assigned to {existing.name}; "
                        "remove it and tap a different card."
                    )
                    continue

                photo_copy = photos_dir / f"{uuid.uuid4().hex}{image.path.suffix.lower()}"
                try:
                    shutil.copy2(image.path, photo_copy)
                    database.create_person(
                        enrollment_name,
                        image.grade,
                        image.section,
                        photo_copy,
                        item.face_template,
                        [uid],
                        face_model_id=face_engine.template_id,
                    )
                except Exception as exc:
                    photo_copy.unlink(missing_ok=True)
                    print(f"Could not register {image.last_name}: {exc}", file=sys.stderr)
                    continue
                completed += 1
                print(f"Registered {image.last_name} to card {uid}.")
                break
    finally:
        stop_commands.set()

    print(f"Finished. Registered {completed}; skipped {skipped}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Bulk-register face photos stored as <parent>/<grade>/<section>/"
            "<class number> <last name>.<image extension>."
        )
    )
    parser.add_argument(
        "image_parent",
        type=Path,
        help="Parent directory containing grade/section/image folders.",
    )
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        database = Database(settings.data_dir / "verification.sqlite3")
        face_engine = _make_face_engine(settings)
        reader = _make_reader(settings)
        return register_directory(args.image_parent.expanduser(), settings, database, reader, face_engine)
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Mass enrollment failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
