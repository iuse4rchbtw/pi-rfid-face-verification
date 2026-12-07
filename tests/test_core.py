import io
import os
import queue
import sqlite3
import tempfile
import threading
import unittest
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime
from types import ModuleType, SimpleNamespace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

from pi_face_verify.config import Settings
from pi_face_verify.database import Database, normalize_uid
from pi_face_verify.faces import (
    DemoFaceEngine,
    FaceDetectionError,
    OpenCVSFaceEngine,
    verify_from_camera,
)
from pi_face_verify.gui import App
from pi_face_verify.hardware import MockRFIDReader, PN532Reader
from pi_face_verify.mass_enroll import (
    _command_action,
    _make_reader,
    discover_images,
    register_directory,
)
from pi_face_verify.models import FaceMatch


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.photo = root / "photo.jpg"
        self.photo.write_bytes(b"enrollment-photo")
        self.database = Database(root / "app.sqlite3")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_persists_person_and_multiple_cards(self) -> None:
        person = self.database.create_person(
            "Ada Lovelace", "10", "B", self.photo, b"face-template", ["04:a1:02:ff", "10-20"]
        )

        found = self.database.find_person_by_card("04 A1 02 FF")

        self.assertIsNotNone(found)
        self.assertEqual(found.id, person.id)
        self.assertEqual(found.cards, ("04A102FF", "1020"))
        self.assertEqual(found.face_model_id, "legacy-unversioned")
        self.assertEqual(self.database.counts(), (1, 2, 0))

    def test_updates_and_deletes_person_without_losing_audit_history(self) -> None:
        person = self.database.create_person(
            "Ada Lovelace",
            "10",
            "B",
            self.photo,
            b"face-template",
            ["04A102FF"],
        )
        self.database.record_verification(
            "04A102FF",
            person.id,
            True,
            0.91,
            "Face matched",
            125.0,
        )

        self.database.update_person_details(person.id, "  Ada Byron  ", " 11 ", " C ")
        updated = self.database.get_person(person.id)
        self.assertIsNotNone(updated)
        self.assertEqual(
            (updated.name, updated.grade, updated.section),
            ("Ada Byron", "11", "C"),
        )
        self.assertEqual(updated.cards, ("04A102FF",))
        self.assertEqual(updated.photo_path, self.photo)
        self.assertEqual(updated.face_template, b"face-template")

        deleted = self.database.delete_person(person.id)
        self.assertEqual(deleted.id, person.id)
        self.assertEqual(deleted.cards, ("04A102FF",))
        self.assertIsNone(self.database.find_person_by_card("04A102FF"))
        self.assertEqual(self.database.counts(), (0, 0, 1))
        event = self.database.recent_events()[0]
        self.assertIsNone(event["person_id"])
        self.assertEqual(event["uid"], "04A102FF")
        with self.assertRaisesRegex(ValueError, "no longer exists"):
            self.database.delete_person(person.id)

    def test_recent_events_returns_all_records(self) -> None:
        for index in range(1, 13):
            self.database.record_verification(
                f"{index:02X}",
                None,
                False,
                None,
                "Unregistered card",
            )

        events = self.database.recent_events()

        self.assertEqual(len(events), 12)
        self.assertEqual(events[0]["uid"], "0C")
        self.assertEqual(events[-1]["uid"], "01")

    def test_attendance_scans_alternate_in_and_out_per_person_and_date(self) -> None:
        person = self.database.create_person(
            "Ada Lovelace", "10", "B", self.photo, b"face-template", ["04A102FF"]
        )
        first_day = date(2026, 3, 10)
        scans = [
            datetime(2026, 3, 10, 7, 0),
            datetime(2026, 3, 10, 12, 0),
            datetime(2026, 3, 10, 13, 0),
            datetime(2026, 3, 10, 17, 0),
        ]

        directions = [
            self.database.record_attendance_scan(person.id, scan)[0]
            for scan in scans
        ]

        self.assertEqual(directions, ["IN", "OUT", "IN", "OUT"])
        with self.database.connection() as conn:
            raw_directions = [
                row["direction"]
                for row in conn.execute(
                    "SELECT direction FROM attendance_events ORDER BY id"
                )
            ]
        self.assertEqual(raw_directions, directions)

        next_day = datetime(2026, 3, 11, 8, 0)
        self.assertEqual(self.database.record_attendance_scan(person.id, next_day)[0], "IN")
        daily = self.database.daily_attendance(
            first_day,
            now=datetime(2026, 3, 10, 18, 30),
        )[0]
        self.assertEqual(daily.first_in, scans[0].astimezone())
        self.assertEqual(daily.final_out, scans[-1].astimezone())
        self.assertFalse(daily.unmatched_in)

    def test_attendance_late_cutoff_is_strictly_after_705(self) -> None:
        on_time = self.database.create_person(
            "On Time", "10", "B", self.photo, b"on-time", ["00000001"]
        )
        late = self.database.create_person(
            "Late", "10", "B", self.photo, b"late", ["00000002"]
        )
        report_date = date(2026, 3, 10)
        self.database.record_attendance_scan(on_time.id, datetime(2026, 3, 10, 7, 5, 0))
        self.database.record_attendance_scan(late.id, datetime(2026, 3, 10, 7, 5, 1))

        attendance = {
            row.person.id: row
            for row in self.database.daily_attendance(
                report_date,
                now=datetime(2026, 3, 10, 8, 0),
            )
        }

        self.assertFalse(attendance[on_time.id].late)
        self.assertTrue(attendance[late.id].late)

    def test_unmatched_in_becomes_overdue_at_1800(self) -> None:
        person = self.database.create_person(
            "Ada Lovelace", "10", "B", self.photo, b"face-template", ["04A102FF"]
        )
        report_date = date(2026, 3, 10)
        self.database.record_attendance_scan(person.id, datetime(2026, 3, 10, 8, 0))

        before_deadline = self.database.daily_attendance(
            report_date,
            now=datetime(2026, 3, 10, 17, 59, 59),
        )[0]
        at_deadline = self.database.daily_attendance(
            report_date,
            now=datetime(2026, 3, 10, 18, 0),
        )[0]

        self.assertTrue(before_deadline.unmatched_in)
        self.assertFalse(before_deadline.overdue)
        self.assertTrue(at_deadline.overdue)

    def test_daily_attendance_includes_people_with_no_events(self) -> None:
        scanned = self.database.create_person(
            "Scanned", "10", "B", self.photo, b"scanned", ["00000001"]
        )
        absent = self.database.create_person(
            "No Scan", "10", "B", self.photo, b"absent", ["00000002"]
        )
        report_date = date(2026, 3, 10)
        self.database.record_attendance_scan(scanned.id, datetime(2026, 3, 10, 8, 0))
        self.database.record_attendance_scan(scanned.id, datetime(2026, 3, 10, 12, 0))

        attendance = {
            row.person.id: row
            for row in self.database.daily_attendance(
                report_date,
                now=datetime(2026, 3, 10, 13, 0),
            )
        }

        self.assertEqual(set(attendance), {scanned.id, absent.id})
        self.assertEqual(attendance[scanned.id].first_in.hour, 8)
        self.assertEqual(attendance[scanned.id].final_out.hour, 12)
        self.assertIsNone(attendance[absent.id].first_in)
        self.assertIsNone(attendance[absent.id].final_out)
        self.assertFalse(attendance[absent.id].late)
        self.assertFalse(attendance[absent.id].unmatched_in)

    def test_migrates_existing_people_to_unknown_model_and_reenroll_preserves_cards(self) -> None:
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute(
                """CREATE TABLE people (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    grade TEXT NOT NULL,
                    section TEXT NOT NULL,
                    photo_path TEXT NOT NULL,
                    face_template BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                """INSERT INTO people (id, name, grade, section, photo_path, face_template)
                   VALUES (1, 'Ada', '10', 'B', ?, ?)""",
                (str(self.photo), b"old-template"),
            )
            connection.execute(
                """CREATE TABLE cards (
                    uid TEXT PRIMARY KEY,
                    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute("INSERT INTO cards (uid, person_id) VALUES ('0102', 1)")
            connection.execute(
                """CREATE TABLE verification_events (
                    id INTEGER PRIMARY KEY,
                    uid TEXT NOT NULL,
                    person_id INTEGER,
                    success INTEGER NOT NULL,
                    score REAL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                """INSERT INTO verification_events (uid, person_id, success, score, detail)
                   VALUES ('0102', 1, 1, 0.9, 'Old verification')"""
            )
            connection.commit()
        finally:
            connection.close()

        migrated = Database(legacy_path)
        with migrated.connection() as conn:
            attendance_table = conn.execute(
                """SELECT 1 FROM sqlite_master
                   WHERE type = 'table' AND name = 'attendance_events'"""
            ).fetchone()
        self.assertIsNotNone(attendance_table)
        old_person = migrated.get_person(1)
        self.assertIsNotNone(old_person)
        self.assertEqual(old_person.face_model_id, "legacy-unversioned")

        migrated.update_face_template(1, self.photo, b"new-template", "model-sha256")
        updated = migrated.find_person_by_card("0102")
        self.assertEqual(updated.face_template, b"new-template")
        self.assertEqual(updated.face_model_id, "model-sha256")
        self.assertEqual(updated.cards, ("0102",))
        old_event = migrated.recent_events()[0]
        self.assertIsNone(old_event["latency_ms"])
        migrated.record_verification("0102", 1, True, 0.95, "New verification", 321.5)
        new_event = migrated.recent_events()[0]
        self.assertEqual(new_event["latency_ms"], 321.5)

    def test_duplicate_card_rolls_back_person_creation(self) -> None:
        self.database.create_person("First", "9", "A", self.photo, b"first", ["0102"])

        with self.assertRaisesRegex(ValueError, "already registered"):
            self.database.create_person("Second", "9", "A", self.photo, b"second", ["0304", "0102"])

        self.assertEqual(self.database.counts(), (1, 1, 0))

    def test_rejects_malformed_or_repeated_uids(self) -> None:
        with self.assertRaises(ValueError):
            normalize_uid("not-a-card")
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.database.create_person("Ada", "10", "B", self.photo, b"x", ["aabb", "AA:BB"])


class AdapterTests(unittest.TestCase):
    def test_people_table_supports_keyboard_focus_and_row_selection(self) -> None:
        class FakeTree:
            def __init__(self) -> None:
                self.items = ["1", "2", "3"]
                self.focused = ""
                self.selected: list[str] = []
                self.seen: list[str] = []

            def get_children(self) -> list[str]:
                return self.items

            def focus(self, item: str | None = None) -> str:
                if item is not None:
                    self.focused = item
                return self.focused

            def selection(self) -> tuple[str, ...]:
                return tuple(self.selected)

            def selection_set(self, item: str) -> None:
                self.selected = [item]

            def see(self, item: str) -> None:
                self.seen.append(item)

            def focus_set(self) -> None:
                return

        class FakeNotebook:
            def __init__(self) -> None:
                self.selected = None

            def select(self, page: object) -> None:
                self.selected = page

        class Status:
            def set(self, _value: str) -> None:
                return

        app = App.__new__(App)
        app.people_tree = FakeTree()
        app.people_page = object()
        app.notebook = FakeNotebook()
        app.status_var = Status()

        self.assertEqual(app._focus_people_table(), "break")
        self.assertIs(app.notebook.selected, app.people_page)
        self.assertEqual(app.people_tree.selection(), ("1",))
        app._move_person_selection(1)
        self.assertEqual(app.people_tree.selection(), ("2",))
        app._move_person_selection(-1)
        self.assertEqual(app.people_tree.selection(), ("1",))
        app._move_person_selection(-1)
        self.assertEqual(app.people_tree.selection(), ("1",))

    def test_managed_photo_cleanup_preserves_shared_and_external_photos(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "app-data"
            managed_photo = data_dir / "photos" / "shared.jpg"
            managed_photo.parent.mkdir(parents=True)
            managed_photo.write_bytes(b"managed-photo")
            external_photo = root / "external.jpg"
            external_photo.write_bytes(b"external-photo")
            database = Database(data_dir / "verification.sqlite3")
            first = database.create_person(
                "First", "10", "A", managed_photo, b"first-template", ["00000001"]
            )
            second = database.create_person(
                "Second", "10", "A", managed_photo, b"second-template", ["00000002"]
            )
            app = App.__new__(App)
            app.settings = SimpleNamespace(data_dir=data_dir)
            app.database = database

            app._remove_managed_photo(managed_photo)
            self.assertTrue(managed_photo.exists())

            database.delete_person(first.id)
            app._remove_managed_photo(managed_photo)
            self.assertTrue(managed_photo.exists())

            database.delete_person(second.id)
            app._remove_managed_photo(managed_photo)
            self.assertFalse(managed_photo.exists())

            app._remove_managed_photo(external_photo)
            self.assertTrue(external_photo.exists())

    def test_bulk_image_discovery_reads_all_grade_section_folders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "12" / "ABAD" / "B01 DELA CRUZ.png"
            second = root / "11" / "SANTOS" / "C07 REYES.jpg"
            malformed = root / "12" / "ABAD" / "NO_CLASS_NUMBER.jpeg"
            ignored = root / "12" / "ABAD" / "notes.txt"
            nested = root / "12" / "ABAD" / "archive" / "B02 NESTED.png"
            for path in (first, second, malformed, ignored, nested):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")

            records, issues = discover_images(root)

        self.assertEqual(
            [(record.grade, record.section, record.last_name) for record in records],
            [("11", "SANTOS", "REYES"), ("12", "ABAD", "DELA CRUZ")],
        )
        self.assertEqual(len(issues), 1)
        self.assertIn("class number", issues[0])

    def test_mock_mass_enrollment_accepts_uids_and_skip_controls(self) -> None:
        self.assertEqual(_command_action("uid 04:a1:02:ff", True), ("uid", "04A102FF"))
        self.assertEqual(_command_action("skip", True), ("skip", None))
        self.assertEqual(_command_action("quit", False), ("quit", None))
        self.assertEqual(_command_action("04A102FF", False), ("invalid", None))

    def test_bulk_enrollment_registers_each_face_from_mock_uid_input(self) -> None:
        class FakeFaceEngine:
            template_id = "fixture-model"

            def enroll(self, _path: Path) -> bytes:
                return b"fixture-template"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photos = [
                root / "12" / "ABAD" / "B01 DELA CRUZ.png",
                root / "12" / "ABAD" / "B02 DELA CRUZ.png",
                root / "12" / "SANTOS" / "B03 DELA CRUZ.png",
            ]
            for photo in photos:
                photo.parent.mkdir(parents=True, exist_ok=True)
                photo.write_bytes(b"fixture-photo")
            data_dir = root / "app-data"
            database = Database(data_dir / "verification.sqlite3")
            existing_photo = root / "existing.png"
            existing_photo.write_bytes(b"existing-photo")
            database.create_person(
                "DELA CRUZ",
                "12",
                "ABAD",
                existing_photo,
                b"existing-template",
                ["00000001"],
            )
            settings = SimpleNamespace(rfid_reader="mock", data_dir=data_dir)
            reader = MockRFIDReader()

            with (
                patch("pi_face_verify.mass_enroll._read_terminal_commands"),
                patch(
                    "pi_face_verify.mass_enroll._wait_for_card",
                    side_effect=[
                        ("uid", "04A102FF", 1.0),
                        ("uid", "05060708", 2.0),
                        ("uid", "090A0B0C", 3.0),
                    ],
                ),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                result = register_directory(
                    root,
                    settings,
                    database,
                    reader,
                    FakeFaceEngine(),
                )

            person = database.find_person_by_card("04A102FF")
            second_person = database.find_person_by_card("05060708")
            other_section_person = database.find_person_by_card("090A0B0C")
            self.assertEqual(result, 0)
            self.assertIsNotNone(person)
            self.assertEqual(
                (person.grade, person.section, person.name),
                ("12", "ABAD", "DELA CRUZ 2"),
            )
            self.assertIsNotNone(second_person)
            self.assertEqual(second_person.name, "DELA CRUZ 3")
            self.assertIsNotNone(other_section_person)
            self.assertEqual(
                (other_section_person.section, other_section_person.name),
                ("SANTOS", "DELA CRUZ"),
            )
            self.assertEqual(person.face_template, b"fixture-template")
            self.assertTrue(person.photo_path.is_file())

    def test_idle_status_resets_the_existing_window_instead_of_closing_it(self) -> None:
        class FakeWindow:
            def __init__(self) -> None:
                self.deiconified = False
                self.attributes_set: list[tuple[str, bool]] = []
                self.withdrawn = False

            def deiconify(self) -> None:
                self.deiconified = True

            def withdraw(self) -> None:
                self.withdrawn = True

            def attributes(self, key: str, value: bool) -> None:
                self.attributes_set.append((key, value))

            def lift(self) -> None:
                return

            def focus_force(self) -> None:
                return

        class FakeWidget:
            def __init__(self) -> None:
                self.options: dict[str, object] = {}
                self.hidden = False

            def configure(self, **kwargs: object) -> None:
                self.options.update(kwargs)

            def place_forget(self) -> None:
                self.hidden = True

            def place(self, **_kwargs: object) -> None:
                self.hidden = False

        class FakeRoot:
            def __init__(self) -> None:
                self.withdrawn = False
                self.deiconified = True

            @staticmethod
            def winfo_screenwidth() -> int:
                return 1280

            @staticmethod
            def winfo_screenheight() -> int:
                return 720

            def withdraw(self) -> None:
                self.withdrawn = True
                self.deiconified = False

            def deiconify(self) -> None:
                self.deiconified = True
                self.withdrawn = False

            def lift(self) -> None:
                return

            def focus_force(self) -> None:
                return

            def after(self, _delay: int, _callback: Callable[[], None]) -> str:
                return "result-flash"

            def after_cancel(self, _callback_id: str) -> None:
                return

        app = App.__new__(App)
        app.root = FakeRoot()
        app.preview_window = FakeWindow()
        app.preview_window.withdrawn = True
        app.preview_label = FakeWidget()
        app.preview_identity = FakeWidget()
        app.preview_result = FakeWidget()
        app.preview_cancel_button = FakeWidget()
        app.mock_kiosk_entry = None
        app.preview_image = object()
        app.display_mode = "result"
        app.active_surface = "admin"
        app.result_flash_after = None

        app._reset_display_to_idle()

        self.assertEqual(app.display_mode, "idle")
        self.assertEqual(app.preview_label.options["text"], "Waiting for card scan...")
        self.assertFalse(app.preview_window.deiconified)
        self.assertFalse(app.root.withdrawn)
        self.assertEqual(app.active_surface, "admin")
        self.assertEqual(app.preview_size, (1280, 720))
        self.assertIsNone(app.preview_image)

        person = SimpleNamespace(name="Ada", grade="10", section="A")
        app._open_camera_preview(person)
        app._show_verification_status(person)
        long_message = "Multiple faces were detected; ask other people to leave the camera view."
        app._show_access_result("ACCESS DENIED", long_message, "#b42318")
        self.assertEqual(app.preview_identity.options["text"], long_message)
        self.assertEqual(app.preview_identity.options["wraplength"], 1050)
        self.assertEqual(app.preview_identity.options["justify"], "center")
        app._reset_display_to_idle()
        self.assertFalse(app.preview_window.deiconified)
        self.assertFalse(app.root.withdrawn)
        self.assertEqual(app.active_surface, "admin")

        app._show_kiosk_window()
        app._reset_display_to_idle()
        self.assertTrue(app.preview_window.deiconified)
        self.assertTrue(app.root.withdrawn)
        self.assertEqual(app.active_surface, "kiosk")

    def test_f12_switches_between_mutually_exclusive_windows(self) -> None:
        class FakeWindow:
            def __init__(self) -> None:
                self.visible = True

            def withdraw(self) -> None:
                self.visible = False

            def deiconify(self) -> None:
                self.visible = True

            def attributes(self, _key: str, _value: bool) -> None:
                return

            def lift(self) -> None:
                return

            def focus_force(self) -> None:
                return

        class FakeRoot(FakeWindow):
            pass

        app = App.__new__(App)
        app.root = FakeRoot()
        app.preview_window = FakeWindow()
        app.mock_kiosk_entry = None

        app._show_admin_window()
        self.assertTrue(app.root.visible)
        self.assertFalse(app.preview_window.visible)

        app._show_kiosk_window()
        self.assertFalse(app.root.visible)
        self.assertTrue(app.preview_window.visible)

    def test_mock_kiosk_focuses_uid_entry_and_feeds_scanned_uid(self) -> None:
        class FakeWindow:
            def __init__(self) -> None:
                self.visible = False

            def deiconify(self) -> None:
                self.visible = True

            def attributes(self, _key: str, _value: bool) -> None:
                return

            def lift(self) -> None:
                return

            def focus_force(self) -> None:
                return

        class FakeVariable:
            def __init__(self, value: str) -> None:
                self.value = value

            def get(self) -> str:
                return self.value

            def set(self, value: str) -> None:
                self.value = value

        class FakeEntry:
            focused = False

            def focus_set(self) -> None:
                self.focused = True

        class FakeRoot(FakeWindow):
            def withdraw(self) -> None:
                self.visible = False

        app = App.__new__(App)
        app.root = FakeRoot()
        app.preview_window = FakeWindow()
        app.mock_kiosk_entry = FakeEntry()
        app.reader = MockRFIDReader()
        app.demo_uid_var = FakeVariable("04A102FF")

        app._show_kiosk_window()
        self.assertTrue(app.mock_kiosk_entry.focused)

        app._simulate_scan()

        self.assertEqual(app.reader.read_uid(0.01), "04A102FF")
        self.assertEqual(app.demo_uid_var.get(), "")

    def test_scans_during_verification_are_queued_not_dropped(self) -> None:
        class Status:
            value = ""

            def set(self, value: str) -> None:
                self.value = value

        app = App.__new__(App)
        app.scan_callback = None
        app.verification_in_progress = True
        app.result_flash_after = None
        app.pending_uids = deque()
        app.status_var = Status()

        app._handle_uid("04:a1:02:ff")

        self.assertEqual(app.pending_uids, deque(["04A102FF"]))
        self.assertIn("accepted", app.status_var.value)

    def test_face_detection_scales_large_photos_before_yunet(self) -> None:
        class FakeImage:
            def __init__(self, height: int, width: int):
                self.shape = (height, width, 3)

        class FakeCV2:
            INTER_AREA = 1
            INTER_CUBIC = 2

            def resize(self, _image: FakeImage, size: tuple[int, int], interpolation: int):
                self.size = size
                self.interpolation = interpolation
                return FakeImage(size[1], size[0])

        class NoFaceDetector:
            def setInputSize(self, size: tuple[int, int]) -> None:
                self.input_size = size

            def detect(self, _image: FakeImage) -> tuple[None, None]:
                return None, None

        engine = object.__new__(OpenCVSFaceEngine)
        engine._cv2 = FakeCV2()
        engine._detector = NoFaceDetector()

        with self.assertRaisesRegex(FaceDetectionError, "tighter crop"):
            engine._embedding(FakeImage(3000, 4000))

        self.assertEqual(engine._cv2.size, (1280, 960))
        self.assertEqual(engine._detector.input_size, (1280, 960))

    def test_demo_engine_only_accepts_identical_image_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            enrolled = Path(directory) / "enrolled.jpg"
            identical = Path(directory) / "copy.jpg"
            different = Path(directory) / "different.jpg"
            enrolled.write_bytes(b"image bytes")
            identical.write_bytes(b"image bytes")
            different.write_bytes(b"different image bytes")
            engine = DemoFaceEngine()
            template = engine.enroll(enrolled)

            self.assertTrue(engine.verify(template, identical).matched)
            self.assertFalse(engine.verify(template, different).matched)

    def test_mock_reader_and_pn532_uid_format_are_hardware_independent(self) -> None:
        reader = MockRFIDReader()
        reader.feed("04AABBCC")

        self.assertEqual(reader.read_uid(0.1), "04AABBCC")
        self.assertEqual(PN532Reader.format_uid(bytes([0x04, 0x01, 0x02, 0xFF])), "040102FF")

    def test_pn532_reader_uses_i2c_request_and_reset_pins(self) -> None:
        class FakePin:
            def __init__(self, pin: object):
                self.pin = pin
                self.deinitialized = False

            def deinit(self) -> None:
                self.deinitialized = True

        class FakeI2C:
            def __init__(self, scl: object, sda: object):
                self.scl = scl
                self.sda = sda
                self.deinitialized = False

            def deinit(self) -> None:
                self.deinitialized = True

        class FakePN532:
            def __init__(self, i2c: FakeI2C, **kwargs: object):
                self.i2c = i2c
                self.kwargs = kwargs
                self.firmware_version = (1, 2, 3)
                self.configured = False

            def SAM_configuration(self) -> None:
                self.configured = True

        pins = SimpleNamespace(SCL=object(), SDA=object(), D12=object(), D6=object())
        busio = SimpleNamespace(I2C=FakeI2C)
        digitalio = SimpleNamespace(DigitalInOut=FakePin)
        pn532_module = ModuleType("adafruit_pn532.i2c")
        pn532_module.PN532_I2C = FakePN532
        modules = {
            "board": pins,
            "busio": busio,
            "digitalio": digitalio,
            "adafruit_pn532": ModuleType("adafruit_pn532"),
            "adafruit_pn532.i2c": pn532_module,
        }

        with patch.dict("sys.modules", modules):
            reader = PN532Reader(0x24, "D12", "D6")

        self.assertEqual(reader._pn532.i2c.scl, pins.SCL)
        self.assertEqual(reader._pn532.i2c.sda, pins.SDA)
        self.assertEqual(reader._pn532.kwargs["address"], 0x24)
        self.assertIs(reader._pn532.kwargs["req"], reader._req)
        self.assertIs(reader._pn532.kwargs["reset"], reader._reset)
        self.assertTrue(reader._pn532.configured)

        reader.close()
        self.assertTrue(reader._req.deinitialized)
        self.assertTrue(reader._reset.deinitialized)
        self.assertTrue(reader._i2c.deinitialized)

    def test_camera_waits_for_a_face_then_verifies(self) -> None:
        class CameraStub:
            def capture(self) -> int:
                return 1

        class FaceEngineStub:
            def __init__(self) -> None:
                self.calls = 0

            def verify(self, _template: bytes, _image: int) -> FaceMatch:
                self.calls += 1
                if self.calls < 3:
                    raise FaceDetectionError(0)
                return FaceMatch(True, 0.9)

        # Simulate someone stepping into view after two empty camera frames.
        match = verify_from_camera(CameraStub(), FaceEngineStub(), b"template", 1.0)

        self.assertTrue(match.matched)
        self.assertEqual(match.score, 0.9)

    def test_attendance_records_only_after_successful_face_verification(self) -> None:
        class ToggleFaceEngine:
            matched = True

            def verify(self, _template: bytes, _image: object) -> FaceMatch:
                return FaceMatch(self.matched, 0.9)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo = root / "photo.jpg"
            photo.write_bytes(b"enrollment-photo")
            database = Database(root / "app.sqlite3")
            person = database.create_person(
                "Ada Lovelace",
                "10",
                "B",
                photo,
                b"face-template",
                ["04A102FF"],
            )
            engine = ToggleFaceEngine()
            app = App.__new__(App)
            app.database = database
            app.face_engine = engine
            app.camera = None
            app.events = queue.Queue()

            app._verify_worker(person, "04A102FF", object(), False, None, None)
            success_result = app.events.get_nowait()[1]
            self.assertTrue(success_result[2])
            self.assertEqual(success_result[7][0], "IN")

            engine.matched = False
            app._verify_worker(person, "04A102FF", object(), False, None, None)
            failed_result = app.events.get_nowait()[1]
            self.assertFalse(failed_result[2])
            self.assertIsNone(failed_result[7])
            with database.connection() as conn:
                event_count = conn.execute(
                    "SELECT COUNT(*) FROM attendance_events WHERE person_id = ?",
                    (person.id,),
                ).fetchone()[0]
            self.assertEqual(event_count, 1)

    def test_camera_aborts_immediately_when_multiple_faces_are_detected(self) -> None:
        class CameraStub:
            captures = 0

            def capture(self) -> int:
                self.captures += 1
                return self.captures

        class MultipleFacesEngine:
            def verify(self, _template: bytes, _image: int) -> FaceMatch:
                raise FaceDetectionError(2)

        camera = CameraStub()
        wait_updates: list[tuple[float, int]] = []
        with self.assertRaisesRegex(FaceDetectionError, "found 2"):
            verify_from_camera(
                camera,
                MultipleFacesEngine(),
                b"template",
                timeout_seconds=5,
                on_wait=lambda remaining, count: wait_updates.append((remaining, count)),
            )

        self.assertEqual(camera.captures, 1)
        self.assertEqual(wait_updates, [])

    def test_camera_wait_stops_at_timeout(self) -> None:
        class CameraStub:
            def capture(self) -> int:
                return 1

        class NoFaceEngine:
            def verify(self, _template: bytes, _image: int) -> FaceMatch:
                raise FaceDetectionError(0)

        with self.assertRaisesRegex(TimeoutError, "within 0.01 seconds"):
            verify_from_camera(CameraStub(), NoFaceEngine(), b"template", 0.01)

    def test_camera_publishes_preview_frames_and_honors_cancel(self) -> None:
        cancelled = threading.Event()
        published: list[int] = []

        class CameraStub:
            def capture(self) -> int:
                return 1

        class UnusedEngine:
            def verify(self, _template: bytes, _image: int) -> FaceMatch:
                raise AssertionError("Cancellation should happen before inference.")

        def cancel_after_preview(frame: int) -> None:
            published.append(frame)
            cancelled.set()

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            verify_from_camera(
                CameraStub(),
                UnusedEngine(),
                b"template",
                on_frame=cancel_after_preview,
                cancel_event=cancelled,
            )
        self.assertEqual(published, [1])


class ConfigurationTests(unittest.TestCase):
    def test_mass_enrollment_reader_follows_pi_rfid_reader(self) -> None:
        root = Path(tempfile.gettempdir())
        with patch.dict(os.environ, {"PI_RFID_READER": "mock"}, clear=True):
            mock_settings = Settings.from_env(root)
        self.assertIsInstance(_make_reader(mock_settings), MockRFIDReader)

        with patch.dict(os.environ, {"PI_RFID_READER": "pn532"}, clear=True):
            pn532_settings = Settings.from_env(root)
        with patch("pi_face_verify.mass_enroll.PN532Reader") as pn532_reader:
            _make_reader(pn532_settings)
        pn532_reader.assert_called_once_with(0x24, "D12", "D6")

    def test_normal_startup_defaults_to_production_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings.from_env(root)

        self.assertEqual(settings.rfid_reader, "pn532")
        self.assertEqual(settings.pn532_i2c_address, 0x24)
        self.assertEqual(settings.pn532_req_pin, "D12")
        self.assertEqual(settings.pn532_reset_pin, "D6")
        self.assertEqual(settings.camera, "opencv")
        self.assertEqual(settings.face_engine, "opencv")
        self.assertEqual(
            settings.detector_model,
            root / "models" / "face_detection_yunet_2023mar.onnx",
        )
        self.assertEqual(
            settings.recognizer_model,
            root / "models" / "face_recognition_sface_2021dec.onnx",
        )

    def test_pn532_i2c_settings_and_old_spi_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(
                os.environ,
                {
                    "PI_RFID_I2C_ADDRESS": "0x25",
                    "PI_RFID_REQ_PIN": "D16",
                    "PI_RFID_RESET_PIN": "D20",
                },
                clear=True,
            ):
                settings = Settings.from_env(root)
            self.assertEqual(settings.pn532_i2c_address, 0x25)
            self.assertEqual(settings.pn532_req_pin, "D16")
            self.assertEqual(settings.pn532_reset_pin, "D20")

            with patch.dict(os.environ, {"PI_RFID_CS_PIN": "D8"}, clear=True):
                with self.assertRaisesRegex(ValueError, "now uses I2C"):
                    Settings.from_env(root)

            with patch.dict(
                os.environ,
                {
                    "PI_RFID_READER": "mock",
                    "PI_RFID_CS_PIN": "D8",
                    "PI_RFID_I2C_ADDRESS": "not-an-address",
                },
                clear=True,
            ):
                mock_settings = Settings.from_env(root)
            self.assertEqual(mock_settings.rfid_reader, "mock")


if __name__ == "__main__":
    unittest.main()
