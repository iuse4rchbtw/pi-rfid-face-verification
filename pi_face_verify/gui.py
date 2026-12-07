from __future__ import annotations

import base64
import queue
import shutil
import threading
import time
import uuid
import tkinter as tk
from collections import deque
from datetime import date, datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from .config import Settings
from .database import Database, normalize_uid
from .faces import verify_from_camera
from .models import Camera, FaceEngine, Person, RFIDReader

FACE_WAIT_TIMEOUT_SECONDS = 10.0


class App:
    """Tk interface with one RFID reader and context-based scan routing.

    The scanner thread only reads card UIDs. It never decides access or touches
    widgets; the Tk event queue sends each UID either to the open enrollment
    dialog or to the main card-to-face verification flow.
    """

    def __init__(
        self,
        root: tk.Tk,
        settings: Settings,
        database: Database,
        reader: RFIDReader,
        camera: Camera | None,
        face_engine: FaceEngine,
    ):
        self.root = root
        self.settings = settings
        self.database = database
        self.reader = reader
        self.camera = camera
        self.face_engine = face_engine
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.stop_scanner = threading.Event()
        # A non-None callback gives the open registration window exclusive ownership
        # of every scanned UID, so a card tap cannot also start main-screen verification.
        self.scan_callback: Callable[[str], None] | None = None
        self.verification_in_progress = False
        self.verification_cancel: threading.Event | None = None
        self.preview_window: tk.Toplevel | None = None
        self.preview_label: tk.Label | None = None
        self.preview_image: tk.PhotoImage | None = None
        self.preview_identity: tk.Label | None = None
        self.preview_result: tk.Label | None = None
        self.preview_cancel_button: ttk.Button | None = None
        self.mock_kiosk_entry: tk.Entry | None = None
        self.preview_size = (0, 0)
        self.display_mode = "idle"
        self.active_surface = "admin"
        self.result_flash_after: str | None = None
        self.pending_uids: deque[str] = deque()
        self.last_uid: str | None = None
        self.last_uid_at = 0.0
        self.status_var = tk.StringVar(value="Ready")
        self.attendance_date_var = tk.StringVar(
            value=datetime.now().astimezone().date().isoformat()
        )
        self.attendance_alert_var = tk.StringVar(value="")
        self.attendance_refresh_after: str | None = None
        self._configure_window()
        self._build_ui()
        self._create_status_window()
        self.root.bind("<F12>", lambda _event: self._show_kiosk_window())
        self.root.bind("<Alt-Key-2>", lambda _event: self._focus_people_table())
        self._refresh()
        self._refresh_attendance()
        # This is the only reader thread. It stays ready while the UI is open; the Tk
        # thread decides whether each UID belongs to registration or verification.
        self.scanner_thread = threading.Thread(target=self._scanner_loop, daemon=True)
        self.scanner_thread.start()
        self.root.after(150, self._drain_events)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _configure_window(self) -> None:
        self.root.title("Pi RFID Face Verification")
        self.root.geometry("1020x720")
        self.root.minsize(820, 600)
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("TkDefaultFont", 20, "bold"))
        style.configure("Subtitle.TLabel", foreground="#536170")
        style.configure("Status.TLabel", font=("TkDefaultFont", 11, "bold"))
        style.configure(
            "AttendanceAlert.TLabel",
            foreground="#a02f2f",
            font=("TkDefaultFont", 11, "bold"),
        )
        style.configure("Treeview", rowheight=30)
        style.configure("Treeview.Heading", font=("TkDefaultFont", 10, "bold"))

    def _build_ui(self) -> None:
        shell = ttk.Frame(self.root, padding=22)
        shell.pack(fill="both", expand=True)
        header = ttk.Frame(shell)
        header.pack(fill="x", pady=(0, 16))
        ttk.Label(header, text="Access Console", style="Title.TLabel").pack(anchor="w")
        subtitle = "Local RFID enrollment and face verification"
        ttk.Label(header, text=subtitle, style="Subtitle.TLabel").pack(anchor="w", pady=(4, 0))

        mode = (
            "DEMO MODE — exact-image check only; not for access control"
            if self.face_engine.name.startswith("DEMO")
            else f"{self.face_engine.name} | RFID: {self.settings.rfid_reader} | camera: {self.settings.camera}"
        )
        ttk.Label(header, text=mode, style="Status.TLabel").pack(anchor="e", pady=(0, 4))

        self.notebook = ttk.Notebook(shell)
        self.notebook.pack(fill="both", expand=True)
        self.overview = ttk.Frame(self.notebook, padding=18)
        self.people_page = ttk.Frame(self.notebook, padding=18)
        self.attendance_page = ttk.Frame(self.notebook, padding=18)
        self.notebook.add(self.overview, text="Overview")
        self.notebook.add(self.people_page, text="People & cards")
        self.notebook.add(self.attendance_page, text="Attendance")
        self._build_overview()
        self._build_people_page()
        self._build_attendance_page()

        footer = ttk.Frame(shell)
        footer.pack(fill="x", pady=(14, 0))
        ttk.Label(
            footer,
            textvariable=self.status_var,
            style="Status.TLabel",
            wraplength=620,
            justify="left",
        ).pack(side="left", fill="x", expand=True)
        if hasattr(self.reader, "feed"):
            ttk.Label(footer, text="Demo card UID").pack(side="left", padx=(18, 6))
            self.demo_uid_var = tk.StringVar()
            demo_entry = ttk.Entry(footer, textvariable=self.demo_uid_var, width=17)
            demo_entry.pack(side="left")
            demo_entry.bind("<Return>", lambda _event: self._simulate_scan())
            ttk.Button(footer, text="Simulate scan", command=self._simulate_scan).pack(
                side="left", padx=6
            )

    def _build_overview(self) -> None:
        self.overview.columnconfigure((0, 1, 2), weight=1)
        self.overview.columnconfigure(3, weight=0)
        self.overview.rowconfigure(2, weight=1)
        self.count_vars = [tk.StringVar(value="0") for _ in range(3)]
        labels = ("People enrolled", "RFID cards", "Verification attempts")
        for column, label in enumerate(labels):
            tile = ttk.LabelFrame(self.overview, text=label, padding=(14, 10))
            tile.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 8, 0), pady=(0, 18))
            ttk.Label(tile, textvariable=self.count_vars[column], font=("TkDefaultFont", 22, "bold")).pack(anchor="w")

        ttk.Label(self.overview, text="Recent activity", font=("TkDefaultFont", 13, "bold")).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )
        self.events_tree = ttk.Treeview(
            self.overview,
            columns=("time", "person", "card", "result", "latency", "detail"),
            show="headings",
            height=10,
        )
        for key, title, width in (
            ("time", "Time", 150),
            ("person", "Person", 190),
            ("card", "Card UID", 145),
            ("result", "Result", 100),
            ("latency", "Latency", 90),
            ("detail", "Details", 230),
        ):
            self.events_tree.heading(key, text=title)
            self.events_tree.column(key, width=width, anchor="w")
        self.events_tree.grid(row=2, column=0, columnspan=3, sticky="nsew")
        events_scrollbar = ttk.Scrollbar(
            self.overview,
            orient="vertical",
            command=self.events_tree.yview,
        )
        events_scrollbar.grid(row=2, column=3, sticky="ns")
        self.events_tree.configure(yscrollcommand=events_scrollbar.set)
        self.events_tree.tag_configure("denied", foreground="#a02f2f")
        self.events_tree.tag_configure("granted", foreground="#26764a")

    def _build_people_page(self) -> None:
        self.people_page.columnconfigure(0, weight=1)
        self.people_page.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(self.people_page)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(toolbar, text="Registered people", font=("TkDefaultFont", 13, "bold")).pack(side="left")
        ttk.Button(toolbar, text="Delete person", command=self._delete_selected).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Edit details", command=self._edit_selected).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Re-enroll face", command=self._reenroll_selected).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Register person", command=self._open_enrollment).pack(side="right")
        self.people_tree = ttk.Treeview(
            self.people_page,
            columns=("name", "grade", "section", "cards"),
            show="headings",
            height=14,
            takefocus=True,
        )
        for key, title, width in (
            ("name", "Name", 260),
            ("grade", "Grade", 120),
            ("section", "Section", 150),
            ("cards", "RFID cards", 280),
        ):
            self.people_tree.heading(key, text=title)
            self.people_tree.column(key, width=width, anchor="w")
        self.people_tree.grid(row=1, column=0, sticky="nsew")
        self.people_tree.bind("<Up>", lambda _event: self._move_person_selection(-1))
        self.people_tree.bind("<Down>", lambda _event: self._move_person_selection(1))
        self.people_tree.bind("<Return>", lambda _event: self._edit_selected())
        self.people_tree.bind("<F2>", lambda _event: self._edit_selected())
        self.people_tree.bind("<Delete>", lambda _event: self._delete_selected())
        ttk.Label(
            self.people_page,
            text="Keyboard: Alt+2 focuses this list; Up/Down select, Enter/F2 edit, Delete removes.",
            style="Subtitle.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))

    def _build_attendance_page(self) -> None:
        self.attendance_page.columnconfigure(0, weight=1)
        self.attendance_page.rowconfigure(2, weight=1)
        controls = ttk.Frame(self.attendance_page)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(controls, text="Attendance date (YYYY-MM-DD)").pack(side="left")
        date_entry = ttk.Entry(controls, textvariable=self.attendance_date_var, width=14)
        date_entry.pack(side="left", padx=(8, 10))
        date_entry.bind("<Return>", lambda _event: self._refresh_attendance())
        ttk.Button(controls, text="Refresh", command=self._refresh_attendance).pack(side="left")

        ttk.Label(
            self.attendance_page,
            textvariable=self.attendance_alert_var,
            style="AttendanceAlert.TLabel",
            wraplength=900,
            justify="left",
        ).grid(row=1, column=0, sticky="ew", pady=(0, 10))

        self.attendance_tree = ttk.Treeview(
            self.attendance_page,
            columns=("name", "grade", "section", "first_in", "final_out", "late", "status"),
            show="headings",
            height=14,
        )
        for key, title, width in (
            ("name", "Name", 220),
            ("grade", "Grade", 90),
            ("section", "Section", 120),
            ("first_in", "First IN", 110),
            ("final_out", "Final OUT", 110),
            ("late", "Late", 85),
            ("status", "Attendance status", 220),
        ):
            self.attendance_tree.heading(key, text=title)
            self.attendance_tree.column(key, width=width, anchor="w")
        self.attendance_tree.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            self.attendance_page,
            orient="vertical",
            command=self.attendance_tree.yview,
        )
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.attendance_tree.configure(yscrollcommand=scrollbar.set)

    def _refresh_attendance(self) -> None:
        if self.attendance_refresh_after is not None:
            self.root.after_cancel(self.attendance_refresh_after)
            self.attendance_refresh_after = None
        try:
            attendance_date = date.fromisoformat(self.attendance_date_var.get().strip())
        except ValueError:
            self.attendance_alert_var.set("Enter a valid date in YYYY-MM-DD format.")
            self.status_var.set("Attendance date must use YYYY-MM-DD.")
            self._schedule_attendance_refresh()
            return

        now = datetime.now().astimezone()
        rows = self.database.daily_attendance(attendance_date, now=now)
        for item in self.attendance_tree.get_children():
            self.attendance_tree.delete(item)

        overdue_names: list[str] = []
        pending_names: list[str] = []
        for row in rows:
            if row.overdue:
                status = "OVERDUE — MISSING OUT"
                overdue_names.append(row.person.name)
            elif row.unmatched_in:
                status = "IN — OUT PENDING"
                pending_names.append(row.person.name)
            elif row.first_in is None:
                status = "No attendance"
            else:
                status = "Complete"
            late = "LATE" if row.late else ("On time" if row.first_in else "—")
            self.attendance_tree.insert(
                "",
                "end",
                iid=str(row.person.id),
                values=(
                    row.person.name,
                    row.person.grade,
                    row.person.section,
                    row.first_in.strftime("%H:%M:%S") if row.first_in else "—",
                    row.final_out.strftime("%H:%M:%S") if row.final_out else "—",
                    late,
                    status,
                ),
                tags=("overdue",) if row.overdue else (),
            )
        self.attendance_tree.tag_configure("overdue", foreground="#a02f2f")
        if overdue_names:
            self.attendance_alert_var.set(
                f"OVERDUE — missing OUT after 18:00: {', '.join(overdue_names)}"
            )
        elif pending_names:
            self.attendance_alert_var.set(
                f"OUT pending before 18:00: {', '.join(pending_names)}"
            )
        else:
            self.attendance_alert_var.set("No missing OUTs for this date.")
        self._schedule_attendance_refresh()

    def _schedule_attendance_refresh(self) -> None:
        self.attendance_refresh_after = self.root.after(
            60_000,
            self._on_attendance_refresh_timer,
        )

    def _on_attendance_refresh_timer(self) -> None:
        self.attendance_refresh_after = None
        self._refresh_attendance()

    def _focus_people_table(self) -> str:
        self.notebook.select(self.people_page)
        people = self.people_tree.get_children()
        if people:
            selected = self.people_tree.selection()
            current = selected[0] if selected else people[0]
            self.people_tree.focus(current)
            self.people_tree.selection_set(current)
            self.people_tree.see(current)
        self.people_tree.focus_set()
        self.status_var.set("People list focused. Use Up/Down to select a person.")
        return "break"

    def _move_person_selection(self, direction: int) -> str:
        people = self.people_tree.get_children()
        if not people:
            return "break"
        focused = self.people_tree.focus()
        selected = self.people_tree.selection()
        current = focused if focused in people else selected[0] if selected else None
        if current not in people:
            index = 0 if direction > 0 else len(people) - 1
        else:
            index = max(0, min(len(people) - 1, people.index(current) + direction))
        target = people[index]
        self.people_tree.focus(target)
        self.people_tree.selection_set(target)
        self.people_tree.see(target)
        return "break"

    def _refresh(self) -> None:
        people, cards, attempts = self.database.counts()
        for variable, value in zip(self.count_vars, (people, cards, attempts)):
            variable.set(str(value))
        for item in self.people_tree.get_children():
            self.people_tree.delete(item)
        for person in self.database.list_people():
            self.people_tree.insert(
                "",
                "end",
                iid=str(person.id),
                values=(person.name, person.grade, person.section, ", ".join(person.cards)),
            )
        for item in self.events_tree.get_children():
            self.events_tree.delete(item)
        for event in self.database.recent_events():
            success = bool(event["success"])
            self.events_tree.insert(
                "",
                "end",
                values=(
                    event["created_at"],
                    event["name"] or "Unknown card",
                    event["uid"],
                    "Verified" if success else "Denied",
                    f"{event['latency_ms']:.0f} ms" if event["latency_ms"] is not None else "—",
                    event["detail"],
                ),
                tags=("granted" if success else "denied",),
            )

    def _open_enrollment(self) -> None:
        """Open an exclusive registration context that collects card taps."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Register a person")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=20)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        fields: dict[str, tk.StringVar] = {}
        for row, key, label in (
            (0, "name", "Full name"),
            (1, "grade", "Grade"),
            (2, "section", "Section"),
        ):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
            fields[key] = tk.StringVar()
            ttk.Entry(body, textvariable=fields[key], width=34).grid(
                row=row, column=1, columnspan=2, sticky="ew", pady=6
            )

        photo_path: list[Path | None] = [None]
        photo_label = tk.StringVar(value="No photo selected")
        ttk.Label(body, text="Face photo").grid(row=3, column=0, sticky="w", padx=(0, 12), pady=6)
        ttk.Button(
            body,
            text="Choose photo",
            command=lambda: self._choose_photo(dialog, photo_path, photo_label),
        ).grid(row=3, column=1, sticky="w", pady=6)
        ttk.Label(body, textvariable=photo_label, width=34).grid(row=3, column=2, sticky="w", padx=8)

        ttk.Label(body, text="RFID cards").grid(row=4, column=0, sticky="nw", padx=(0, 12), pady=6)
        card_list = tk.Listbox(body, height=4, width=40, exportselection=False)
        card_list.grid(row=4, column=1, columnspan=2, sticky="ew", pady=6)
        card_uids: list[str] = []

        card_entry = ttk.Entry(body, width=24)
        card_entry.grid(row=5, column=1, sticky="w", pady=(2, 6))

        def add_card(raw_uid: str) -> None:
            try:
                uid = normalize_uid(raw_uid)
            except ValueError as exc:
                messagebox.showerror("Invalid card", str(exc), parent=dialog)
                return
            if uid in card_uids:
                self.status_var.set(f"Card {uid} is already in this form.")
                return
            card_uids.append(uid)
            card_list.insert("end", uid)
            card_entry.delete(0, "end")
            self.status_var.set(f"Added card {uid}.")

        ttk.Button(body, text="Add UID", command=lambda: add_card(card_entry.get())).grid(
            row=5, column=2, sticky="w", padx=8, pady=(2, 6)
        )

        ttk.Label(
            body,
            text="Tap one or more cards while this window is open; scans are added here.",
            wraplength=390,
            style="Subtitle.TLabel",
        ).grid(row=6, column=1, columnspan=2, sticky="w", pady=(4, 8))

        actions = ttk.Frame(body)
        actions.grid(row=7, column=0, columnspan=3, sticky="e", pady=(16, 0))

        def close_dialog() -> None:
            self.scan_callback = None
            dialog.destroy()

        def save_person() -> None:
            source = photo_path[0]
            if source is None:
                messagebox.showerror("Photo required", "Choose a face photo first.", parent=dialog)
                return
            if not card_uids:
                messagebox.showerror("Card required", "Add at least one RFID card.", parent=dialog)
                return
            destination_dir = self.settings.data_dir / "photos"
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / f"{uuid.uuid4().hex}{source.suffix.lower()}"
            try:
                shutil.copy2(source, destination)
                template = self.face_engine.enroll(destination)
                self.database.create_person(
                    fields["name"].get(),
                    fields["grade"].get(),
                    fields["section"].get(),
                    destination,
                    template,
                    card_uids,
                    face_model_id=self.face_engine.template_id,
                )
            except Exception as exc:
                destination.unlink(missing_ok=True)
                messagebox.showerror("Could not register person", str(exc), parent=dialog)
                return
            self.scan_callback = None
            dialog.destroy()
            self.status_var.set(f"Registered {fields['name'].get().strip()}.")
            self._refresh()

        # Keep listening until the dialog closes so multiple cards can be tapped and
        # attached to this person without restarting or competing with another reader.
        self.scan_callback = add_card
        self.status_var.set("Registration is active — tap a card to add it.")
        ttk.Button(actions, text="Cancel", command=close_dialog).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Save person", command=save_person).pack(side="right")
        dialog.protocol("WM_DELETE_WINDOW", close_dialog)
        dialog.bind("<Escape>", lambda _event: close_dialog())

    def _selected_person(self) -> Person | None:
        selected = self.people_tree.selection()
        if not selected:
            messagebox.showinfo("Select a person", "Choose a person first.", parent=self.root)
            return None
        person_id = int(selected[0])
        person = self.database.get_person(person_id)
        if person is None:
            self._refresh()
            messagebox.showerror("Person not found", "Refresh the list and try again.", parent=self.root)
        return person

    def _edit_selected(self) -> None:
        person = self._selected_person()
        if person is None:
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(f"Edit {person.name}")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=20)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        fields: dict[str, tk.StringVar] = {}
        for row, key, label, value in (
            (0, "name", "Full name", person.name),
            (1, "grade", "Grade", person.grade),
            (2, "section", "Section", person.section),
        ):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
            fields[key] = tk.StringVar(value=value)
            ttk.Entry(body, textvariable=fields[key], width=34).grid(
                row=row, column=1, sticky="ew", pady=6
            )

        ttk.Label(
            body,
            text="To change this person's face photo, use Re-enroll face. Their RFID cards will stay linked.",
            wraplength=390,
            style="Subtitle.TLabel",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 4))

        actions = ttk.Frame(body)
        actions.grid(row=4, column=0, columnspan=2, sticky="e", pady=(16, 0))

        def close_dialog() -> None:
            self.scan_callback = None
            dialog.destroy()

        def save_details() -> None:
            try:
                self.database.update_person_details(
                    person.id,
                    fields["name"].get(),
                    fields["grade"].get(),
                    fields["section"].get(),
                )
            except Exception as exc:
                messagebox.showerror("Could not update person", str(exc), parent=dialog)
                return
            new_name = fields["name"].get().strip()
            close_dialog()
            self.status_var.set(f"Updated details for {new_name}.")
            self._refresh()

        # Keep scans from triggering verification while a modal edit is open.
        self.scan_callback = lambda uid: self.status_var.set(
            f"Ignored card scan {uid} while editing person details."
        )
        ttk.Button(actions, text="Cancel", command=close_dialog).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Save changes", command=save_details).pack(side="right")
        dialog.protocol("WM_DELETE_WINDOW", close_dialog)
        dialog.bind("<Escape>", lambda _event: close_dialog())

    def _delete_selected(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        confirmed = messagebox.askyesno(
            "Delete person",
            f"Delete {person.name} from the registry? Their RFID cards will be unassigned. "
            "Verification history will be retained without the person link.",
            parent=self.root,
        )
        if not confirmed:
            return
        try:
            deleted = self.database.delete_person(person.id)
        except Exception as exc:
            messagebox.showerror("Could not delete person", str(exc), parent=self.root)
            return
        try:
            self._remove_managed_photo(deleted.photo_path)
        except Exception as exc:
            messagebox.showwarning(
                "Person deleted",
                f"The person was deleted, but their local photo could not be removed: {exc}",
                parent=self.root,
            )
        self.status_var.set(f"Deleted {person.name} and unassigned their cards.")
        self._refresh()

    def _remove_managed_photo(self, photo_path: Path) -> None:
        """Remove an app-managed photo only when no remaining person references it."""
        photos_dir = (self.settings.data_dir / "photos").resolve()
        resolved_photo = photo_path.resolve()
        try:
            resolved_photo.relative_to(photos_dir)
        except ValueError:
            return
        if any(
            person.photo_path.resolve() == resolved_photo
            for person in self.database.list_people()
        ):
            return
        resolved_photo.unlink(missing_ok=True)

    def _reenroll_selected(self) -> None:
        """Replace only the selected person's photo/template; their cards stay linked."""
        person = self._selected_person()
        if person is None:
            return
        source = filedialog.askopenfilename(
            parent=self.root,
            title=f"Choose a new face photo for {person.name}",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if not source:
            return
        destination_dir = self.settings.data_dir / "photos"
        destination_dir.mkdir(parents=True, exist_ok=True)
        source_path = Path(source)
        destination = destination_dir / f"{uuid.uuid4().hex}{source_path.suffix.lower()}"
        try:
            shutil.copy2(source_path, destination)
            template = self.face_engine.enroll(destination)
            self.database.update_face_template(
                person.id,
                destination,
                template,
                self.face_engine.template_id,
            )
        except Exception as exc:
            destination.unlink(missing_ok=True)
            messagebox.showerror("Could not re-enroll face", str(exc), parent=self.root)
            return
        self.status_var.set(f"Updated face photo and template for {person.name}; RFID cards unchanged.")
        self._refresh()

    @staticmethod
    def _choose_photo(
        parent: tk.Toplevel,
        selected: list[Path | None],
        label: tk.StringVar,
    ) -> None:
        path = filedialog.askopenfilename(
            parent=parent,
            title="Choose one clear face photo",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            selected[0] = Path(path)
            label.set(selected[0].name)

    def _scanner_loop(self) -> None:
        # Keep hardware polling off Tk's UI thread. The UI thread receives one event
        # per UID and routes it to the active registration dialog or main workflow.
        while not self.stop_scanner.is_set():
            try:
                uid = self.reader.read_uid(0.5)
            except Exception as exc:
                self.events.put(("scanner_error", str(exc)))
                self.stop_scanner.wait(1)
                continue
            if not uid:
                continue
            now = time.monotonic()
            if uid == self.last_uid and now - self.last_uid_at < 2.0:
                continue
            self.last_uid, self.last_uid_at = uid, now
            self.events.put(("uid", uid))

    def _drain_events(self) -> None:
        # Tk widgets must only be touched on this thread. Hardware and model workers
        # post results here instead of changing labels or tables directly.
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "uid":
                self._handle_uid(str(payload))
            elif kind == "scanner_error":
                self.status_var.set(f"RFID reader error: {payload}")
            elif kind == "worker_error":
                self.verification_in_progress = False
                self.verification_cancel = None
                self._close_camera_preview(cancel=False)
                self.status_var.set(str(payload))
                self._start_next_pending()
            elif kind == "camera_status":
                self.status_var.set(str(payload))
            elif kind == "camera_frame":
                if self.display_mode == "verifying" and self.preview_label is not None:
                    self.preview_image = tk.PhotoImage(data=payload, format="png")
                    self.preview_label.configure(image=self.preview_image, text="")
            elif kind == "result":
                self._show_result(payload)
        self.root.after(150, self._drain_events)

    def _simulate_scan(self) -> None:
        uid = self.demo_uid_var.get().strip()
        if not uid:
            return
        if hasattr(self.reader, "feed"):
            self.reader.feed(uid)
            self.demo_uid_var.set("")
        else:
            self.status_var.set("Manual scans are available only with the mock RFID reader.")

    def _handle_uid(self, raw_uid: str) -> None:
        """Handle one UID according to the active UI context.

        A saved UID starts verification; an unknown UID is logged and denied. While
        registration is open, the dialog's callback takes precedence over both.
        """
        try:
            uid = normalize_uid(raw_uid)
        except ValueError as exc:
            self.status_var.set(f"Invalid RFID scan: {exc}")
            return
        if self.scan_callback is not None:
            # Registration owns the scan while its modal dialog is open. Do not let
            # its card taps fall through to the normal access-verification flow.
            self.scan_callback(uid)
            return
        if self.verification_in_progress or self.result_flash_after is not None:
            # The PN532 reader continues polling during camera inference and result
            # feedback. Queue taps in order instead of silently dropping them.
            self.pending_uids.append(uid)
            self.status_var.set(f"Card {uid} accepted; queued for verification.")
            return
        person = self.database.find_person_by_card(uid)
        if person is None:
            # An unknown card is denied without opening the camera or doing inference.
            self.database.record_verification(uid, None, False, None, "Unregistered card")
            self.status_var.set(f"Access denied — unregistered card {uid}.")
            self._refresh()
            self._show_access_result("ACCESS DENIED", "Unregistered card", "#b42318")
            return
        if person.face_model_id != self.face_engine.template_id:
            detail = (
                "Stored face template was created with a different or unknown model; "
                "use Re-enroll face before scanning again."
            )
            self.database.record_verification(uid, person.id, False, None, detail)
            self.status_var.set(f"Cannot verify {person.name}: {detail}")
            self._refresh()
            self._show_access_result(
                "ACCESS DENIED",
                f"{person.name} — face template needs re-enrollment",
                "#b42318",
            )
            return

        self.verification_in_progress = True
        if self.settings.camera == "file":
            selected = filedialog.askopenfilename(
                parent=self.root,
                title=f"Choose a verification image for {person.name}",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
            )
            if not selected:
                self.database.record_verification(uid, person.id, False, None, "Verification cancelled")
                self.verification_in_progress = False
                self.status_var.set(f"Verification cancelled for {person.name}.")
                self._refresh()
                self._reset_display_to_idle()
                self._start_next_pending()
                return
            image: Any = Path(selected)
            capture_in_worker = False
            preview_size = None
            self._show_verification_status(person)
        else:
            image = None
            capture_in_worker = True
            self.verification_cancel = threading.Event()
            # Collect monitor geometry on the Tk thread and pass plain integers to
            # the worker; Tk widget APIs are never called from a background thread.
            preview_size = self._open_camera_preview(person)
        self.status_var.set(f"Verifying {person.name}…")
        # Inference and camera capture can take seconds. Running them off the Tk thread
        # keeps the reader and window responsive while the camera is active.
        threading.Thread(
            target=self._verify_worker,
            args=(person, uid, image, capture_in_worker, self.verification_cancel, preview_size),
            daemon=True,
        ).start()

    def _verify_worker(
        self,
        person: Person,
        uid: str,
        image: Any,
        capture_in_worker: bool,
        cancel_event: threading.Event | None,
        preview_size: tuple[int, int] | None,
    ) -> None:
        """Capture/infer off-thread, close the camera, and persist a fail-closed result.

        Actual cameras stay active only for this attempt. A timeout, model error, or
        camera shutdown error all result in a denied event rather than a success.
        """
        # Measure the whole attempt, not just model inference: camera startup and
        # shutdown are part of the wait a person experiences after tapping a card.
        started_at = time.monotonic()
        match = None
        error = None
        try:
            if capture_in_worker:
                if self.camera is None:
                    raise RuntimeError("No camera is configured.")
                last_preview_at = 0.0

                def publish_frame(frame: Any) -> None:
                    nonlocal last_preview_at
                    now = time.monotonic()
                    # Encoding every camera frame would waste CPU on a Pi; a few
                    # preview updates per second are enough to show live movement.
                    if now - last_preview_at < 0.25:
                        return
                    last_preview_at = now
                    self.events.put(("camera_frame", self._preview_png(frame, preview_size)))

                match = verify_from_camera(
                    self.camera,
                    self.face_engine,
                    person.face_template,
                    FACE_WAIT_TIMEOUT_SECONDS,
                    on_wait=lambda remaining, _count: self.events.put(
                        (
                            "camera_status",
                            f"Camera active — waiting for one face ({remaining:.1f}s remaining).",
                        )
                    ),
                    on_frame=publish_frame,
                    cancel_event=cancel_event,
                )
            else:
                match = self.face_engine.verify(person.face_template, image)
        except Exception as exc:
            error = str(exc)
        finally:
            if capture_in_worker and self.camera is not None:
                try:
                    self.camera.close()
                except Exception as exc:
                    error = f"Could not deactivate camera: {exc}"

        score = match.score if match is not None else None
        latency_ms = (time.monotonic() - started_at) * 1000
        success = bool(match and match.matched and error is None)
        detail = f"Face match score {score:.3f}" if success else (
            f"Face did not match ({score:.3f})" if score is not None and error is None else error or "No face match"
        )
        try:
            self.database.record_verification(
                uid, person.id, success, score, detail, latency_ms=latency_ms
            )
        except Exception as exc:
            self.events.put(("worker_error", f"Could not save verification result: {exc}"))
            return
        attendance_event = None
        attendance_error = None
        if success:
            try:
                attendance_event = self.database.record_attendance_scan(person.id)
            except Exception as exc:
                attendance_error = str(exc)
        result = (
            person,
            uid,
            success,
            score,
            detail,
            error,
            latency_ms,
            attendance_event,
            attendance_error,
        )
        self.events.put(("result", result))

    def _show_result(self, result: tuple[Any, ...]) -> None:
        self.verification_in_progress = False
        self.verification_cancel = None
        (
            person,
            _uid,
            success,
            score,
            _detail,
            error,
            latency_ms,
            attendance_event,
            attendance_error,
        ) = result
        self._refresh()
        self._refresh_attendance()
        if error:
            if error == "Camera verification was cancelled.":
                self.status_var.set(f"Verification cancelled for {person.name}.")
            else:
                self.status_var.set(f"Verification failed for {person.name}: {error}")
        elif success:
            status = f"Access granted — {person.name} (score {score:.3f}, {latency_ms:.0f} ms)."
            if attendance_event is not None:
                attendance_direction, attendance_time = attendance_event
                status += (
                    f" Attendance {attendance_direction} recorded at "
                    f"{attendance_time.strftime('%H:%M:%S')}."
                )
            elif attendance_error:
                status += f" Attendance could not be recorded: {attendance_error}"
            self.status_var.set(status)
        else:
            self.status_var.set(
                f"Access denied — face did not match {person.name} ({latency_ms:.0f} ms)."
            )
        cancelled = error == "Camera verification was cancelled."
        if not cancelled:
            # Keep the full-screen result visible briefly without sleeping or
            # entering a nested modal loop, so RFID events continue to be drained.
            result_text = "ACCESS GRANTED" if success and not error else "ACCESS DENIED"
            result_color = "#167d3e" if success and not error else "#b42318"
            info = f"{person.name}  |  Grade {person.grade}  |  Section {person.section}"
            if error:
                info = f"{info}\n{error}"
            if attendance_event is not None:
                attendance_direction, _attendance_time = attendance_event
                info = f"{info}\nAttendance: {attendance_direction}"
            if attendance_error:
                info = f"{info}\nAttendance could not be recorded: {attendance_error}"
            self._show_access_result(result_text, info, result_color)
        else:
            self._reset_display_to_idle()
            self._start_next_pending()

    @staticmethod
    def _preview_png(frame: Any, target_size: tuple[int, int] | None) -> str:
        """Fit and encode a camera frame for a full-screen Tk image event."""
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Camera preview requires OpenCV.") from exc
        height, width = frame.shape[:2]
        target_width, target_height = target_size or (width, height)
        scale = min(target_width / width, target_height / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        # Letterbox rather than stretch, preserving a natural-looking face preview.
        canvas = cv2.copyMakeBorder(
            resized,
            (target_height - resized_height) // 2,
            (target_height - resized_height + 1) // 2,
            (target_width - resized_width) // 2,
            (target_width - resized_width + 1) // 2,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        encoded, buffer = cv2.imencode(".png", canvas)
        if not encoded:
            raise RuntimeError("Could not encode a camera preview frame.")
        return base64.b64encode(buffer).decode("ascii")

    def _create_status_window(self) -> None:
        """Create the kiosk display once; later states update these same widgets."""
        window = tk.Toplevel(self.root)
        window.title("RFID access status")
        window.configure(bg="black")
        window.attributes("-fullscreen", True)
        self.preview_size = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        # A separate fullscreen window keeps kiosk feedback visible without
        # replacing or blocking the administrative application window.
        self.preview_label = tk.Label(
            window,
            text="Waiting for card scan...",
            font=("TkDefaultFont", 36, "bold"),
            bg="black",
            fg="white",
            anchor="center",
        )
        self.preview_label.pack(fill="both", expand=True)
        self.preview_identity = tk.Label(
            window,
            text="",
            font=("TkDefaultFont", 24, "bold"),
            bg="#111111",
            fg="white",
            padx=24,
            pady=16,
        )
        self.preview_result = tk.Label(
            window,
            font=("TkDefaultFont", 34, "bold"),
            padx=30,
            pady=18,
        )
        self.preview_cancel_button = ttk.Button(
            window, text="Cancel verification", command=lambda: self._cancel_camera_preview()
        )
        if hasattr(self.reader, "feed"):
            mock_controls = tk.Frame(window, bg="#111111", padx=12, pady=8)
            mock_controls.place(relx=0.5, rely=0.98, anchor="s")
            tk.Label(
                mock_controls,
                text="Mock RFID — enter card UID",
                bg="#111111",
                fg="white",
            ).pack(side="left", padx=(0, 8))
            self.mock_kiosk_entry = tk.Entry(
                mock_controls,
                textvariable=self.demo_uid_var,
                width=20,
            )
            self.mock_kiosk_entry.pack(side="left")
            self.mock_kiosk_entry.bind("<Return>", lambda _event: self._simulate_scan())
            ttk.Button(
                mock_controls,
                text="Scan",
                command=self._simulate_scan,
            ).pack(side="left", padx=(8, 0))
        self.preview_window = window
        window.protocol("WM_DELETE_WINDOW", self._show_admin_window)
        window.bind("<F12>", lambda _event: self._show_admin_window())
        window.bind("<Escape>", lambda _event: self._handle_display_escape())
        self._reset_display_to_idle()
        self._show_kiosk_window()

    def _show_admin_window(self) -> None:
        """Switch to admin controls while keeping the kiosk window withdrawn."""
        if self.preview_window is not None:
            self.preview_window.withdraw()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.active_surface = "admin"

    def _show_kiosk_window(self) -> None:
        """Switch to the user-facing screen without leaving admin visible behind it."""
        # Withdraw the current surface before showing the other so only one app
        # window is visible at a time, including on window managers without stacking.
        self.root.withdraw()
        if self.preview_window is not None:
            self.preview_window.deiconify()
            self.preview_window.attributes("-fullscreen", True)
            self.preview_window.lift()
            self.preview_window.focus_force()
        if self.mock_kiosk_entry is not None:
            self.mock_kiosk_entry.focus_set()
        self.active_surface = "kiosk"

    def _open_camera_preview(self, person: Person) -> tuple[int, int]:
        """Update the kiosk camera view without changing which app window is visible."""
        self.display_mode = "verifying"
        self.preview_size = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.preview_image = None
        if self.preview_label is not None:
            self.preview_label.configure(image="", text="Starting camera…", font=("TkDefaultFont", 24))
        self._set_kiosk_identity(
            f"{person.name}  |  Grade {person.grade}  |  Section {person.section}"
        )
        if self.preview_identity is not None:
            self.preview_identity.place(relx=0.5, rely=0.04, anchor="n")
        if self.preview_result is not None:
            self.preview_result.place_forget()
        if self.preview_cancel_button is not None:
            self.preview_cancel_button.place(relx=0.99, rely=0.02, anchor="ne")
        return self.preview_size

    def _show_verification_status(self, person: Person) -> None:
        """Update kiosk verification text without changing the visible app window."""
        self.display_mode = "verifying"
        if self.preview_label is not None:
            self.preview_label.configure(
                image="",
                text="Verifying face...",
                font=("TkDefaultFont", 36, "bold"),
            )
        self._set_kiosk_identity(
            f"{person.name}  |  Grade {person.grade}  |  Section {person.section}"
        )
        if self.preview_identity is not None:
            self.preview_identity.place(relx=0.5, rely=0.04, anchor="n")
        if self.preview_result is not None:
            self.preview_result.place_forget()
        if self.preview_cancel_button is not None:
            self.preview_cancel_button.place_forget()

    def _show_access_result(self, title: str, details: str, color: str) -> None:
        """Update kiosk result content without changing the visible app window."""
        self.display_mode = "result"
        if self.preview_label is not None:
            # Keep the most recent camera frame underneath the access banner.
            self.preview_label.configure(text="")
        self._set_kiosk_identity(details)
        if self.preview_identity is not None:
            self.preview_identity.place(relx=0.5, rely=0.04, anchor="n")
        if self.preview_result is not None:
            self.preview_result.configure(text=title, bg=color, fg="white")
            self.preview_result.place(relx=0.5, rely=0.5, anchor="center")
        if self.preview_cancel_button is not None:
            self.preview_cancel_button.place_forget()
        # Replace an earlier result timer if another immediately-detectable scan
        # arrives; every state uses this one existing window.
        if self.result_flash_after is not None:
            self.root.after_cancel(self.result_flash_after)
        self.result_flash_after = self.root.after(1400, self._finish_result_flash)

    def _set_kiosk_identity(self, text: str) -> None:
        if self.preview_identity is not None:
            self.preview_identity.configure(
                text=text,
                wraplength=max(320, round(self.preview_size[0] * 0.82)),
                justify="center",
            )

    def _cancel_camera_preview(self) -> None:
        # Closing the visual window signals the worker to stop at its next safe
        # cancellation check; the worker still records the denied attempt.
        self._close_camera_preview(cancel=True)

    def _handle_display_escape(self) -> None:
        if self.display_mode == "verifying":
            self._cancel_camera_preview()
        elif self.display_mode == "result":
            self._finish_result_flash()

    def _finish_result_flash(self) -> None:
        self.result_flash_after = None
        self._reset_display_to_idle()
        self._start_next_pending()

    def _start_next_pending(self) -> None:
        if self.verification_in_progress or self.result_flash_after is not None:
            return
        # Skip queued scans that can be resolved immediately (unknown cards or
        # stale templates) so they cannot strand later valid scans in the queue.
        # A recognized person starts one camera worker, after which the loop pauses
        # until that attempt and its short result flash finish.
        while self.pending_uids and not self.verification_in_progress:
            self._handle_uid(self.pending_uids.popleft())
            if self.result_flash_after is not None:
                return

    def _reset_display_to_idle(self) -> None:
        """Reset kiosk content without switching away from the currently visible window."""
        self.display_mode = "idle"
        self.preview_image = None
        if self.preview_label is not None:
            self.preview_label.configure(
                image="",
                text="Waiting for card scan...",
                font=("TkDefaultFont", 36, "bold"),
                bg="black",
                fg="white",
            )
        if self.preview_identity is not None:
            self.preview_identity.place_forget()
        if self.preview_result is not None:
            self.preview_result.place_forget()
        if self.preview_cancel_button is not None:
            self.preview_cancel_button.place_forget()
        self.preview_size = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())

    def _close_camera_preview(self, cancel: bool) -> None:
        if cancel and self.verification_cancel is not None:
            self.verification_cancel.set()
        self._reset_display_to_idle()

    def _close(self) -> None:
        self.stop_scanner.set()
        if self.attendance_refresh_after is not None:
            self.root.after_cancel(self.attendance_refresh_after)
            self.attendance_refresh_after = None
        if self.verification_cancel is not None:
            self.verification_cancel.set()
        if self.result_flash_after is not None:
            self.root.after_cancel(self.result_flash_after)
            self.result_flash_after = None
        self._close_camera_preview(cancel=False)
        self.scanner_thread.join(timeout=1)
        try:
            self.reader.close()
        finally:
            try:
                if self.camera is not None:
                    self.camera.close()
            finally:
                self.root.destroy()
