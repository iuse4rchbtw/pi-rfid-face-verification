from __future__ import annotations

import base64
import queue
import shutil
import threading
import time
import uuid
import tkinter as tk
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
        self.preview_label: ttk.Label | None = None
        self.preview_image: tk.PhotoImage | None = None
        self.last_uid: str | None = None
        self.last_uid_at = 0.0
        self.status_var = tk.StringVar(value="Ready")
        self._configure_window()
        self._build_ui()
        self._refresh()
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
        self.notebook.add(self.overview, text="Overview")
        self.notebook.add(self.people_page, text="People & cards")
        self._build_overview()
        self._build_people_page()

        footer = ttk.Frame(shell)
        footer.pack(fill="x", pady=(14, 0))
        ttk.Label(footer, textvariable=self.status_var, style="Status.TLabel").pack(side="left")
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
            columns=("time", "person", "card", "result", "detail"),
            show="headings",
            height=10,
        )
        for key, title, width in (
            ("time", "Time", 150),
            ("person", "Person", 190),
            ("card", "Card UID", 145),
            ("result", "Result", 100),
            ("detail", "Details", 280),
        ):
            self.events_tree.heading(key, text=title)
            self.events_tree.column(key, width=width, anchor="w")
        self.events_tree.grid(row=2, column=0, columnspan=3, sticky="nsew")
        self.events_tree.tag_configure("denied", foreground="#a02f2f")
        self.events_tree.tag_configure("granted", foreground="#26764a")

    def _build_people_page(self) -> None:
        self.people_page.columnconfigure(0, weight=1)
        self.people_page.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(self.people_page)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(toolbar, text="Registered people", font=("TkDefaultFont", 13, "bold")).pack(side="left")
        ttk.Button(toolbar, text="Re-enroll face", command=self._reenroll_selected).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(toolbar, text="Register person", command=self._open_enrollment).pack(side="right")
        self.people_tree = ttk.Treeview(
            self.people_page,
            columns=("name", "grade", "section", "cards"),
            show="headings",
            height=14,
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

    def _reenroll_selected(self) -> None:
        """Replace only the selected person's photo/template; their cards stay linked."""
        selected = self.people_tree.selection()
        if not selected:
            messagebox.showinfo("Select a person", "Choose a person to re-enroll first.", parent=self.root)
            return
        person_id = int(selected[0])
        person = self.database.get_person(person_id)
        if person is None:
            self._refresh()
            messagebox.showerror("Person not found", "Refresh the list and try again.", parent=self.root)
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
            elif kind == "camera_status":
                self.status_var.set(str(payload))
            elif kind == "camera_frame":
                if self.preview_label is not None and self.preview_window is not None:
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
        if self.verification_in_progress:
            self.status_var.set("A face verification is already in progress; scan ignored.")
            return
        person = self.database.find_person_by_card(uid)
        if person is None:
            # An unknown card is denied without opening the camera or doing inference.
            self.database.record_verification(uid, None, False, None, "Unregistered card")
            self.status_var.set(f"Access denied — unregistered card {uid}.")
            self._refresh()
            return
        if person.face_model_id != self.face_engine.template_id:
            detail = (
                "Stored face template was created with a different or unknown model; "
                "use Re-enroll face before scanning again."
            )
            self.database.record_verification(uid, person.id, False, None, detail)
            self.status_var.set(f"Cannot verify {person.name}: {detail}")
            self._refresh()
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
                return
            image: Any = Path(selected)
            capture_in_worker = False
        else:
            image = None
            capture_in_worker = True
            self.verification_cancel = threading.Event()
            self._open_camera_preview(person.name)
        self.status_var.set(f"Verifying {person.name}…")
        # Inference and camera capture can take seconds. Running them off the Tk thread
        # keeps the reader and window responsive while the camera is active.
        threading.Thread(
            target=self._verify_worker,
            args=(person, uid, image, capture_in_worker, self.verification_cancel),
            daemon=True,
        ).start()

    def _verify_worker(
        self,
        person: Person,
        uid: str,
        image: Any,
        capture_in_worker: bool,
        cancel_event: threading.Event | None,
    ) -> None:
        """Capture/infer off-thread, close the camera, and persist a fail-closed result.

        Actual cameras stay active only for this attempt. A timeout, model error, or
        camera shutdown error all result in a denied event rather than a success.
        """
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
                    self.events.put(("camera_frame", self._preview_png(frame)))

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
        success = bool(match and match.matched and error is None)
        detail = f"Face match score {score:.3f}" if success else (
            f"Face did not match ({score:.3f})" if score is not None and error is None else error or "No face match"
        )
        try:
            self.database.record_verification(uid, person.id, success, score, detail)
        except Exception as exc:
            self.events.put(("worker_error", f"Could not save verification result: {exc}"))
            return
        result = (person, uid, success, score, detail, error)
        self.events.put(("result", result))

    def _show_result(self, result: tuple[Any, ...]) -> None:
        self.verification_in_progress = False
        self.verification_cancel = None
        self._close_camera_preview(cancel=False)
        person, _uid, success, score, _detail, error = result
        self._refresh()
        if error:
            if error == "Camera verification was cancelled.":
                self.status_var.set(f"Verification cancelled for {person.name}.")
                return
            self.status_var.set(f"Verification failed for {person.name}: {error}")
            return
        if success:
            self.status_var.set(f"Verified — {person.name} (score {score:.3f}).")
        else:
            self.status_var.set(f"Access denied — face did not match {person.name}.")

    @staticmethod
    def _preview_png(frame: Any) -> str:
        """Downscale and encode a camera frame for a lightweight Tk image event."""
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Camera preview requires OpenCV.") from exc
        height, width = frame.shape[:2]
        scale = min(640 / width, 420 / height, 1.0)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        encoded, buffer = cv2.imencode(".png", frame)
        if not encoded:
            raise RuntimeError("Could not encode a camera preview frame.")
        return base64.b64encode(buffer).decode("ascii")

    def _open_camera_preview(self, person_name: str) -> None:
        """Display live frames while the camera worker waits for a face."""
        self._close_camera_preview(cancel=False)
        window = tk.Toplevel(self.root)
        window.title(f"Camera — verifying {person_name}")
        window.transient(self.root)
        window.resizable(False, False)
        body = ttk.Frame(window, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Live camera — {person_name}", font=("TkDefaultFont", 12, "bold")).pack(
            pady=(0, 8)
        )
        self.preview_label = ttk.Label(body, text="Starting camera…", width=64, anchor="center")
        self.preview_label.pack()
        ttk.Button(
            body,
            text="Cancel verification",
            command=lambda: self._close_camera_preview(cancel=True),
        ).pack(pady=(10, 0))
        self.preview_window = window
        window.protocol("WM_DELETE_WINDOW", lambda: self._close_camera_preview(cancel=True))

    def _close_camera_preview(self, cancel: bool) -> None:
        if cancel and self.verification_cancel is not None:
            self.verification_cancel.set()
        window = self.preview_window
        self.preview_window = None
        self.preview_label = None
        self.preview_image = None
        if window is not None and window.winfo_exists():
            window.destroy()

    def _close(self) -> None:
        self.stop_scanner.set()
        if self.verification_cancel is not None:
            self.verification_cancel.set()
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
