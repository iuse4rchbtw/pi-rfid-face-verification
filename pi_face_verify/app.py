from __future__ import annotations

import os
import tkinter as tk

from .config import Settings
from .database import Database
from .faces import DemoFaceEngine, OpenCVSFaceEngine
from .gui import App
from .hardware import MockRFIDReader, OpenCVCamera, PN532Reader, PiCamera2


def main() -> None:
    settings = Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    database = Database(settings.data_dir / "verification.sqlite3")

    # Hardware dependencies are imported only for the selected mode. This lets the
    # same UI run on a laptop with mock RFID and without a camera or Pi packages.
    if settings.rfid_reader == "mock":
        reader = MockRFIDReader()
    else:
        reader = PN532Reader(
            settings.pn532_i2c_address,
            settings.pn532_req_pin,
            settings.pn532_reset_pin,
        )

    if settings.camera == "file":
        camera = None
    elif settings.camera == "opencv":
        camera = OpenCVCamera(int(os.environ.get("PI_CAMERA_DEVICE", "0")))
    else:
        camera = PiCamera2()

    if settings.face_engine == "demo":
        face_engine = DemoFaceEngine()
    else:
        face_engine = OpenCVSFaceEngine(
            settings.detector_model,
            settings.recognizer_model,
            settings.face_threshold,
        )

    root = tk.Tk()
    App(root, settings, database, reader, camera, face_engine)
    root.mainloop()


if __name__ == "__main__":
    main()
