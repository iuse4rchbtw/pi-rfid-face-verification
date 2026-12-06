from __future__ import annotations

import os
import queue
import time
from typing import Any


class MockRFIDReader:
    def __init__(self) -> None:
        self._uids: queue.Queue[str] = queue.Queue()

    def feed(self, uid: str) -> None:
        self._uids.put(uid)

    def read_uid(self, timeout_seconds: float) -> str | None:
        try:
            return self._uids.get(timeout=max(timeout_seconds, 0.01))
        except queue.Empty:
            return None

    def close(self) -> None:
        return


class PN532Reader:
    """PN532 passive-target reader over SPI using Adafruit CircuitPython.

    The library handles PN532 SPI framing and polling. This adapter exposes only
    normalized card UIDs; it never reads or writes card memory.
    """

    def __init__(self, chip_select_pin: str = "D8"):
        try:
            import board
            import busio
            import digitalio
            from adafruit_pn532.spi import PN532_SPI
        except ImportError as exc:
            raise RuntimeError(
                "PN532 mode requires Adafruit Blinka and adafruit-circuitpython-pn532."
            ) from exc
        if not hasattr(board, chip_select_pin):
            raise ValueError(f"Unknown Blinka chip-select pin {chip_select_pin!r}.")

        self._spi = busio.SPI(board.SCK, MOSI=board.MOSI, MISO=board.MISO)
        self._chip_select = digitalio.DigitalInOut(getattr(board, chip_select_pin))
        try:
            self._pn532 = PN532_SPI(self._spi, self._chip_select, debug=False)
            firmware = self._pn532.firmware_version
            if not firmware:
                raise RuntimeError(
                    "PN532 did not respond; check SPI mode, chip-select wiring, and module power."
                )
            self.firmware_version = tuple(firmware)
            self._pn532.SAM_configuration()
        except Exception:
            self.close()
            raise

    @staticmethod
    def format_uid(uid: bytes | bytearray | list[int]) -> str:
        if not uid:
            raise ValueError("PN532 returned an empty card UID.")
        return "".join(f"{byte:02X}" for byte in uid)

    def read_uid(self, timeout_seconds: float) -> str | None:
        target = self._pn532.read_passive_target(timeout=max(timeout_seconds, 0.05))
        return self.format_uid(target) if target is not None else None

    def close(self) -> None:
        chip_select = getattr(self, "_chip_select", None)
        spi = getattr(self, "_spi", None)
        if chip_select is not None:
            chip_select.deinit()
        if spi is not None:
            spi.deinit()


class OpenCVCamera:
    """Open a USB/V4L2 camera only when a recognized card starts verification."""

    def __init__(self, device_index: int = 0):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV camera mode requires opencv-contrib-python.") from exc
        self._cv2 = cv2
        self._device_index = device_index
        self._camera: Any = None

    def capture(self) -> Any:
        if self._camera is None:
            backend = (
                self._cv2.CAP_V4L2
                if os.name == "posix" and hasattr(self._cv2, "CAP_V4L2")
                else self._cv2.CAP_ANY
            )
            self._camera = self._cv2.VideoCapture(self._device_index, backend)
            if not self._camera.isOpened():
                self._camera.release()
                self._camera = None
                raise RuntimeError(f"Could not open camera device {self._device_index}.")
        frame = None
        for _ in range(4):
            ok, frame = self._camera.read()
            if ok and frame is not None:
                return frame
        raise RuntimeError("Camera did not provide a frame.")

    def close(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None


class PiCamera2:
    """Lazy Picamera2 adapter so the camera stays idle between card scans."""

    def __init__(self):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Picamera2 mode requires OpenCV and the Raspberry Pi OS picamera2 package.") from exc
        self._cv2 = cv2
        self._camera: Any = None

    def _start(self) -> None:
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError("Picamera2 mode requires the Raspberry Pi OS picamera2 package.") from exc
        self._camera = Picamera2()
        configuration = self._camera.create_still_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        self._camera.configure(configuration)
        self._camera.start()
        time.sleep(1)

    def capture(self) -> Any:
        if self._camera is None:
            self._start()
        frame = self._camera.capture_array()
        return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        if self._camera is not None:
            self._camera.stop()
            self._camera = None
