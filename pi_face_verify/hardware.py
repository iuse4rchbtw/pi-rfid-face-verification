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
    """PN532 passive-target reader over I2C using Adafruit CircuitPython.

    The driver handles I2C framing and card polling. Raspberry Pi's I2C setup uses
    the PN532 request pin to wake the chip without relying on clock stretching.
    This adapter exposes only normalized UIDs; it never reads or writes card data.
    """

    def __init__(
        self,
        address: int = 0x24,
        req_pin: str = "D12",
        reset_pin: str = "D6",
    ):
        try:
            import board
            import busio
            import digitalio
            from adafruit_pn532.i2c import PN532_I2C
        except ImportError as exc:
            raise RuntimeError(
                "PN532 mode requires Adafruit Blinka and adafruit-circuitpython-pn532."
            ) from exc

        self._i2c = None
        self._req = None
        self._reset = None
        try:
            self._i2c = busio.I2C(board.SCL, board.SDA)
            self._req = digitalio.DigitalInOut(getattr(board, req_pin))
            self._reset = digitalio.DigitalInOut(getattr(board, reset_pin))
            self._pn532 = PN532_I2C(
                self._i2c,
                address=address,
                debug=False,
                reset=self._reset,
                req=self._req,
            )
            firmware = self._pn532.firmware_version
            if not firmware:
                raise RuntimeError(
                    "PN532 did not respond; check I2C mode, SDA/SCL, request/reset wiring, "
                    "I2C address, and module power."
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
        # Release GPIO and I2C resources even when PN532 initialization fails.
        for resource_name in ("_req", "_reset", "_i2c"):
            resource = getattr(self, resource_name, None)
            if resource is not None:
                resource.deinit()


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
