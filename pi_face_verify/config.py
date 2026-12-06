from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Validated, environment-based settings so Pi hardware stays optional."""

    data_dir: Path
    rfid_reader: str
    camera: str
    face_engine: str
    detector_model: Path
    recognizer_model: Path
    face_threshold: float
    pn532_cs_pin: str

    @classmethod
    def from_env(cls, app_dir: Path | None = None) -> Settings:
        # Normal startup targets the Pi hardware; the demo launch scripts override
        # these values so a laptop can run without a reader, camera, or model weights.
        root = app_dir or Path(__file__).resolve().parent.parent
        data_dir = Path(os.environ.get("PI_APP_DATA_DIR", root / "data")).expanduser()
        reader = os.environ.get("PI_RFID_READER", "pn532").lower()
        camera = os.environ.get("PI_CAMERA", "opencv").lower()
        engine = os.environ.get("PI_FACE_ENGINE", "opencv").lower()
        threshold = float(os.environ.get("PI_FACE_THRESHOLD", "0.40"))
        if reader not in {"mock", "pn532"}:
            raise ValueError("PI_RFID_READER must be 'mock' or 'pn532'.")
        if camera not in {"file", "opencv", "picamera2"}:
            raise ValueError("PI_CAMERA must be 'file', 'opencv', or 'picamera2'.")
        if engine not in {"demo", "opencv"}:
            raise ValueError("PI_FACE_ENGINE must be 'demo' or 'opencv'.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("PI_FACE_THRESHOLD must be between 0 and 1.")

        detector = os.environ.get(
            "PI_FACE_DETECTOR_MODEL",
            root / "models" / "face_detection_yunet_2023mar.onnx",
        )
        recognizer = os.environ.get(
            "PI_FACE_RECOGNIZER_MODEL",
            root / "models" / "face_recognition_sface_2021dec.onnx",
        )
        chip_select = os.environ.get("PI_RFID_CS_PIN", "D8").strip()
        if not chip_select:
            raise ValueError("PI_RFID_CS_PIN must name a Blinka board pin, such as 'D8'.")
        return cls(
            data_dir=data_dir,
            rfid_reader=reader,
            camera=camera,
            face_engine=engine,
            detector_model=Path(detector).expanduser(),
            recognizer_model=Path(recognizer).expanduser(),
            face_threshold=threshold,
            pn532_cs_pin=chip_select,
        )
