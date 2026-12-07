from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .models import Camera, FaceEngine, FaceMatch


class FaceDetectionError(ValueError):
    """A frame does not contain exactly one face."""

    def __init__(self, count: int):
        self.count = count
        if count == 0:
            detail = (
                "No face was detected. Use one clear, front-facing, well-lit photo "
                "where the face is large and unobstructed; try a tighter crop if needed."
            )
        else:
            detail = (
                f"Found {count} faces. Use a photo containing only the person being enrolled "
                "or verified."
            )
        super().__init__(f"Expected exactly one face in the image; found {count}. {detail}")


def verify_from_camera(
    camera: Camera,
    engine: FaceEngine,
    template: bytes,
    timeout_seconds: float = 10.0,
    on_wait: Callable[[float, int], None] | None = None,
    on_frame: Callable[[Any], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> FaceMatch:
    """Wait for one face in the camera view, then verify it before the deadline."""
    # A monotonic clock keeps the deadline stable if the Pi's wall clock is adjusted.
    deadline = time.monotonic() + timeout_seconds
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Camera verification was cancelled.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"No single face detected within {timeout_seconds:g} seconds.")

        image = camera.capture()
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Camera verification was cancelled.")
        if on_frame is not None:
            on_frame(image)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Camera verification was cancelled.")
        try:
            match = engine.verify(template, image)
        except FaceDetectionError as exc:
            # Wait through empty frames while the person moves into view, but
            # fail immediately if anyone else is also in the camera frame.
            if exc.count != 0:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"No single face detected within {timeout_seconds:g} seconds."
                ) from exc
            if on_wait is not None:
                on_wait(remaining, exc.count)
            time.sleep(min(0.15, remaining))
            continue

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Camera verification was cancelled.")
        if time.monotonic() > deadline:
            raise TimeoutError(f"No single face detected within {timeout_seconds:g} seconds.")
        return match


class DemoFaceEngine:
    """Exact-image workflow stub. This is not face recognition."""

    name = "DEMO — exact image only"
    template_id = "demo-exact-image-v1"

    def enroll(self, photo_path: Path) -> bytes:
        return hashlib.sha256(photo_path.read_bytes()).digest()

    def verify(self, template: bytes, image: Any) -> FaceMatch:
        if not isinstance(image, Path):
            raise ValueError("Demo mode verifies selected image files only.")
        candidate = hashlib.sha256(image.read_bytes()).digest()
        matched = candidate == template
        return FaceMatch(matched, 1.0 if matched else 0.0)


class OpenCVSFaceEngine:
    """YuNet face detection and SFace embeddings using OpenCV's CPU backend.

    Enrollment stores a normalized embedding, not the live frame. Verification
    aligns the detected face and compares normalized embeddings by cosine score.
    """

    name = "OpenCV YuNet + SFace"

    def __init__(
        self,
        detector_model: Path,
        recognizer_model: Path,
        threshold: float = 0.40,
    ):
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV mode requires the 'pi' extra (opencv-contrib-python and numpy)."
            ) from exc
        if not detector_model.is_file():
            raise FileNotFoundError(f"YuNet model not found: {detector_model}")
        if not recognizer_model.is_file():
            raise FileNotFoundError(f"SFace model not found: {recognizer_model}")
        self._cv2 = cv2
        self._np = np
        self._threshold = threshold
        # Model hashes make a database template invalid as soon as either model
        # file changes, even when the replacement keeps the same filename.
        model_hash = hashlib.sha256()
        for model_path in (detector_model, recognizer_model):
            with model_path.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                    model_hash.update(chunk)
        self.template_id = f"opencv-yunet-sface-v1:{model_hash.hexdigest()}"
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_model), "", (320, 320), 0.7, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model), "")

    def enroll(self, photo_path: Path) -> bytes:
        image = self._cv2.imread(str(photo_path))
        if image is None:
            raise ValueError("The enrollment photo could not be decoded.")
        return self._embedding(image).tobytes()

    def verify(self, template: bytes, image: Any) -> FaceMatch:
        if isinstance(image, Path):
            image = self._cv2.imread(str(image))
        if image is None:
            raise ValueError("The verification image could not be decoded.")
        stored = self._np.frombuffer(template, dtype=self._np.float32)
        candidate = self._embedding(image)
        if stored.shape != candidate.shape or not stored.size:
            raise ValueError(
                "Stored face template is incompatible with the configured model. "
                "Re-enroll this person's face photo using the current model."
            )
        denominator = float(self._np.linalg.norm(stored) * self._np.linalg.norm(candidate))
        score = float(self._np.dot(stored, candidate) / denominator) if denominator else 0.0
        return FaceMatch(score >= self._threshold, score)

    def _embedding(self, image: Any) -> Any:
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("The selected image has invalid dimensions.")

        # Very large phone photos waste Pi CPU, while tiny thumbnails can leave
        # YuNet too little detail. Normalize the detection input but keep the
        # original image for SFace's alignment and embedding.
        scale = min(1.0, 1280 / max(width, height))
        if min(width, height) * scale < 320:
            # Upscale small inputs only when the 1280-pixel ceiling allows it.
            scale = min(1280 / max(width, height), 320 / min(width, height))
        detection_width = max(1, round(width * scale))
        detection_height = max(1, round(height * scale))
        detection_image = image
        if (detection_width, detection_height) != (width, height):
            interpolation = (
                self._cv2.INTER_AREA if scale < 1 else self._cv2.INTER_CUBIC
            )
            detection_image = self._cv2.resize(
                image,
                (detection_width, detection_height),
                interpolation=interpolation,
            )

        self._detector.setInputSize((detection_width, detection_height))
        _, faces = self._detector.detect(detection_image)
        if faces is None or len(faces) != 1:
            count = 0 if faces is None else len(faces)
            raise FaceDetectionError(count)

        # YuNet reports coordinates in the resized detection image. Scale the
        # box and five landmarks back before aligning against the original pixels.
        face = faces[0].copy()
        scale_x = width / detection_width
        scale_y = height / detection_height
        face[[0, 2, 4, 6, 8, 10, 12]] *= scale_x
        face[[1, 3, 5, 7, 9, 11, 13]] *= scale_y
        aligned = self._recognizer.alignCrop(image, face)
        features = self._recognizer.feature(aligned).astype(self._np.float32).reshape(-1)
        norm = float(self._np.linalg.norm(features))
        if not norm:
            raise ValueError("Face model returned an empty embedding.")
        return features / norm
