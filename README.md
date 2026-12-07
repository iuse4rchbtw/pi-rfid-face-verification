# Pi RFID Face Verification

A local desktop application for registering people, associating multiple RFID cards with each person, and verifying a scanned card against a face photo. It uses Tkinter, SQLite, a PN532 reader over I2C, and OpenCV YuNet/SFace inference. Normal startup uses production hardware/model settings; separate launchers select the clearly marked exact-image demo mode.

## Run in production mode

Normal startup defaults to production adapters: PN532 RFID over I2C, a USB camera through OpenCV, and YuNet/SFace inference. Install the optional Pi dependencies and download the two ONNX files as described below, or override their paths with the model environment variables. Production startup fails with a clear error if hardware support or model files are missing.

```bash
# Run from the project directory.
python -m pi_face_verify.app
```

The main screen continuously waits for card scans. A known, registered card starts a face check; an unknown card is denied without activating the camera. With `opencv` or `picamera2` camera mode, the camera starts only after a known card scan and waits up to 10 seconds for one face to appear. Empty frames are retried; detecting multiple faces immediately fails closed without comparing any face to the stored template. The camera is stopped after the attempt. Only one face-verification camera session runs at once.

The app opens one persistent, full-screen user-facing display. It shows **Waiting for card scan...** while idle, switches to the live webcam with the card owner's name, grade, and section during verification, briefly shows **ACCESS GRANTED** or **ACCESS DENIED**, then returns to the waiting message. Longer identity and result messages wrap across multiple lines. The same window is reused for every state. The admin window and user-facing display are mutually exclusive: press **F12** to switch between them, and only the selected window remains visible. The RFID reader keeps polling during verification and while the result is shown; scans received during that time are queued in order rather than dropped. Press **Escape** or select **Cancel verification** to cancel an active camera check.

The recent activity table displays all verification events and includes latency in milliseconds. This measures the elapsed time for a known card's face-verification attempt, including camera startup/shutdown; unknown cards have no face-verification latency. Scroll the table to see older events. Existing event history is migrated automatically and keeps a blank latency because its duration was not recorded.

The **Attendance** tab records a local-time **IN** or **OUT** only after successful card and face verification. Events alternate per person per date, beginning with IN. The report includes all enrolled people for the selected date, even with no scans, and shows first IN, final OUT, lateness, and pending or overdue checkout. A first IN strictly after **07:05:00** is late; exactly 07:05:00 is on time. An unmatched IN is flagged overdue at **18:00**; the report loads on startup and refreshes every minute while open.

## Bulk-register a directory of faces

For a folder tree organized as `parent/grade/section/image`, use the separate CLI tool to enroll many people in one run. Each image filename must start with a class number followed by the person's last name; the class number is ignored. For example, `12/ABAD/B01 DELA CRUZ.png` becomes grade `12`, section `ABAD`, name `DELA CRUZ`. Each prepared image is assigned one RFID card tap, and the CLI advances to the next image:

```bash
python -m pi_face_verify.mass_enroll /path/to/parent
```

It prepares face templates first and skips unreadable files or photos without exactly one detectable face. Then it continuously waits for the next PN532 card; type `skip` to move past a person or `quit` to stop. If a tapped card is already assigned, remove it and tap a different card. When a surname repeats within the same grade and section, later people get a numeric suffix (for example, `DELA CRUZ 2`); existing database entries are included when choosing the next number. Photos are copied into the app's local `data/photos/` directory, and new people use the same SQLite database as the GUI.

The CLI selects its reader from `PI_RFID_READER`, just like the GUI: `pn532` (the default) waits for physical PN532 I2C card taps, while `mock` accepts a typed UID at the terminal for each image. Set `PI_FACE_ENGINE=demo` only for exact-image workflow testing, not real face matching.

In the **People & cards** tab, register a person with name, grade, section, and a photo. Use one front-facing, well-lit photo with the face unobstructed and large in the frame; crop out other people and distant backgrounds. Large photos are resized for detection while the original is retained for embedding. When the register dialog opens, it takes over RFID scans: tap one or more cards and their UIDs are added to that person. The main-screen verification handler does not receive those taps. You can also type UIDs in the dialog. After saving or closing it, the main screen resumes handling card taps. Select a person and choose **Edit details** to change their name, grade, or section, or **Re-enroll face** to replace their photo and face template without changing their RFID cards. **Delete person** asks for confirmation, removes their card assignments, and retains verification history without the person link; app-managed photos are removed when no other person uses them.

You can use the people list without a mouse: press **Alt+2** to focus it, use **Up/Down** to select a person, **Enter** or **F2** to edit details, and **Delete** to remove the selected person.

Templates are tagged with a fingerprint of the configured face-model files. Existing databases are migrated automatically; templates created before this metadata existed are marked unknown and must be re-enrolled before they can be verified. Re-enrollment is also required after changing either model file. This avoids comparing embeddings made by incompatible model versions.

## Run the demo

The demo launchers explicitly force mock RFID, file-based camera input, and exact-image comparison. They work without Pi hardware or model weights:

```bash
bash run-demo.sh
```

On Windows PowerShell, run `.\run-demo.ps1`. With mock RFID, both the admin footer and user-facing kiosk have a UID entry; the kiosk focuses its field when opened. Enter a known card UID to simulate a scan, then choose an image to check. Demo verification passes only when that file's bytes are identical to the enrollment photo. File-camera mode does not have the 10-second camera wait. This is only for practicing the screens and persistence: demo verification is **not face recognition and must never be used for access control**.

### Test a USB webcam on Windows

Install the CPU inference packages, download the YuNet and SFace ONNX files using the model-download steps in the Raspberry Pi setup section, then set their paths in PowerShell. The mock RFID reader lets you exercise the flow without a PN532:

```powershell
python -m pip install -r requirements.txt
$env:PI_RFID_READER = "mock"
$env:PI_CAMERA = "opencv"
$env:PI_CAMERA_DEVICE = "0"
$env:PI_FACE_ENGINE = "opencv"
$env:PI_FACE_DETECTOR_MODEL = "C:\models\face_detection_yunet_2023mar.onnx"
$env:PI_FACE_RECOGNIZER_MODEL = "C:\models\face_recognition_sface_2021dec.onnx"
python -m pi_face_verify.app
```

In the app, register a person with a clear face photo and a test UID. On the main screen, enter that UID under **Demo card UID** and select the webcam's device index if `0` is not your camera. The webcam starts only after the registered UID is scanned; face the camera within 10 seconds. Use `1` for `PI_CAMERA_DEVICE` if another camera is index `0`.

Data is stored locally in `data/verification.sqlite3` and `data/photos/`. Override the location with `PI_APP_DATA_DIR`. Keep backups and access to these files protected.

## Raspberry Pi 4 setup

1. Enable I2C in `raspi-config` and reboot. The default PN532 I2C address is `0x24`; you can check that the reader is visible with `i2cdetect -y 1` (from `i2c-tools`).
2. Set your PN532 breakout's interface switches/jumpers to **I2C**. Connect it to the Raspberry Pi 4:

   | PN532 breakout | Raspberry Pi 4 |
   | --- | --- |
   | VCC | 3V3 (pin 1), if supported by your breakout |
   | GND | Ground (pin 6) |
   | SDA | I2C1 SDA / GPIO2 (pin 3) |
   | SCL | I2C1 SCL / GPIO3 (pin 5) |
   | P32 / H_REQ | GPIO18 (pin 12), default Blinka pin `D12` |
   | RSTPD_N / reset | GPIO25 (pin 22), default Blinka pin `D6` |

   The Adafruit PN532 I2C driver recommends connecting P32/H_REQ on Raspberry Pi so it can wake the reader without relying on I2C clock stretching; this app uses that pin by default. If your breakout labels these pins differently or does not expose them, check its documentation before wiring. Breakout layouts and voltage requirements differ; never apply 5 V logic to Raspberry Pi GPIO.
3. Install Tkinter, PN532/Blinka, camera, and OpenCV packages. Raspberry Pi OS package names and OpenCV builds vary by release. One option is:

   ```bash
   sudo apt update
   sudo apt install python3-tk python3-opencv python3-venv i2c-tools
   python3 -m venv --system-site-packages .venv
   . .venv/bin/activate
   python -m pip install -e .
   python -m pip install adafruit-blinka adafruit-circuitpython-pn532
   ```

   Check that the installed OpenCV build includes `FaceDetectorYN` and `FaceRecognizerSF`. If not, use a compatible `opencv-contrib-python` build for your OS/Python release. The project's `pi` extra includes Adafruit Blinka and the CircuitPython PN532 driver (which provides its I2C interface), plus the OpenCV dependencies; ARM wheel availability can vary.
4. Download the two ONNX files into `models/`. The official OpenCV model cards are [YuNet](https://huggingface.co/opencv/face_detection_yunet) and [SFace](https://huggingface.co/opencv/face_recognition_sface). From Bash on Linux/macOS:

   ```bash
   mkdir -p models
   curl -L "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx" \
     -o models/face_detection_yunet_2023mar.onnx
   curl -L "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx" \
     -o models/face_recognition_sface_2021dec.onnx
   ```

   In Windows PowerShell, use:

   ```powershell
   New-Item -ItemType Directory -Force models | Out-Null
   Invoke-WebRequest "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx" `
     -OutFile "models\face_detection_yunet_2023mar.onnx"
   Invoke-WebRequest "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx" `
     -OutFile "models\face_recognition_sface_2021dec.onnx"
   ```

   Model weights are intentionally excluded from Git (about 39 MB combined). The production defaults look for the downloaded files in `models/`; set the model path environment variables if you keep them elsewhere. The model repositories may have terms separate from this app's license, so review them before redistributing the weights. These are CPU-run models; no accelerator is required.

   If YuNet reports no face for a suitable photo, start with the documented `2023mar` detector and confirm the photo is front-facing, well-lit, and tightly framed. The newer `2026may` export needs a compatible OpenCV 5 runtime; an incompatible OpenCV/model combination may fail to detect faces even when the model file loads.
5. Configure and launch:

   ```bash
   export PI_RFID_READER=pn532
   export PI_RFID_I2C_ADDRESS=0x24
   export PI_RFID_REQ_PIN=D12
   export PI_RFID_RESET_PIN=D6
   export PI_CAMERA=opencv
   export PI_FACE_ENGINE=opencv
   export PI_FACE_DETECTOR_MODEL="$HOME/models/face_detection_yunet_2023mar.onnx"
   export PI_FACE_RECOGNIZER_MODEL="$HOME/models/face_recognition_sface_2021dec.onnx"
   python -m pi_face_verify.app
   ```

   For a USB webcam, use `PI_CAMERA=opencv`; the default device index is `0`, configurable with `PI_CAMERA_DEVICE`. To inspect camera indexes on Raspberry Pi OS, use `v4l2-ctl --list-devices` (from the `v4l-utils` package). For a desktop/file-based camera test, set `PI_CAMERA=file`.

## Model recommendation and limitations

For an 8 GB Raspberry Pi 4, start with **OpenCV YuNet + SFace on the CPU**: YuNet is a compact face detector and SFace produces a compact face embedding; inference needs only a single captured frame and one stored embedding per person. This is a practical lightweight baseline without a neural accelerator. Actual latency and accuracy depend on the Pi OS/OpenCV build, camera, image size, lighting, and thermal conditions; this project has not been tested on Raspberry Pi hardware.

The default cosine threshold is `0.40` (`PI_FACE_THRESHOLD`). OpenCV's published SFace benchmark threshold is not a security guarantee: tune this value using representative, consented images from the real camera and evaluate false accepts and false rejects before any deployment. The app requires exactly one detectable face in each image. It has **no liveness / anti-spoofing check**, so a printed or displayed photo may fool the face matcher. Do not rely on it as the sole access-control or attendance decision. Provide a human review and a non-biometric alternative.

Face photos and templates are sensitive biometric data, especially for children. Obtain appropriate consent and legal authorization, limit who can use the device, encrypt/protect the storage volume and backups, define a deletion/retention policy, and avoid collecting more data than needed. SQLite and the local photo directory are not encrypted by this application.

## Configuration

| Variable | Default | Values / purpose |
| --- | --- | --- |
| `PI_APP_DATA_DIR` | `./data` | Local database and photo storage |
| `PI_RFID_READER` | `pn532` | `mock` or `pn532` |
| `PI_RFID_I2C_ADDRESS` | `0x24` | PN532's 7-bit I2C address |
| `PI_RFID_REQ_PIN` | `D12` | Blinka board pin connected to PN532 P32/H_REQ |
| `PI_RFID_RESET_PIN` | `D6` | Blinka board pin connected to PN532 reset |
| `PI_CAMERA` | `opencv` | `file`, `opencv`, or `picamera2`; real cameras activate only after a known card scan |
| `PI_CAMERA_DEVICE` | `0` | OpenCV camera device index |
| `PI_FACE_ENGINE` | `opencv` | `demo` or `opencv` |
| `PI_FACE_DETECTOR_MODEL` | `./models/face_detection_yunet_2023mar.onnx` | YuNet ONNX path |
| `PI_FACE_RECOGNIZER_MODEL` | `./models/face_recognition_sface_2021dec.onnx` | SFace ONNX path |
| `PI_FACE_THRESHOLD` | `0.40` | Cosine similarity threshold, 0 to 1 |

`PI_RFID_CS_PIN` was the previous SPI setting and is no longer supported. If it is set while `PI_RFID_READER=pn532`, startup stops with an instruction to remove it; the mock/demo path ignores that obsolete setting.

The application fails closed on unknown cards and face-engine errors. Registering a person requires one card, a photo with exactly one detectable face when OpenCV is enabled, and a working configured face engine.

## Tests

Run the host-safe tests without Pi hardware or OpenCV:

```bash
python -m unittest discover -s tests -v
```
