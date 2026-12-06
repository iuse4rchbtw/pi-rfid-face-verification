#!/usr/bin/env bash
set -euo pipefail

# Run this launcher from any directory; the app and its default data path are
# resolved relative to this project rather than the shell's current directory.
cd "$(dirname "${BASH_SOURCE[0]}")"

# Explicitly select development-only adapters so demo use never opens Pi hardware.
export PI_RFID_READER=mock
export PI_CAMERA=opencv
export PI_FACE_ENGINE=opencv

exec python3 -m pi_face_verify.app
