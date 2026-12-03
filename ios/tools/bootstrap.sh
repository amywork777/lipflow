#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv venv ios/.venv --python 3.12
uv pip install --python ios/.venv/bin/python -r ios/tools/requirements.txt
bash scripts/download-models.sh --samples
cp models/face_landmarker.task ios/Lipflow/Resources/
PYTHONPATH=. ios/.venv/bin/python ios/tools/convert.py
PYTHONPATH=. ios/.venv/bin/python ios/tools/validate.py
xcodegen generate --spec ios/project.yml
