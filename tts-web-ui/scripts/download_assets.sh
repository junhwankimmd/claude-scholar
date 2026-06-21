#!/usr/bin/env bash
# Download Supertonic 3 ONNX models + preset voice styles from Hugging Face.
# These assets are required for synthesis (the ~99M-param model weights).
#
# Result layout (what the backend expects):
#   tts-web-ui/assets/onnx/{duration_predictor,text_encoder,vector_estimator,vocoder}.onnx
#   tts-web-ui/assets/onnx/tts.json
#   tts-web-ui/assets/onnx/unicode_indexer.json
#   tts-web-ui/assets/voice_styles/{M1..M5,F1..F5}.json
#
# Requires git + git-lfs (the HF repo uses LFS for the .onnx files).
#   macOS:   brew install git-lfs && git lfs install
#   generic: see https://git-lfs.com
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$HERE/assets}"

if ! command -v git-lfs >/dev/null 2>&1; then
  echo "git-lfs not found. Install it first: https://git-lfs.com" >&2
  exit 1
fi

git lfs install
if [ -d "$DEST/.git" ]; then
  echo "Updating existing assets in $DEST"
  git -C "$DEST" pull
else
  echo "Cloning Supertonic 3 assets into $DEST"
  git clone https://huggingface.co/Supertone/supertonic-3 "$DEST"
fi

echo
echo "Done. Verify:"
echo "  ls $DEST/onnx"
echo "  ls $DEST/voice_styles"
