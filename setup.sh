#!/bin/bash
# One-time setup on an Apple Silicon Mac. Needs Homebrew and uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")"

brew install python@3.11 ffmpeg-full rubberband
brew install --cask font-noto-sans-malayalam

for env in audio tts; do
  uv venv --python 3.11 "envs/$env"
  uv pip install --python "envs/$env/bin/python" -r "requirements-$env.txt"
done

echo "Done. The separation model downloads into models/separator on the first ./dub prep."
