# Handoff — Supertonic TTS Web UI (session 2026-06-21)

Continuation notes for picking this up in another session. The original build
notes are in `task_plan.md` / `notes.md`; this file records what changed *after*
the model was actually downloaded and run on real hardware.

## Current state (verified on this machine: macOS, CPU)
- Branch: `claude/tts-web-ui-benchmark-gyil5w`
- Env: Python 3.12 venv at `tts-web-ui/.venv` (gitignored)
- Model assets downloaded to `tts-web-ui/assets/` (gitignored; from HF
  `Supertone/supertonic-3`): 4 ONNX + `tts.json` + `unicode_indexer.json` +
  10 voice styles (M1–M5, F1–F5)
- Run: `cd tts-web-ui/backend && ../.venv/bin/python app.py` → http://127.0.0.1:7860
- Real numbers (CPU, `total_step=8`): EN RTF ~0.20 (≈4.9× real-time);
  KO RTF ~0.20 (≈5.06× real-time). **Korean synthesis confirmed working.**

## Changes made this session (frontend only)
Goal: make the WAV download obvious and informative.
- `frontend/style.css`: `.dl-btn` restyled from a faint text link to a solid
  accent **button**; added `.dl-btn.disabled` (dimmed, non-clickable).
- `frontend/index.html`: `#audio-wrap` no longer starts `hidden` — the audio
  player + download button are **always visible**; the download `<a>` starts
  with `disabled` + `aria-disabled` so its position is previewed before synthesis.
- `frontend/app.js`: `renderAudio(b64, req)` now (a) enables the button on
  success (removes `disabled`) and (b) sets a dynamic filename
  `supertonic_${lang}_${voice}.wav` (e.g. `supertonic_ko_F1.wav`).

## How to run / continue (fresh clone elsewhere)
1. `cd tts-web-ui && python -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. `bash scripts/download_assets.sh`   # needs git-lfs + network to huggingface.co
3. `cd backend && ../.venv/bin/python app.py` → open http://127.0.0.1:7860
4. Generate with Language `ko`, Voice `F1` to see the dynamic-filename download.

## Not in git (must regenerate on another machine)
- `.venv/` and `assets/` are gitignored. A clone elsewhere needs steps 1–2 above
  before synthesis works (UI loads either way; synth returns 503 without assets).

## Possible next steps
- Optionally hide the empty audio player until first synthesis (currently shown
  for stable layout / position preview).
- Live UI verification of the enabled state + actual download filename was not
  automated this session (browser was view-only); a manual Generate confirms it.
