# Task Plan — Supertonic TTS Web UI (performance-focused)

## Goal
Build a runnable web UI that drives the Supertonic ONNX TTS model and **measures
performance** (latency, RTF/real-time factor, throughput), so the user can
evaluate how fast Supertonic is on their hardware.

## Decision (confirmed by user)
- Architecture: **Python (FastAPI) backend running the ONNX model directly +
  a single-page performance dashboard frontend.** (Not browser/WebGPU.)
- Rationale: reproducible server-side numbers (CPU or GPU), no browser/GPU
  dependency, includes a benchmark mode.

## Hard constraint discovered
- HuggingFace is network-blocked in this build container
  (`host_not_allowed`, HTTP 403). So model weights (~99M params) **cannot be
  downloaded or run here.** PyPI + GitHub are reachable.
- Consequence: I deliver fully runnable code + instrumentation + docs. The
  user produces real numbers where they run it (with assets + network).

## Inference interface (from supertonic/py/helper.py, MIT)
- `load_text_to_speech(onnx_dir, use_gpu=False)` -> TextToSpeech
- `tts(text, lang, style, total_step, speed) -> (wav[1,T] float32, duration[1])`
- `tts.batch(texts, langs, style, total_step, speed)` for batched synth
- `load_voice_style([paths]) -> Style`
- `tts.sample_rate` (44100)
- assets layout: `assets/onnx/{duration_predictor,text_encoder,vector_estimator,vocoder}.onnx`
  + `assets/onnx/tts.json` + `assets/onnx/unicode_indexer.json`
  + `assets/voice_styles/{M1..M5,F1..F5}.json`

## Build steps
- [x] P0 Explore supertonic, pick architecture, read inference API
- [x] P0 Confirm architecture with user
- [x] P0 Vendor helper.py -> backend/supertonic_helper.py (MIT attribution)
- [x] P0 backend/metrics.py — timing + aggregation (mean/p50/p95/rtf/throughput)
- [x] P0 backend/app.py — FastAPI: /api/health, /api/voices, /api/synthesize,
      /api/benchmark; serve frontend; lazy model load; CPU/GPU provider select
- [x] P0 frontend/index.html + style.css + app.js — controls + perf dashboard
      + benchmark panel + run history
- [x] P1 bench.py — headless CLI benchmark (no browser)
- [x] P1 requirements.txt, scripts/download_assets.sh, README.md
- [x] P0 Verify: py_compile, metrics unit test, TestClient endpoints, mock e2e
- [ ] P0 Commit + push to claude/tts-web-ui-supertonic-s1nzm6 (in progress)

## Verification possible here
- `python -c "import ast; compile()"` syntax check on all .py
- Import FastAPI app with model load skipped (lazy) and hit /api/health,
  /api/voices (voices read from assets dir; returns empty list gracefully)
- Cannot run /api/synthesize end-to-end (no weights) — documented.

## Risks / limits
- No real perf numbers from this container (HF blocked).
- GPU path uses CUDAExecutionProvider if onnxruntime-gpu installed; untested
  upstream ("GPU mode is not fully tested").
