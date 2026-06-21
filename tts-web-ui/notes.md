# Notes — Supertonic TTS Web UI

## Findings
- Supertonic = on-device ONNX TTS (99M params, 31 langs, 44.1kHz, MIT).
  Repo already ships a browser/WebGPU demo (`web/`), a Python SDK (`py/`),
  Node, and many native runtimes. The Python SDK also has `supertonic serve`
  (HTTP server) but it requires `pip install supertonic` + HF download.
- Inference is 4 ONNX models run in sequence per chunk:
  duration_predictor → text_encoder → vector_estimator (×total_step loop)
  → vocoder. So `total_step` linearly scales the heaviest stage's cost.
- `tts.__call__` chunks long text (max 300 chars; 120 for ko/ja) and inserts
  0.3s silence between chunks; returns wav `[1, T]` + duration `[1]`.
- Assets layout (HF `Supertone/supertonic-3`): `onnx/*.onnx`,
  `onnx/tts.json`, `onnx/unicode_indexer.json`, `voice_styles/{M1..F5}.json`.

## Environment constraints (this container)
- HuggingFace blocked (`host_not_allowed`, 403) → cannot fetch weights or run
  real inference here. PyPI + GitHub reachable.
- Upstream `load_text_to_speech(use_gpu=True)` raises NotImplementedError, so the
  backend builds its own provider list (CUDA→CPU fallback) via the lower-level
  loaders and reports the EP ONNX Runtime actually selected.

## Design decisions
- Encode WAV with stdlib `wave` (16-bit PCM) → no soundfile/libsndfile dep.
- Serialize inference with a lock so benchmark latencies aren't skewed by
  concurrent requests; warmup runs excluded from stats.
- RTF as the headline metric (<1 = faster than real time); also expose ×RT,
  chars/s, and p50/p95 for benchmark runs.
- Lazy model load so /api/health and the UI work before assets exist; synth
  returns 503 with a clear "download assets" message.

## Verification performed (here, without weights)
- `py_compile` all modules: OK.
- metrics unit check: RTF/speedup/percentiles/aggregate correct.
- TestClient: /api/health, /api/voices (32 langs), / (HTML 200),
  /api/synthesize → 503 (no assets) + 422 (empty text), /api/benchmark → 503.
- Mock-model end-to-end: synthesize trims to int(sr·dur), valid 44.1kHz/16-bit
  mono WAV produced, metrics populated.
- NOT verified: real synthesis latency/RTF (needs weights + network). User runs
  `bench.py` or the UI on their hardware to get real numbers.
