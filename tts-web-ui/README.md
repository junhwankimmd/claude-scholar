# Supertonic TTS — Web UI & Performance Dashboard

A small **FastAPI backend + single-page dashboard** that runs the
[Supertonic 3](https://huggingface.co/Supertone/supertonic-3) ONNX text-to-speech
model directly and **measures how fast it is**: per-request latency, RTF
(real-time factor), ×real-time speedup, and chars/sec — plus a benchmark mode
that aggregates p50 / p95 / throughput over N runs.

Built on the inference helper from
[supertone-inc/supertonic](https://github.com/supertone-inc/supertonic)
(vendored as `backend/supertonic_helper.py`, MIT).

## Why this and not the browser demo?
Supertonic already ships an in-browser WebGPU demo. This UI instead runs the
model **server-side** so the numbers are reproducible (fixed CPU/GPU, no browser
variance) and includes a dedicated benchmark endpoint — better for *evaluating
performance*, which is the goal here.

## What you get
- `POST /api/synthesize` → WAV (base64) + metrics for one synthesis
- `POST /api/benchmark` → warmup + N runs → mean/p50/p95 latency, mean RTF, throughput
- A dashboard with text/voice/language/steps/speed controls, audio playback,
  WAV download, a live metric grid, a benchmark bar chart, and a run-history table
- `bench.py` — the same benchmark, headless, for CI/terminal use

## 1. Install
```bash
cd tts-web-ui
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
GPU instead of CPU:
```bash
pip uninstall -y onnxruntime && pip install onnxruntime-gpu==1.23.1
# then start with USE_GPU=1
```

## 2. Download model assets (~required for synthesis)
The model weights live on Hugging Face and are **not** in this repo.
```bash
bash scripts/download_assets.sh        # needs git-lfs
# -> tts-web-ui/assets/onnx/*.onnx, assets/onnx/{tts,unicode_indexer}.json,
#    assets/voice_styles/{M1..F5}.json
```
> Note: download requires network access to `huggingface.co`. In sandboxed
> environments where HF is blocked, fetch the assets elsewhere and copy the
> `assets/` directory in. Without assets the UI loads but synthesis returns 503.

Point elsewhere with env vars if your assets live in another path:
`ASSETS_DIR`, `ONNX_DIR`, `VOICE_STYLES_DIR`.

## 3. Run the web UI
```bash
cd backend
python app.py                 # http://127.0.0.1:7860
# or: uvicorn app:app --host 127.0.0.1 --port 7860
```
Open http://127.0.0.1:7860 — interactive API docs at `/docs`.

Env vars: `HOST`, `PORT`, `USE_GPU=1`, `DEFAULT_VOICE=M1`.

## 4. Or benchmark from the terminal
```bash
python bench.py --n 20 --warmup 2 --steps 8 --voice M1 --lang en --json bench.json
USE_GPU=1 python bench.py --n 20
```

## Metrics — what they mean
| metric | meaning |
|---|---|
| **inference (s)** | wall-clock time of the synthesis call |
| **audio len (s)** | duration of speech produced |
| **RTF** | `inference / audio_len`. **< 1 = faster than real time** (lower is better) |
| **× real-time** | `audio_len / inference`. Higher is better |
| **chars / s** | input characters synthesized per second |
| **p50 / p95** | median / 95th-percentile latency across benchmark runs |
| **aggregate ×RT** | total audio seconds ÷ total wall seconds over the whole run |

Warmup runs are excluded from benchmark stats (the first call pays graph init /
cache costs). Inference is serialized by a lock so timings aren't skewed by
concurrent requests.

## Project layout
```
tts-web-ui/
├── backend/
│   ├── app.py                 # FastAPI: /api/health|voices|synthesize|benchmark + static
│   ├── metrics.py             # RTF / latency / aggregation
│   ├── supertonic_helper.py   # vendored ONNX inference (MIT, from supertonic)
│   └── SUPERTONIC_LICENSE
├── frontend/                  # index.html + style.css + app.js (no build step)
├── bench.py                   # headless benchmark CLI
├── scripts/download_assets.sh
└── requirements.txt
```

## License
Backend serving/UI code: MIT (this repo). Vendored inference helper and the
Supertonic model: © Supertone Inc., MIT (see `backend/SUPERTONIC_LICENSE`).
