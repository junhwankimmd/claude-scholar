# Supertonic-3 TTS — Benchmark Results

Real numbers produced by running the model in this environment (not estimates).
The supertonic branch shipped runnable code but could not download weights
(HuggingFace was blocked there). In this session HuggingFace was reachable, so
weights were downloaded and the model was actually run.

## Environment

| item | value |
|---|---|
| CPU | Intel Xeon @ 2.80GHz, 4 vCPU |
| GPU | none (CPU only) |
| Execution provider | `CPUExecutionProvider` (onnxruntime 1.23.1) |
| Model | `Supertone/supertonic-3` ONNX (~398 MB weights) |
| Model load time | ~1.3 s |

Weights downloaded directly from
`https://huggingface.co/Supertone/supertonic-3` via `resolve/main` URLs
(git-lfs was not installed; `curl` over the LFS redirect works) into
`tts-web-ui/assets/`. The four ONNX graphs all load and run:
`duration_predictor` (3.7 MB), `text_encoder` (36 MB),
`vector_estimator` (256 MB), `vocoder` (101 MB).

## English latency vs. diffusion steps

Fixed text (145 chars → ~9.25 s of audio), voice M1, speed 1.05.
`vector_estimator` runs `total_step` times, so latency scales ~linearly in steps.

| steps | runs | latency mean | p50 | p95 | RTF mean | throughput |
|------:|-----:|-------------:|----:|----:|---------:|-----------:|
| 4  | 10 | 1.480 s | 1.471 | 1.532 | 0.160 | **6.25× real-time** |
| 8  | 20 | 2.611 s | 2.681 | 2.823 | 0.282 | **3.54× real-time** |
| 16 | 10 | 5.089 s | 5.050 | 5.261 | 0.550 | **1.82× real-time** |
| 32 | 10 | 9.607 s | 9.621 | 10.071 | 1.039 | 0.96× real-time |

- **RTF < 1 = faster than real time.** On this 4-core CPU the model is faster
  than real time up to ~16 steps; at 32 steps it crosses into slightly slower
  than real time (RTF 1.04).
- Quality/speed trade-off lives in `total_step`: 8 is the default; 16 gives
  smoother audio at ~2× the cost; 4 is fastest with some quality loss.

## Korean synthesis

Korean (`lang=ko`) works. Samples generated with `scripts/ko_sample.py`
(100-char Korean script mixing numbers "2026년" and the English token "AI"),
steps=16, speed=1.0:

| voice | audio | inference | RTF | speedup |
|---|---:|---:|---:|---:|
| M1 (male)   | 15.68 s | 8.03 s | 0.512 | 1.95× real-time |
| F1 (female) | 15.66 s | 8.01 s | 0.512 | 1.95× real-time |

A third sample (`F2`, short sentence) was produced end-to-end through the
running web server's `POST /api/synthesize` to confirm the full HTTP stack
(FastAPI → ONNX → WAV) handles Korean. All outputs are valid 44.1 kHz / 16-bit
mono WAV with normal speech levels (peak ≈ 0.44, non-silent).

## How to reproduce

```bash
cd tts-web-ui
pip install -r requirements.txt
bash scripts/download_assets.sh          # or curl the resolve/main URLs (no git-lfs)
python bench.py --n 20 --warmup 2 --steps 8 --voice M1 --lang en
python scripts/ko_sample.py --voices M1 F1 --steps 16    # Korean samples
cd backend && python app.py              # web UI at http://127.0.0.1:7860
```

> GPU: `pip install onnxruntime-gpu==1.23.1` then run with `USE_GPU=1` —
> not measured here (no GPU in this environment).

Raw per-run JSON for each step setting is written under `results/`
(`bench_cpu_steps{4,8,16,32}.json`); that directory is git-ignored.
