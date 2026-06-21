#!/usr/bin/env python3
"""Headless benchmark for Supertonic TTS — no browser needed.

Reuses the same Engine as the web backend, runs warmup + N iterations, and
prints aggregated latency / RTF / throughput. Optionally writes JSON.

Examples
  python bench.py
  python bench.py --n 20 --warmup 2 --steps 8 --voice M1 --lang en
  USE_GPU=1 python bench.py --n 20 --json bench.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from app import engine  # noqa: E402  (reuses model loader + timing)
from metrics import aggregate  # noqa: E402

DEFAULT_TEXT = (
    "This morning, I took a walk in the park, and the sound of the birds and "
    "the breeze was so pleasant that I stopped for a long time just to listen."
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Supertonic TTS benchmark")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--voice", default=os.environ.get("DEFAULT_VOICE", "M1"))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--speed", type=float, default=1.05)
    ap.add_argument("--n", type=int, default=10, help="measured iterations")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--json", default=None, help="write full results to this path")
    args = ap.parse_args()

    try:
        engine.ensure_loaded()
    except Exception as e:
        print(f"ERROR: could not load model: {e}", file=sys.stderr)
        print("Download assets first (see scripts/download_assets.sh).", file=sys.stderr)
        return 2

    print(f"Provider: {engine.provider} | load: {engine.load_time_s}s | "
          f"voice={args.voice} lang={args.lang} steps={args.steps} "
          f"speed={args.speed} chars={len(args.text)}")
    print(f"Warmup x{args.warmup} …")
    for _ in range(args.warmup):
        engine.synthesize(args.text, args.lang, args.voice, args.steps, args.speed)

    samples = []
    for i in range(args.n):
        _, m = engine.synthesize(args.text, args.lang, args.voice, args.steps, args.speed)
        samples.append(m)
        print(f"  run {i+1:>3}/{args.n}: {m.inference_time_s:.3f}s  "
              f"RTF={m.rtf:.3f}  {m.speedup_xrt:.2f}xRT")

    summary = aggregate(samples)
    lat, rtf = summary["latency_s"], summary["rtf"]
    print("\n=== Summary ===")
    print(f"runs:            {summary['n']}")
    print(f"latency  mean:   {lat['mean']:.3f}s   p50 {lat['p50']:.3f}  "
          f"p95 {lat['p95']:.3f}  min {lat['min']:.3f}  max {lat['max']:.3f}")
    print(f"RTF      mean:   {rtf['mean']:.3f}  (p95 {rtf['p95']:.3f})")
    print(f"throughput:      {summary['aggregate_speedup_xrt']:.2f}x real-time "
          f"({summary['total_audio_s']:.1f}s audio / {summary['total_wall_s']:.1f}s wall)")

    if args.json:
        summary["execution_provider"] = engine.provider
        Path(args.json).write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
