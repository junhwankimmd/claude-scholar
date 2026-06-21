#!/usr/bin/env python3
"""Generate Korean speech samples with the loaded Supertonic engine.

Writes one WAV per (voice) into results/ and prints per-sample metrics, so you
can quickly judge how well the model reads a Korean script before opening the UI.

Usage:
  python scripts/ko_sample.py
  python scripts/ko_sample.py --text "안녕하세요" --voices M1 F1 --steps 16
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app import engine  # noqa: E402


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())

DEFAULT_TEXT = (
    "안녕하세요. 오늘은 슈퍼토닉 음성 합성 모델로 한국어 대본을 읽어 보는 "
    "테스트입니다. 발음과 억양이 자연스러운지, 숫자 2026년과 영어 단어 "
    "AI도 잘 읽는지 확인해 보겠습니다."
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--voices", nargs="+", default=["M1", "F1"])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    engine.ensure_loaded()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Provider: {engine.provider} | lang={args.lang} steps={args.steps} "
          f"speed={args.speed} chars={len(args.text)}")

    sr = None
    for voice in args.voices:
        audio, m = engine.synthesize(
            args.text, args.lang, voice, args.steps, args.speed
        )
        sr = m.sample_rate
        out = outdir / f"ko_{voice}.wav"
        write_wav(out, audio, sr)
        print(f"  {voice}: {out}  audio={m.audio_duration_s:.2f}s  "
              f"infer={m.inference_time_s:.2f}s  RTF={m.rtf:.3f}  "
              f"{m.speedup_xrt:.2f}xRT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
