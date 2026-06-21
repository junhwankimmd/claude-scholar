"""Supertonic TTS — FastAPI backend with a performance focus.

Runs the Supertonic ONNX model directly (CPU or GPU) and reports timing for
every request so the web dashboard can show how fast synthesis is.

Endpoints
  GET  /api/health      -> model/load status, execution provider, sample rate
  GET  /api/voices      -> available voice styles + languages + step/speed ranges
  POST /api/synthesize  -> {wav_base64, metrics} for one synthesis
  POST /api/benchmark   -> warmup + N runs, returns aggregated latency/RTF stats
  GET  /                -> static frontend (dashboard)

Config via environment variables (all optional):
  ASSETS_DIR        default: <repo>/assets   (HF: Supertone/supertonic-3)
  ONNX_DIR          default: $ASSETS_DIR/onnx
  VOICE_STYLES_DIR  default: $ASSETS_DIR/voice_styles
  USE_GPU           "1"/"true" to try CUDAExecutionProvider
  DEFAULT_VOICE     default: M1
"""
from __future__ import annotations

import base64
import io
import os
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import supertonic_helper as sh

# --------------------------------------------------------------------------- #
# Paths & config
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

ASSETS_DIR = Path(os.environ.get("ASSETS_DIR", PROJECT_ROOT / "assets"))
ONNX_DIR = Path(os.environ.get("ONNX_DIR", ASSETS_DIR / "onnx"))
VOICE_STYLES_DIR = Path(os.environ.get("VOICE_STYLES_DIR", ASSETS_DIR / "voice_styles"))
USE_GPU = os.environ.get("USE_GPU", "").lower() in ("1", "true", "yes")
DEFAULT_VOICE = os.environ.get("DEFAULT_VOICE", "M1")

from metrics import SynthMetrics, aggregate, compute_synth_metrics  # noqa: E402


# --------------------------------------------------------------------------- #
# Engine — lazy-loaded ONNX TTS with CPU/GPU provider selection
# --------------------------------------------------------------------------- #
class Engine:
    """Holds the loaded TextToSpeech model + a voice-style cache.

    Loading is lazy so /api/health works even before assets exist, and a single
    lock serializes inference so benchmark timings are not skewed by contention.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tts: Optional[sh.TextToSpeech] = None
        self.provider: Optional[str] = None
        self.load_time_s: Optional[float] = None
        self.load_error: Optional[str] = None
        self._styles: dict = {}

    def _providers(self) -> List[str]:
        if USE_GPU:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def ensure_loaded(self) -> None:
        if self.tts is not None:
            return
        with self._lock:
            if self.tts is not None:
                return
            if not ONNX_DIR.exists():
                raise FileNotFoundError(
                    f"ONNX_DIR not found: {ONNX_DIR}. Download assets first "
                    f"(see scripts/download_assets.sh)."
                )
            t0 = time.perf_counter()
            opts = sh.ort.SessionOptions()
            providers = self._providers()
            cfgs = sh.load_cfgs(str(ONNX_DIR))
            dp, te, ve, vo = sh.load_onnx_all(str(ONNX_DIR), opts, providers)
            text_proc = sh.load_text_processor(str(ONNX_DIR))
            self.tts = sh.TextToSpeech(cfgs, text_proc, dp, te, ve, vo)
            # Report the provider ONNX Runtime actually chose for a session.
            self.provider = dp.get_providers()[0]
            self.load_time_s = round(time.perf_counter() - t0, 3)

    def get_style(self, voice: str) -> sh.Style:
        if voice in self._styles:
            return self._styles[voice]
        path = VOICE_STYLES_DIR / f"{voice}.json"
        if not path.exists():
            raise FileNotFoundError(f"Voice style not found: {path}")
        style = sh.load_voice_style([str(path)])
        self._styles[voice] = style
        return style

    def synthesize(
        self, text: str, lang: str, voice: str, total_step: int, speed: float
    ) -> tuple[np.ndarray, SynthMetrics]:
        self.ensure_loaded()
        assert self.tts is not None
        style = self.get_style(voice)
        with self._lock:
            t0 = time.perf_counter()
            wav, duration = self.tts(text, lang, style, total_step, speed)
            elapsed = time.perf_counter() - t0
        sr = self.tts.sample_rate
        dur = float(duration[0])
        n = min(wav.shape[1], int(sr * dur)) if dur > 0 else wav.shape[1]
        n = max(n, 1)
        audio = wav[0, :n].astype(np.float32)
        metrics = compute_synth_metrics(
            inference_time_s=elapsed,
            audio_duration_s=dur,
            text=text,
            num_samples=int(audio.shape[0]),
            sample_rate=sr,
            total_step=total_step,
            speed=speed,
        )
        return audio, metrics


engine = Engine()


def wav_to_base64(audio: np.ndarray, sample_rate: int) -> str:
    """Encode a float32 mono array as a 16-bit PCM WAV, base64 (no soundfile dep)."""
    import wave

    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class SynthRequest(BaseModel):
    text: str = Field(..., min_length=1)
    lang: str = "en"
    voice: str = DEFAULT_VOICE
    total_step: int = Field(8, ge=1, le=20)
    speed: float = Field(1.05, ge=0.5, le=2.5)


class BenchRequest(SynthRequest):
    n_iter: int = Field(5, ge=1, le=100)
    warmup: int = Field(1, ge=0, le=10)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = FastAPI(title="Supertonic TTS Performance UI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": engine.tts is not None,
        "execution_provider": engine.provider,
        "load_time_s": engine.load_time_s,
        "load_error": engine.load_error,
        "use_gpu_requested": USE_GPU,
        "sample_rate": engine.tts.sample_rate if engine.tts else None,
        "assets_dir": str(ASSETS_DIR),
        "onnx_dir": str(ONNX_DIR),
        "onnx_dir_exists": ONNX_DIR.exists(),
    }


@app.get("/api/voices")
def voices() -> dict:
    styles: List[str] = []
    if VOICE_STYLES_DIR.exists():
        styles = sorted(p.stem for p in VOICE_STYLES_DIR.glob("*.json"))
    return {
        "voices": styles,
        "default_voice": DEFAULT_VOICE if DEFAULT_VOICE in styles else (styles[0] if styles else None),
        "languages": sh.AVAILABLE_LANGS,
        "total_step": {"min": 5, "max": 12, "default": 8},
        "speed": {"min": 0.7, "max": 2.0, "default": 1.05},
    }


def _load_or_503() -> None:
    try:
        engine.ensure_loaded()
    except FileNotFoundError as e:
        engine.load_error = str(e)
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # pragma: no cover - surface model load failures
        engine.load_error = str(e)
        raise HTTPException(status_code=500, detail=f"Model load failed: {e}")


@app.post("/api/synthesize")
def synthesize(req: SynthRequest) -> dict:
    _load_or_503()
    try:
        audio, metrics = engine.synthesize(
            req.text, req.lang, req.voice, req.total_step, req.speed
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")
    return {
        "wav_base64": wav_to_base64(audio, metrics.sample_rate),
        "metrics": metrics.to_dict(),
        "execution_provider": engine.provider,
    }


@app.post("/api/benchmark")
def benchmark(req: BenchRequest) -> dict:
    _load_or_503()
    try:
        # Warmup runs are discarded (first call pays graph/cache costs).
        for _ in range(req.warmup):
            engine.synthesize(req.text, req.lang, req.voice, req.total_step, req.speed)
        samples: List[SynthMetrics] = []
        for _ in range(req.n_iter):
            _, m = engine.synthesize(
                req.text, req.lang, req.voice, req.total_step, req.speed
            )
            samples.append(m)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {e}")
    summary = aggregate(samples)
    summary.update(
        {
            "execution_provider": engine.provider,
            "warmup": req.warmup,
            "config": {
                "lang": req.lang,
                "voice": req.voice,
                "total_step": req.total_step,
                "speed": req.speed,
                "chars": len(req.text),
            },
        }
    )
    return summary


# Static frontend (mounted last so /api/* routes win).
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host=host, port=port)
