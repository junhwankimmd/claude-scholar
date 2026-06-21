"""Performance metrics for Supertonic TTS synthesis.

Central place for the numbers the UI cares about:
- inference latency (wall time of a synthesis call)
- audio duration produced
- RTF (real-time factor) = inference_time / audio_duration  (lower is better)
- speedup (xRT)        = audio_duration / inference_time     (>1 is faster than real time)
- chars/sec throughput
and aggregation (mean / p50 / p95 / min / max / std) for benchmark runs.
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import List


@dataclass
class SynthMetrics:
    """Metrics for a single synthesis call."""

    inference_time_s: float
    audio_duration_s: float
    rtf: float            # inference_time / audio_duration (lower = faster)
    speedup_xrt: float    # audio_duration / inference_time (higher = faster)
    chars: int
    chars_per_sec: float
    num_samples: int
    sample_rate: int
    total_step: int
    speed: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_synth_metrics(
    inference_time_s: float,
    audio_duration_s: float,
    text: str,
    num_samples: int,
    sample_rate: int,
    total_step: int,
    speed: float,
) -> SynthMetrics:
    chars = len(text)
    # Guard against divide-by-zero on degenerate outputs.
    safe_audio = audio_duration_s if audio_duration_s > 1e-9 else 1e-9
    safe_infer = inference_time_s if inference_time_s > 1e-9 else 1e-9
    return SynthMetrics(
        inference_time_s=round(inference_time_s, 4),
        audio_duration_s=round(audio_duration_s, 4),
        rtf=round(inference_time_s / safe_audio, 4),
        speedup_xrt=round(audio_duration_s / safe_infer, 3),
        chars=chars,
        chars_per_sec=round(chars / safe_infer, 2),
        num_samples=num_samples,
        sample_rate=sample_rate,
        total_step=total_step,
        speed=speed,
    )


def _percentile(values: List[float], pct: float) -> float:
    """Nearest-rank percentile; robust for small N (benchmark sizes)."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def aggregate(samples: List[SynthMetrics]) -> dict:
    """Aggregate per-call metrics into benchmark summary stats."""
    if not samples:
        return {}
    infer = [m.inference_time_s for m in samples]
    rtf = [m.rtf for m in samples]
    xrt = [m.speedup_xrt for m in samples]
    total_audio = sum(m.audio_duration_s for m in samples)
    total_wall = sum(m.inference_time_s for m in samples)

    def stats(vals: List[float]) -> dict:
        return {
            "mean": round(statistics.fmean(vals), 4),
            "p50": round(_percentile(vals, 50), 4),
            "p95": round(_percentile(vals, 95), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
        }

    return {
        "n": len(samples),
        "latency_s": stats(infer),
        "rtf": stats(rtf),
        "speedup_xrt": stats(xrt),
        "total_audio_s": round(total_audio, 3),
        "total_wall_s": round(total_wall, 3),
        # audio seconds produced per wall-clock second across the whole run
        "aggregate_speedup_xrt": round(total_audio / total_wall, 3) if total_wall > 1e-9 else 0.0,
        "runs": [m.to_dict() for m in samples],
    }
