"""Pre-run estimate for Step 3 text generation: text count + wall-clock time.

Calibrated from past text-run logs (``LLM text progress: done / total`` lines
with ``[HH:MM:SS]`` stamps). Per-text cost is normalized by a clue-load factor
so runs with different soft/hard settings can share one baseline.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"
_RUNS_ROOT = _NEWINPUT / "preprocess_runs"

_PROGRESS_RE = re.compile(
    r"^\[(\d{2}):(\d{2}):(\d{2})\]\s+LLM text progress:\s*(\d+)\s*/\s*(\d+)"
)

# Average soft clues per text for each UI option.
_SOFT_AVG = {"1-2": 1.5, "1-4": 2.5, "2-4": 3.0, "2-3": 2.5, "1-3": 2.0}
# Average additional hard clues per text (midpoints of HARD_DENSITY_EXPECTED).
_HARD_AVG = {"low": 1.5, "medium": 2.5, "high": 3.5}
# Fixed per-call cost (prompt + latency) expressed in "clue units".
_BASE_UNITS = 3.0
_DEFAULT_WORKERS = 6
# Fallback when no history: observed ~0.59 s/text at 6 workers, 1-4 / medium.
_DEFAULT_SEC_PER_TEXT = 0.6
_EXTRACT_SEC_PER_TEXT = 0.004
_FIXED_OVERHEAD_SEC = 40.0
_MIN_TEXTS_FOR_CALIBRATION = 50


def _soft_avg(spec: str | None) -> float:
    key = str(spec or "1-4").strip().replace("–", "-").replace(" ", "")
    if key in _SOFT_AVG:
        return _SOFT_AVG[key]
    try:
        lo, hi = (int(x) for x in key.split("-", 1))
        return (lo + hi) / 2.0
    except Exception:
        return _SOFT_AVG["1-4"]


def clue_load_factor(soft_per_text: str | None, hard_density: str | None) -> float:
    """Relative per-text cost vs the reference config (1-4 soft, medium hard)."""
    hard = _HARD_AVG.get(str(hard_density or "medium").lower(), _HARD_AVG["medium"])
    units = _BASE_UNITS + 1.0 + _soft_avg(soft_per_text) + hard
    ref = _BASE_UNITS + 1.0 + _SOFT_AVG["1-4"] + _HARD_AVG["medium"]
    return units / ref


def _parse_log_throughput(log_path: Path) -> tuple[int, float] | None:
    """Return (texts_done, elapsed_seconds) from progress lines, or None."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return None
    first_sec = None
    last_sec = None
    last_done = 0
    day_offset = 0
    prev_raw = None
    for line in lines:
        m = _PROGRESS_RE.match(line)
        if not m:
            continue
        h, mi, s, done, _total = (int(x) for x in m.groups())
        raw = h * 3600 + mi * 60 + s
        if prev_raw is not None and raw + 6 * 3600 < prev_raw:
            day_offset += 86400
        prev_raw = raw
        abs_sec = raw + day_offset
        if first_sec is None:
            first_sec = abs_sec
        if done >= last_done:
            last_done = done
            last_sec = abs_sec
    if first_sec is None or last_sec is None or last_done < _MIN_TEXTS_FOR_CALIBRATION:
        return None
    elapsed = last_sec - first_sec
    if elapsed <= 0:
        return None
    return last_done, float(elapsed)


def _run_params(rd: Path) -> dict[str, Any]:
    try:
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    return meta.get("params") or {}


def historical_calibration() -> dict[str, Any]:
    """Reference seconds/text (normalized to 1-4 / medium / 6 workers)."""
    samples: list[dict[str, Any]] = []
    if _RUNS_ROOT.is_dir():
        for log_path in _RUNS_ROOT.glob("*/text_runs/*/logs.txt"):
            parsed = _parse_log_throughput(log_path)
            if not parsed:
                continue
            done, elapsed = parsed
            params = _run_params(log_path.parent)
            factor = clue_load_factor(
                params.get("soft_per_text") or params.get("soft_clues_per_text"),
                params.get("hard_density") or params.get("hard_clue_density"),
            )
            workers = int(params.get("max_workers") or _DEFAULT_WORKERS)
            sec_per_text = elapsed / done
            ref = sec_per_text / factor * (workers / _DEFAULT_WORKERS)
            samples.append(
                {
                    "run": f"{log_path.parent.parent.parent.name}/{log_path.parent.name}",
                    "texts": done,
                    "elapsed_sec": round(elapsed, 1),
                    "sec_per_text": round(sec_per_text, 4),
                    "ref_sec_per_text": round(ref, 4),
                }
            )
    if not samples:
        return {
            "source": "default",
            "ref_sec_per_text": _DEFAULT_SEC_PER_TEXT,
            "runs_used": 0,
            "samples": [],
        }
    # Text-count-weighted mean: long runs reflect steady-state throughput.
    total = sum(s["texts"] for s in samples)
    ref = sum(s["ref_sec_per_text"] * s["texts"] for s in samples) / total
    return {
        "source": "history",
        "ref_sec_per_text": round(ref, 4),
        "runs_used": len(samples),
        "samples": samples,
    }


def _pool_size(dataset_id: str) -> int | None:
    rd = _RUNS_ROOT / dataset_id
    report = rd / "core_cleaning_report.json"
    if report.is_file():
        try:
            n = json.loads(report.read_text(encoding="utf-8")).get(
                "valid_after_core_cleaning"
            )
            if n is not None:
                return int(n)
        except Exception:
            pass
    pool = rd / "core_cleaned_structured_pool.csv"
    if pool.is_file():
        with pool.open("rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    return None


def estimate_text_generation(
    dataset_id: str,
    *,
    coverage: float,
    soft_per_text: str | None = "1-4",
    hard_density: str | None = "medium",
    max_workers: int = _DEFAULT_WORKERS,
) -> dict[str, Any]:
    pool = _pool_size(dataset_id)
    cov = max(0.0, min(1.0, float(coverage)))
    # Same rounding as generate_entity_text.run (round(n * coverage)).
    expected = int(round(pool * cov)) if pool is not None else None
    calib = historical_calibration()
    factor = clue_load_factor(soft_per_text, hard_density)
    workers = max(1, int(max_workers or _DEFAULT_WORKERS))
    sec_per_text = calib["ref_sec_per_text"] * factor * (_DEFAULT_WORKERS / workers)
    est_seconds = None
    if expected is not None:
        est_seconds = (
            expected * sec_per_text
            + expected * _EXTRACT_SEC_PER_TEXT
            + _FIXED_OVERHEAD_SEC
        )
    return {
        "dataset_id": dataset_id,
        "pool_size": pool,
        "coverage": cov,
        "expected_texts": expected,
        "soft_per_text": soft_per_text,
        "hard_density": hard_density,
        "max_workers": workers,
        "clue_load_factor": round(factor, 4),
        "sec_per_text": round(sec_per_text, 4),
        "est_seconds": round(est_seconds, 1) if est_seconds is not None else None,
        "est_minutes": round(est_seconds / 60.0, 1) if est_seconds is not None else None,
        "calibration": {
            "source": calib["source"],
            "runs_used": calib["runs_used"],
            "ref_sec_per_text": calib["ref_sec_per_text"],
        },
    }
