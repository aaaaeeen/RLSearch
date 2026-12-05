"""
Versioned run registry for Prepare Data (v3.2).

Layout:
  preprocess_runs/<dataset_id>/
    core4_runs/<run_id>/
    text_runs/<run_id>/
    deid_runs/<run_id>/
    matching_runs/<run_id>/
    enhanced_runs/<run_id>/

Each run directory:
  meta.json
  logs.txt
  artifacts/   (optional; many scripts write artifacts at run root)
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"
_LOCK = threading.RLock()

RUN_TYPE_TEXT = "text_generation"
RUN_TYPE_DEID = "deid_shuffle"
RUN_TYPE_MATCH = "entity_matching"
RUN_TYPE_ENHANCED = "enhanced_pool"
RUN_TYPE_CORE4 = "core4"

RUN_TYPE_DIR = {
    RUN_TYPE_TEXT: "text_runs",
    RUN_TYPE_DEID: "deid_runs",
    RUN_TYPE_MATCH: "matching_runs",
    RUN_TYPE_ENHANCED: "enhanced_runs",
    RUN_TYPE_CORE4: "core4_runs",
}

RUN_ID_PREFIX = {
    RUN_TYPE_TEXT: "textgen_r",
    RUN_TYPE_DEID: "deid_r",
    RUN_TYPE_MATCH: "match_r",
    RUN_TYPE_ENHANCED: "enhanced_r",
    RUN_TYPE_CORE4: "core4_r",
}

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_PARTIAL = "partial"
STATUS_INTERRUPTED = "interrupted"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
STATUS_ARCHIVED = "archived"


def _utc_now() -> str:
    """Local machine time with offset (e.g. +08:00), not UTC-only Zulu."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def newinput_dir() -> Path:
    return _NEWINPUT


def runs_root(dataset_id: str = "ukaudi") -> Path:
    return _NEWINPUT / "preprocess_runs" / (dataset_id or "ukaudi")


def ensure_dataset_dirs(dataset_id: str = "ukaudi") -> Path:
    root = runs_root(dataset_id)
    for folder in RUN_TYPE_DIR.values():
        (root / folder).mkdir(parents=True, exist_ok=True)
    return root


def type_dir(dataset_id: str, run_type: str) -> Path:
    if run_type not in RUN_TYPE_DIR:
        raise ValueError(f"unknown run_type={run_type!r}")
    d = runs_root(dataset_id) / RUN_TYPE_DIR[run_type]
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_dir(dataset_id: str, run_type: str, run_id: str) -> Path:
    return type_dir(dataset_id, run_type) / run_id


def meta_path(rd: Path) -> Path:
    return rd / "meta.json"


def logs_path(rd: Path) -> Path:
    return rd / "logs.txt"


def artifacts_dir(rd: Path) -> Path:
    d = rd / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _next_run_id(dataset_id: str, run_type: str) -> str:
    prefix = RUN_ID_PREFIX[run_type]
    parent = type_dir(dataset_id, run_type)
    max_n = 0
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return f"{prefix}{max_n + 1:03d}"


def default_display_name(run_type: str, params: dict | None = None) -> str:
    p = params or {}
    if run_type == RUN_TYPE_TEXT:
        cov = p.get("coverage")
        try:
            cov_pct = int(round(float(cov) * 100)) if cov is not None else None
        except Exception:
            cov_pct = None
        aspects = p.get("selected_soft_clues") or p.get("soft_aspects") or []
        if isinstance(aspects, str):
            aspects = [a.strip() for a in aspects.split(",") if a.strip()]
        soft = "+".join(list(aspects)[:4]) if aspects else "default"
        dens = p.get("hard_clue_density") or p.get("hard_density") or "medium"
        parts = []
        if cov_pct is not None:
            parts.append(f"cov{cov_pct}")
        parts.append(soft)
        parts.append(str(dens))
        return " · ".join(parts)
    if run_type == RUN_TYPE_DEID:
        return f"deid n{p.get('batch_size') or p.get('n') or '?'} s{p.get('seed') or '?'}"
    if run_type == RUN_TYPE_MATCH:
        return f"match n{p.get('batch_size') or '?'} topk{p.get('llm_topk') or 20}"
    if run_type == RUN_TYPE_ENHANCED:
        return f"enhanced · {p.get('out_tag') or p.get('matching_run_id') or 'pool'}"
    return run_type


def create_run(
    *,
    dataset_id: str,
    run_type: str,
    display_name: str | None = None,
    lineage: dict | None = None,
    params: dict | None = None,
    status: str = STATUS_PENDING,
    run_id: str | None = None,
    extra: dict | None = None,
) -> dict[str, Any]:
    if run_type not in RUN_TYPE_DIR:
        raise ValueError(f"unknown run_type={run_type!r}")
    ensure_dataset_dirs(dataset_id)
    with _LOCK:
        rid = run_id or _next_run_id(dataset_id, run_type)
        rd = run_dir(dataset_id, run_type, rid)
        if rd.exists() and meta_path(rd).is_file():
            raise FileExistsError(f"run already exists: {rid}")
        rd.mkdir(parents=True, exist_ok=True)
        artifacts_dir(rd)
        logs_path(rd).write_text("", encoding="utf-8")
        now = _utc_now()
        meta: dict[str, Any] = {
            "run_id": rid,
            "run_type": run_type,
            "dataset_id": dataset_id or "ukaudi",
            "status": status,
            "display_name": display_name or default_display_name(run_type, params),
            "created_at": now,
            "updated_at": now,
            "lineage": dict(lineage or {}),
            "params": dict(params or {}),
        }
        if extra:
            for k, v in extra.items():
                if k not in meta:
                    meta[k] = v
        _write_meta(rd, meta)
        append_log(rd, f"created run_type={run_type} status={status}")
        return dict(meta)


def _write_meta(rd: Path, meta: dict[str, Any]) -> None:
    meta_path(rd).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def read_meta(rd: Path) -> dict[str, Any] | None:
    mp = meta_path(rd)
    if not mp.is_file():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None


def update_meta(rd: Path, **fields: Any) -> dict[str, Any]:
    with _LOCK:
        meta = read_meta(rd) or {}
        meta.update(fields)
        meta["updated_at"] = _utc_now()
        _write_meta(rd, meta)
        return dict(meta)


def set_status(rd: Path, status: str, *, message: str | None = None, **fields: Any) -> dict[str, Any]:
    payload = {"status": status, **fields}
    meta = update_meta(rd, **payload)
    if message:
        append_log(rd, message)
    else:
        append_log(rd, f"status → {status}")
    return meta


def append_log(rd: Path, line: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    text = f"[{ts}] {line.rstrip()}\n"
    lp = logs_path(rd)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(text)


def read_logs(rd: Path, tail: int = 200) -> list[str]:
    lp = logs_path(rd)
    if not lp.is_file():
        return []
    lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
    if tail <= 0:
        return lines
    return lines[-tail:]


def find_run(
    run_id: str,
    *,
    dataset_id: str | None = None,
    run_type: str | None = None,
) -> Path | None:
    """Locate a run directory by run_id."""
    datasets = [dataset_id] if dataset_id else []
    if not datasets:
        root = _NEWINPUT / "preprocess_runs"
        if root.is_dir():
            datasets = [p.name for p in root.iterdir() if p.is_dir()]
    types = [run_type] if run_type else list(RUN_TYPE_DIR.keys())
    for ds in datasets:
        for rt in types:
            cand = run_dir(ds, rt, run_id)
            if meta_path(cand).is_file():
                return cand
    return None


def is_referenced(run_id: str, *, dataset_id: str | None = None) -> list[str]:
    """Return list of downstream run_ids whose lineage points at this run_id."""
    refs: list[str] = []
    for m in list_runs(dataset_id=dataset_id):
        if m.get("run_id") == run_id:
            continue
        lineage = m.get("lineage") or {}
        if run_id in lineage.values() or run_id in {
            lineage.get("text_run_id"),
            lineage.get("deid_shuffle_run_id"),
            lineage.get("matching_run_id"),
            lineage.get("enhanced_pool_id"),
            lineage.get("core4_config_id"),
        }:
            refs.append(m.get("run_id") or "?")
        params = m.get("params") or {}
        if run_id in {
            params.get("text_run_id"),
            params.get("deid_shuffle_run_id"),
            params.get("matching_run_id"),
        }:
            if (m.get("run_id") or "?") not in refs:
                refs.append(m.get("run_id") or "?")
    return refs


def delete_run(
    run_id: str,
    *,
    dataset_id: str | None = None,
    run_type: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Delete a run directory. Blocks if referenced unless force=True."""
    import shutil

    rd = find_run(run_id, dataset_id=dataset_id, run_type=run_type)
    if rd is None:
        raise FileNotFoundError(f"run not found: {run_id}")
    meta = read_meta(rd) or {}
    status = meta.get("status")
    if status == STATUS_RUNNING and not force:
        raise RuntimeError("cannot delete a running run; cancel it first")
    refs = is_referenced(run_id, dataset_id=dataset_id or meta.get("dataset_id"))
    if refs and not force:
        raise RuntimeError(
            "run is referenced by downstream runs: "
            + ", ".join(refs)
            + ". Archive is recommended, or delete with force."
        )
    with _LOCK:
        shutil.rmtree(rd)
    return {"deleted": run_id, "referenced_by": refs, "forced": force}


def list_runs(
    *,
    dataset_id: str | None = None,
    run_type: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    ensure_dataset_dirs(dataset_id or "ukaudi")
    datasets = [dataset_id] if dataset_id else []
    if not datasets:
        root = _NEWINPUT / "preprocess_runs"
        if root.is_dir():
            datasets = sorted(p.name for p in root.iterdir() if p.is_dir())
        else:
            datasets = ["ukaudi"]

    types = [run_type] if run_type else list(RUN_TYPE_DIR.keys())
    out: list[dict[str, Any]] = []
    for ds in datasets:
        for rt in types:
            parent = type_dir(ds, rt)
            if not parent.is_dir():
                continue
            for child in parent.iterdir():
                if not child.is_dir():
                    continue
                meta = read_meta(child)
                if not meta:
                    continue
                if status and meta.get("status") != status:
                    continue
                meta["_path"] = str(child.relative_to(_NEWINPUT)).replace("\\", "/")
                out.append(meta)
    out.sort(key=lambda m: m.get("created_at") or m.get("updated_at") or "", reverse=True)
    return out


def text_checkpoint_info(rd: Path | None) -> dict[str, Any]:
    """Lightweight checkpoint stats without importing the generator."""
    empty = {
        "checkpoint_done": 0,
        "checkpoint_total": None,
        "resumable": False,
        "checkpoint_path": None,
    }
    if rd is None:
        return empty
    jsonl = Path(rd) / "text_pool.checkpoint.jsonl"
    meta_file = Path(rd) / "text_pool.checkpoint_meta.json"
    done = 0
    total = None
    if meta_file.is_file():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            done = int(data.get("done") or 0)
            if data.get("total") is not None:
                total = int(data["total"])
        except Exception:
            done = 0
            total = None
    if jsonl.is_file() and done <= 0:
        try:
            n = 0
            with jsonl.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.strip():
                        n += 1
            done = n
        except Exception:
            pass
    resumable = jsonl.is_file() and done > 0
    return {
        "checkpoint_done": done,
        "checkpoint_total": total,
        "resumable": resumable,
        "checkpoint_path": "text_pool.checkpoint.jsonl" if jsonl.is_file() else None,
    }


def summarize_text_run(meta: dict[str, Any], rd: Path | None = None) -> dict[str, Any]:
    """Flatten text-run fields for UI tables."""
    params = meta.get("params") or {}
    gen = {}
    ckpt = text_checkpoint_info(rd)
    if rd is not None:
        gen_path = rd / "generation_meta.json"
        if gen_path.is_file():
            try:
                gen = json.loads(gen_path.read_text(encoding="utf-8"))
            except Exception:
                gen = {}
    soft = (
        gen.get("focus_soft_clues")
        or gen.get("selected_soft_clues")
        or params.get("focus_soft_clues")
        or params.get("selected_soft_clues")
        or params.get("soft_aspects")
        or []
    )
    if isinstance(soft, str):
        soft = [s.strip() for s in soft.split(",") if s.strip()]
    coverage = gen.get("coverage", params.get("coverage"))
    text_count = gen.get("text_count") or meta.get("text_count")
    if text_count is None and ckpt.get("checkpoint_done"):
        text_count = ckpt["checkpoint_done"]
    focus_ratio = gen.get("focus_ratio", params.get("focus_ratio"))
    row = {
        "run_id": meta.get("run_id"),
        "run_type": meta.get("run_type"),
        "dataset_id": meta.get("dataset_id"),
        "status": meta.get("status"),
        "display_name": meta.get("display_name"),
        "coverage": coverage,
        "selected_soft_clues": soft,
        "focus_soft_clues": soft,
        "soft_clues_per_text": gen.get("soft_clues_per_text")
        or params.get("soft_clues_per_text")
        or params.get("soft_per_text"),
        "focus_ratio": focus_ratio,
        "hard_density": gen.get("hard_clue_density")
        or params.get("hard_clue_density")
        or params.get("hard_density"),
        "seed": gen.get("seed", params.get("seed")),
        "text_count": text_count,
        "actual_sampled_soft_clue_distribution": gen.get(
            "actual_sampled_soft_clue_distribution"
        ),
        "profile_hash": gen.get("profile_hash") or params.get("profile_hash") or "",
        "generation_mode": gen.get("generation_mode")
        or params.get("generation_mode")
        or "",
        "generation_status": gen.get("generation_status") or meta.get("generation_status"),
        "extraction_status": gen.get("extraction_status") or meta.get("extraction_status"),
        "checkpoint_done": ckpt.get("checkpoint_done") or 0,
        "checkpoint_total": ckpt.get("checkpoint_total"),
        "resumable": bool(ckpt.get("resumable")),
        "created_at": meta.get("created_at"),
        "updated_at": meta.get("updated_at"),
        "lineage": meta.get("lineage") or {},
        "path": meta.get("_path"),
    }
    return row


def public_run_row(meta: dict[str, Any]) -> dict[str, Any]:
    """Generic list row for selection tables."""
    params = meta.get("params") or {}
    return {
        "run_id": meta.get("run_id"),
        "run_type": meta.get("run_type"),
        "dataset_id": meta.get("dataset_id"),
        "status": meta.get("status"),
        "display_name": meta.get("display_name"),
        "created_at": meta.get("created_at"),
        "updated_at": meta.get("updated_at"),
        "lineage": meta.get("lineage") or {},
        "params": params,
        "batch_size": params.get("batch_size") or meta.get("batch_size"),
        "seed": params.get("seed") or meta.get("seed"),
        "path": meta.get("_path"),
        "text_run_id": (meta.get("lineage") or {}).get("text_run_id"),
        "deid_shuffle_run_id": (meta.get("lineage") or {}).get("deid_shuffle_run_id"),
        "matching_run_id": (meta.get("lineage") or {}).get("matching_run_id"),
    }
