"""
Data-version binding across Prepare Data Steps 2–6.

Core pool records which Working Dataset (user uploads) or raw CSV (built-in)
it was built from. Every downstream run stamps the Core pool hash it consumed,
so a run built from older data is reported stale instead of being reused.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from structure import run_registry as rr

_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"
_LOCK = threading.RLock()
_FILE_HASH_CACHE: dict[str, tuple[tuple, str]] = {}
_WORKING_HASH_CACHE: dict[str, tuple[tuple, str]] = {}

BUILTIN_DATASETS = {"ukaudi"}


def pool_path(dataset_id: str) -> Path:
    return _NEWINPUT / "preprocess_runs" / dataset_id / "core_cleaned_structured_pool.csv"


def core4_config_path(dataset_id: str) -> Path:
    return _NEWINPUT / "preprocess_runs" / dataset_id / "core4_config.json"


def is_user_upload(dataset_id: str) -> bool:
    if dataset_id in BUILTIN_DATASETS:
        return False
    try:
        from structure.dataset_upload import load_dataset_profile

        profile = load_dataset_profile(dataset_id) or {}
    except Exception:
        return False
    return profile.get("source_type") == "user_upload"


def _stat_key(path: Path) -> tuple:
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(path), None, None)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    key = _stat_key(path)
    with _LOCK:
        hit = _FILE_HASH_CACHE.get(str(path))
        if hit and hit[0] == key:
            return hit[1]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _LOCK:
        _FILE_HASH_CACHE[str(path)] = (key, digest)
    return digest


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _working_inputs(dataset_id: str) -> list[Path]:
    from structure.dataset_upload import resolve_raw_csv_path, user_datasets_root

    root = user_datasets_root() / dataset_id
    paths = [root / "meta.json"]
    raw = resolve_raw_csv_path(dataset_id)
    if raw is not None:
        paths.append(raw)
    typed = root / "typed"
    if typed.is_dir():
        paths.extend(sorted(typed.glob("*.json")))
    return paths


def working_dataset_hash(dataset_id: str) -> str | None:
    """Content hash of the confirmed Working Dataset (user uploads) or raw CSV (built-in)."""
    if not is_user_upload(dataset_id):
        try:
            import sys

            if str(_NEWINPUT) not in sys.path:
                sys.path.insert(0, str(_NEWINPUT))
            from core_cleaning import raw_csv_path  # type: ignore

            return file_sha256(raw_csv_path(dataset_id))
        except Exception:
            return None
    key = tuple(_stat_key(p) for p in _working_inputs(dataset_id))
    with _LOCK:
        hit = _WORKING_HASH_CACHE.get(dataset_id)
        if hit and hit[0] == key:
            return hit[1]
    from structure.dataset_upload import load_working_dataframe

    df = load_working_dataframe(dataset_id)
    if df is None:
        return None
    digest = bytes_sha256(df.to_csv(index=False).encode("utf-8"))
    with _LOCK:
        _WORKING_HASH_CACHE[dataset_id] = (key, digest)
    return digest


def read_core4_config(dataset_id: str) -> dict:
    p = core4_config_path(dataset_id)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def core4_state(dataset_id: str) -> dict[str, Any]:
    """Current Core pool hash and whether it still matches the Working Dataset."""
    cfg = read_core4_config(dataset_id)
    pool = pool_path(dataset_id)
    pool_hash = file_sha256(pool)
    recorded_working = cfg.get("working_dataset_hash")
    current_working = working_dataset_hash(dataset_id)
    reason = None
    if pool_hash is None:
        reason = "Core pool missing — run Step 2 (Core Cleaning)."
    elif is_user_upload(dataset_id) and cfg.get("input_source") != "working_dataset":
        reason = (
            "Core pool was built from the raw CSV, not the confirmed Working Dataset — "
            "re-run Step 2 (Core Cleaning)."
        )
    elif recorded_working and current_working and recorded_working != current_working:
        reason = "Working Dataset changed after Core — re-run Step 2 (Core Cleaning)."
    return {
        "dataset_id": dataset_id,
        "core4_pool_hash": pool_hash,
        "working_dataset_hash": current_working,
        "pool_working_dataset_hash": recorded_working,
        "input_source": cfg.get("input_source"),
        "pool_stale": reason is not None,
        "stale_reason": reason,
    }


def require_fresh_pool(dataset_id: str) -> dict[str, Any]:
    st = core4_state(dataset_id)
    if st["pool_stale"]:
        raise RuntimeError(st["stale_reason"])
    return st


def lineage_stamp(dataset_id: str) -> dict[str, Any]:
    st = require_fresh_pool(dataset_id)
    return {
        "core4_pool_hash": st["core4_pool_hash"],
        "working_dataset_hash": st["pool_working_dataset_hash"] or st["working_dataset_hash"],
    }


def _parse_time(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s)).timestamp()
    except Exception:
        return None


_UPSTREAM = {
    rr.RUN_TYPE_DEID: ("text_run_id", rr.RUN_TYPE_TEXT),
    rr.RUN_TYPE_MATCH: ("deid_shuffle_run_id", rr.RUN_TYPE_DEID),
    rr.RUN_TYPE_ENHANCED: ("matching_run_id", rr.RUN_TYPE_MATCH),
}


def run_validity(meta: dict, *, state: dict | None = None, _depth: int = 0) -> tuple[bool, str | None]:
    """(valid, reason). Valid = built from the current Core pool through a valid upstream chain."""
    dataset_id = meta.get("dataset_id") or "ukaudi"
    run_type = meta.get("run_type")
    if run_type not in (rr.RUN_TYPE_TEXT, *_UPSTREAM.keys()):
        return True, None
    st = state or core4_state(dataset_id)
    if st["pool_stale"]:
        return False, st["stale_reason"]
    lineage = meta.get("lineage") or {}

    if run_type in _UPSTREAM and _depth < 4:
        key, up_type = _UPSTREAM[run_type]
        up_id = lineage.get(key) or meta.get(key)
        if not up_id:
            return False, f"No upstream {key} recorded — cannot verify input data."
        urd = rr.find_run(up_id, dataset_id=dataset_id, run_type=up_type)
        umeta = rr.read_meta(urd) if urd is not None else None
        if not umeta:
            return False, f"Upstream {up_id} not found."
        ok, why = run_validity(umeta, state=st, _depth=_depth + 1)
        if not ok:
            return False, f"Upstream {up_id} is stale: {why}"

    bound = lineage.get("core4_pool_hash")
    if bound:
        if bound != st["core4_pool_hash"]:
            return False, "Built from an older Core pool — re-run with the current data."
        return True, None
    # Legacy run (no hash). Accept only if the current pool file predates it, then pin it.
    created = _parse_time(meta.get("created_at"))
    pool = pool_path(dataset_id)
    try:
        pool_mtime = pool.stat().st_mtime
    except OSError:
        return False, "Core pool missing."
    if created is None or pool_mtime > created:
        return False, "Legacy run created before the current Core pool."
    rd = rr.find_run(meta["run_id"], dataset_id=dataset_id, run_type=run_type)
    if rd is not None:
        lin = dict(lineage)
        lin["core4_pool_hash"] = st["core4_pool_hash"]
        lin.setdefault("lineage_backfilled", True)
        rr.update_meta(rd, lineage=lin)
    return True, None


def require_valid_run(meta: dict, label: str) -> None:
    ok, why = run_validity(meta)
    if not ok:
        raise RuntimeError(f"{label} {meta.get('run_id')} cannot be used: {why}")


def annotate_row(row: dict, meta: dict, *, state: dict | None = None) -> dict:
    """List-row view: completed-but-stale runs show status 'stale' (disk meta unchanged)."""
    if meta.get("status") != rr.STATUS_COMPLETED:
        return row
    ok, why = run_validity(meta, state=state)
    if ok:
        row["data_stale"] = False
        return row
    row["data_stale"] = True
    row["stale_reason"] = why
    row["stored_status"] = row.get("status")
    row["status"] = "stale"
    return row
