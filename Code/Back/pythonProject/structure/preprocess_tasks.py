"""
In-process task registry for Prepare Data long-running jobs.

Tasks persist metadata under input/newInput/preprocess_tasks/ and append logs
to per-task log files. Lifetime is independent of browser sessions.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"
_TASK_ROOT = _NEWINPUT / "preprocess_tasks"
_LOCK = threading.RLock()
_TASKS: dict[str, dict[str, Any]] = {}
_WORKERS: dict[str, threading.Thread] = {}
_PROCS: dict[str, Any] = {}  # task_id → subprocess.Popen

KIND_TEXT = "text_generation"
KIND_TEXT_EXTRACT = "text_generation_and_extraction"
KIND_DEID = "deid_shuffle"
KIND_MATCH = "entity_matching"
KIND_ENRICH = "build_enhanced_pool"
VALID_KINDS = {KIND_TEXT, KIND_TEXT_EXTRACT, KIND_DEID, KIND_MATCH, KIND_ENRICH}

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"


def _utc_now() -> str:
    """Local machine time with offset (e.g. +08:00), not UTC-only Zulu."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _ensure_dirs() -> None:
    _TASK_ROOT.mkdir(parents=True, exist_ok=True)


def _task_dir(task_id: str) -> Path:
    return _TASK_ROOT / task_id


def _meta_path(task_id: str) -> Path:
    return _task_dir(task_id) / "meta.json"


def _log_path(task_id: str) -> Path:
    return _task_dir(task_id) / "task.log"


def _write_meta(task: dict[str, Any]) -> None:
    path = _meta_path(task["task_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")


def append_log(task_id: str, line: str, *, set_message: bool = True) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    raw = (line or "").replace("\x00", "").replace("\ufeff", "").rstrip()
    if not raw.strip():
        return
    text = f"[{ts}] {raw}\n"
    with _LOCK:
        lp = _log_path(task_id)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as f:
            f.write(text)
        task = _TASKS.get(task_id)
        if task is not None:
            # Never surface raw python.exe / long argv as the UI message.
            low = raw.lower()
            looks_like_cmd = (
                "python.exe" in low
                or (".py" in low and " --" in raw)
                or (len(raw) > 160 and ("--out" in raw or "--coverage" in raw))
            )
            looks_like_wsl_noise = "wsl/service/" in low or raw.startswith("wsl:")
            if set_message and not looks_like_cmd and not looks_like_wsl_noise:
                task["message"] = raw[:240]
            task["updated_at"] = _utc_now()


def update_progress(
    task_id: str,
    *,
    current: int | None = None,
    total: int | None = None,
    stage: str | None = None,
    message: str | None = None,
) -> None:
    with _LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            return
        prog = task.setdefault("progress", {})
        if current is not None:
            prog["current"] = int(current)
        if total is not None:
            prog["total"] = int(total)
        if stage is not None:
            prog["stage"] = stage
        if message is not None:
            task["message"] = message
            append_log(task_id, message)
        task["updated_at"] = _utc_now()
        _write_meta(task)


def set_status(
    task_id: str,
    status: str,
    *,
    error: str | None = None,
    output_dir: str | None = None,
    artifacts: list | None = None,
    **extra,
) -> None:
    with _LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            return
        # User cancel wins: do not let a finishing worker overwrite cancelled.
        if task.get("status") == STATUS_CANCELLED and status != STATUS_CANCELLED:
            append_log(task_id, f"ignore status → {status} (already cancelled by user)")
            return
        task["status"] = status
        task["updated_at"] = _utc_now()
        if status in (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED):
            task["finished_at"] = _utc_now()
        if error is not None:
            task["error"] = error
        if output_dir is not None:
            task["output_dir"] = output_dir
        if artifacts is not None:
            task["artifacts"] = artifacts
        for k, v in (extra or {}).items():
            if v is not None:
                task[k] = v
        _write_meta(task)
        append_log(task_id, f"status → {status}" + (f" ({error})" if error else ""))


def patch_task_fields(task_id: str, **fields: Any) -> None:
    with _LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            return
        for k, v in fields.items():
            if v is not None:
                task[k] = v
        task["updated_at"] = _utc_now()
        _write_meta(task)


def is_cancelled(task_id: str) -> bool:
    with _LOCK:
        task = _TASKS.get(task_id)
        return bool(task and task.get("status") == STATUS_CANCELLED)


def register_proc(task_id: str, proc: Any) -> None:
    with _LOCK:
        _PROCS[task_id] = proc


def unregister_proc(task_id: str) -> None:
    with _LOCK:
        _PROCS.pop(task_id, None)


def cancel_task(task_id: str, reason: str = "cancelled by user") -> dict:
    """Mark task cancelled and best-effort kill its subprocess."""
    with _LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            raise KeyError(task_id)
        st = task.get("status")
        if st not in (STATUS_PENDING, STATUS_RUNNING):
            raise ValueError(f"only pending/running tasks can be cancelled (got {st})")
        proc = _PROCS.pop(task_id, None)
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
    set_status(task_id, STATUS_CANCELLED, error=reason)
    return get_task(task_id) or {}


def create_task(kind: str, params: dict | None = None, dataset_id: str = "ukaudi") -> dict:
    if kind not in VALID_KINDS:
        raise ValueError(f"Unknown kind={kind!r}; expected one of {sorted(VALID_KINDS)}")
    _ensure_dirs()
    task_id = uuid.uuid4().hex[:12]
    task = {
        "task_id": task_id,
        "kind": kind,
        "dataset_id": dataset_id or "ukaudi",
        "params": dict(params or {}),
        "status": STATUS_PENDING,
        "progress": {"current": 0, "total": 0, "stage": "queued"},
        "message": "queued",
        "started_at": None,
        "finished_at": None,
        "updated_at": _utc_now(),
        "output_dir": None,
        "log_path": str(_log_path(task_id)),
        "error": None,
        "artifacts": [],
    }
    with _LOCK:
        _TASKS[task_id] = task
        _write_meta(task)
    append_log(task_id, f"created kind={kind}")
    return dict(task)


def get_task(task_id: str) -> dict | None:
    with _LOCK:
        t = _TASKS.get(task_id)
        return dict(t) if t else None


def list_tasks() -> list[dict]:
    with _LOCK:
        items = [dict(t) for t in _TASKS.values()]
    items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return items


def read_logs(task_id: str, tail: int = 200) -> list[str]:
    path = _log_path(task_id)
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if tail <= 0:
        return lines
    return lines[-tail:]


def load_persisted_tasks() -> int:
    """Load meta.json files from disk into memory (survives process restart listing)."""
    _ensure_dirs()
    n = 0
    with _LOCK:
        for meta in _TASK_ROOT.glob("*/meta.json"):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                tid = data.get("task_id") or meta.parent.name
                data["task_id"] = tid
                # Interrupted runs are marked failed on reload
                if data.get("status") == STATUS_RUNNING:
                    data["status"] = STATUS_FAILED
                    data["error"] = data.get("error") or "interrupted by server restart"
                    data["finished_at"] = data.get("finished_at") or _utc_now()
                _TASKS[tid] = data
                n += 1
            except Exception:
                continue
    return n


def start_worker(task_id: str, fn: Callable[[str], None]) -> None:
    def _run():
        with _LOCK:
            task = _TASKS.get(task_id)
            if task is None:
                return
            task["status"] = STATUS_RUNNING
            task["started_at"] = _utc_now()
            task["updated_at"] = _utc_now()
            _write_meta(task)
        append_log(task_id, "worker started")
        try:
            fn(task_id)
            with _LOCK:
                task = _TASKS.get(task_id)
                if task and task.get("status") == STATUS_RUNNING:
                    set_status(task_id, STATUS_COMPLETED)
        except Exception as e:
            if is_cancelled(task_id) or "cancelled by user" in str(e).lower():
                set_status(task_id, STATUS_CANCELLED, error="cancelled by user")
            else:
                set_status(task_id, STATUS_FAILED, error=str(e))
        finally:
            unregister_proc(task_id)

    th = threading.Thread(target=_run, name=f"preprocess-{task_id}", daemon=True)
    with _LOCK:
        _WORKERS[task_id] = th
    th.start()


def newinput_dir() -> Path:
    return _NEWINPUT
