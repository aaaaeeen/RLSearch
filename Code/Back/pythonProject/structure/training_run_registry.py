"""
Training run registry (model_run_id).

Layout:
  input/newInput/training_runs/
    train_r001/
      meta.json
      logs.txt
      artifacts/

Inference selects completed model runs and restores config_id + checkpoint + hyperparams.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from ea_shared import model_basename_high, model_basename_low
from structure.dataset_config import model_dataset_token

_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.RLock()

RUN_PREFIX = "train_r"

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"


def _utc_now() -> str:
    """Local machine time with offset (e.g. +08:00), not UTC-only Zulu."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def training_runs_root() -> Path:
    d = _NEWINPUT / "training_runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_dir(model_run_id: str) -> Path:
    return training_runs_root() / model_run_id


def meta_path(rd: Path) -> Path:
    return rd / "meta.json"


def logs_path(rd: Path) -> Path:
    return rd / "logs.txt"


def artifacts_dir(rd: Path) -> Path:
    d = rd / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _next_run_id() -> str:
    parent = training_runs_root()
    max_n = 0
    pat = re.compile(rf"^{re.escape(RUN_PREFIX)}(\d+)$")
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return f"{RUN_PREFIX}{max_n + 1:03d}"


def _write_meta(rd: Path, meta: dict[str, Any]) -> None:
    meta_path(rd).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read_meta(model_run_id: str | Path) -> dict[str, Any] | None:
    rd = run_dir(str(model_run_id)) if not isinstance(model_run_id, Path) else model_run_id
    mp = meta_path(rd)
    if not mp.is_file():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None


def append_log(rd: Path, line: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    text = f"[{ts}] {line.rstrip()}\n"
    lp = logs_path(rd)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(text)


def update_meta(model_run_id: str, **fields: Any) -> dict[str, Any]:
    with _LOCK:
        rd = run_dir(model_run_id)
        meta = read_meta(rd) or {"model_run_id": model_run_id}
        meta.update(fields)
        meta["updated_at"] = _utc_now()
        _write_meta(rd, meta)
        return dict(meta)


def set_status(
    model_run_id: str,
    status: str,
    *,
    message: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    payload = {"status": status, **fields}
    if status == STATUS_COMPLETED and "completed_at" not in fields:
        payload["completed_at"] = _utc_now()
    meta = update_meta(model_run_id, **payload)
    rd = run_dir(model_run_id)
    append_log(rd, message or f"status → {status}")
    return meta


def expected_checkpoint_rel(
    *,
    config_id: str,
    algorithm: str,
    epsilon: float,
    epochs: int,
    action_space: int,
) -> str:
    token = model_dataset_token(config_id)
    if str(algorithm).upper() == "EA":
        bn = model_basename_low(token, epsilon, epochs, action_space)
        return f"models/low_model/{bn}"
    bn = model_basename_high(token, epsilon, epochs, action_space)
    return f"models/high_model/{bn}"


def _algorithm_input_config(meta: dict[str, Any]) -> dict[str, Any] | None:
    rel = meta.get("algorithm_input_path") or (
        f"algorithm_input/{meta['config_id']}" if meta.get("config_id") else None
    )
    if not rel:
        return None
    cfg = _NEWINPUT / str(rel) / "config.json"
    if not cfg.is_file():
        return None
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _hydrate_filters(meta: dict[str, Any]) -> dict[str, Any]:
    """Fill filter_attrs / filter_values for older metas that omitted them."""
    row = dict(meta)
    fa = [str(a).strip() for a in (row.get("filter_attrs") or []) if str(a).strip()]
    fv = row.get("filter_values")
    if not isinstance(fv, dict):
        fv = {}
    if not fa:
        fa = [k for k, v in fv.items() if isinstance(v, list) and v]
    if not fa and not fv:
        cfg = _algorithm_input_config(row)
        if cfg:
            raw = cfg.get("filter_values")
            fv = dict(raw) if isinstance(raw, dict) else {}
            fa = [k for k, v in fv.items() if isinstance(v, list) and v]
            if not fa:
                nf = cfg.get("nominal_filter")
                names = (nf or {}).get("filters") if isinstance(nf, dict) else []
                if isinstance(names, list):
                    fa = [str(a).strip() for a in names if str(a).strip()]
    row["filter_attrs"] = fa
    row["filter_values"] = fv
    return row


def resolve_checkpoint_path(meta: dict[str, Any]) -> Path | None:
    """Return an existing checkpoint Path for the run, or None."""
    rel = meta.get("checkpoint_path")
    candidates: list[Path] = []
    if rel:
        p = Path(str(rel))
        if not p.is_absolute():
            candidates.append(_PROJECT_ROOT / p)
        else:
            candidates.append(p)
        # also try basename at project root (legacy save)
        candidates.append(_PROJECT_ROOT / Path(str(rel)).name)
    # recompute expected
    try:
        expected = expected_checkpoint_rel(
            config_id=str(meta.get("config_id") or ""),
            algorithm=str(meta.get("algorithm") or "AA"),
            epsilon=float(meta.get("epsilon")),
            epochs=int(meta.get("epochs")),
            action_space=int(meta.get("action_space")),
        )
        candidates.append(_PROJECT_ROOT / expected)
        candidates.append(_PROJECT_ROOT / Path(expected).name)
    except Exception:
        pass
    seen = set()
    for c in candidates:
        key = str(c.resolve()) if c.exists() else str(c)
        if key in seen:
            continue
        seen.add(key)
        if c.is_file():
            return c
    return None


def create_run(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Create a new training run. payload may include config_id, algorithm,
    epsilon, epochs, action_space, enhanced_pool_id, attributes, etc.
    """
    p = dict(payload or {})
    with _LOCK:
        rid = p.get("model_run_id") or _next_run_id()
        rd = run_dir(rid)
        if rd.exists() and meta_path(rd).is_file():
            raise FileExistsError(f"training run already exists: {rid}")
        rd.mkdir(parents=True, exist_ok=True)
        artifacts_dir(rd)
        logs_path(rd).write_text("", encoding="utf-8")
        now = _utc_now()
        config_id = p.get("config_id")
        algorithm = p.get("algorithm") or "AA"
        epsilon = float(p.get("epsilon") if p.get("epsilon") is not None else 0.25)
        epochs = int(p.get("epochs") if p.get("epochs") is not None else 1000)
        action_space = int(
            p.get("action_space") if p.get("action_space") is not None else 5
        )
        checkpoint_path = p.get("checkpoint_path")
        if not checkpoint_path and config_id:
            checkpoint_path = expected_checkpoint_rel(
                config_id=str(config_id),
                algorithm=str(algorithm),
                epsilon=epsilon,
                epochs=epochs,
                action_space=action_space,
            )
        pool_mode = p.get("candidate_pool_strategy") or p.get("pool_mode") or "near_skyline"
        meta: dict[str, Any] = {
            "model_run_id": rid,
            "status": p.get("status") or STATUS_PENDING,
            "config_id": config_id,
            "enhanced_pool_id": p.get("enhanced_pool_id"),
            "dataset_id": p.get("dataset_id") or "ukaudi",
            "algorithm": algorithm,
            "epsilon": epsilon,
            "epochs": epochs,
            "action_space": action_space,
            "brand_id": p.get("brand_id"),
            "brand": p.get("brand") or p.get("brand_label"),
            "sample_n": p.get("sample_n"),
            "seed": p.get("seed"),
            "candidate_pool_strategy": pool_mode,
            "pool_mode": pool_mode,
            "pool_target": p.get("pool_target"),
            "pool_multiplier": p.get("pool_multiplier"),
            "selected_core_attributes": list(
                p.get("selected_core_attributes")
                or p.get("core_attrs")
                or []
            ),
            "selected_supplement_attributes": list(
                p.get("selected_supplement_attributes")
                or p.get("extra_attrs")
                or []
            ),
            "filter_attrs": list(p.get("filter_attrs") or []),
            "filter_values": dict(p.get("filter_values") or {}),
            "attributes": list(p.get("attributes") or []),
            "preference_directions": dict(p.get("preference_directions") or {}),
            "algorithm_input_path": p.get("algorithm_input_path")
            or (f"algorithm_input/{config_id}" if config_id else None),
            "checkpoint_path": checkpoint_path,
            "use_legacy_car": bool(p.get("use_legacy_car")),
            "created_at": now,
            "updated_at": now,
            "completed_at": None,
        }
        _write_meta(rd, meta)
        append_log(rd, f"created status={meta['status']} config_id={config_id}")
        return dict(meta)


def list_runs(*, status: str | None = None) -> list[dict[str, Any]]:
    root = training_runs_root()
    out: list[dict[str, Any]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        meta = read_meta(child)
        if not meta:
            continue
        if status and meta.get("status") != status:
            continue
        ckpt = resolve_checkpoint_path(meta)
        row = _hydrate_filters(dict(meta))
        row["checkpoint_available"] = bool(ckpt)
        if ckpt:
            try:
                row["checkpoint_resolved"] = str(ckpt.relative_to(_PROJECT_ROOT)).replace(
                    "\\", "/"
                )
            except ValueError:
                row["checkpoint_resolved"] = str(ckpt)
        out.append(row)
    out.sort(key=lambda m: m.get("created_at") or m.get("updated_at") or "", reverse=True)
    return out


def get_run(model_run_id: str) -> dict[str, Any] | None:
    meta = read_meta(model_run_id)
    if not meta:
        return None
    ckpt = resolve_checkpoint_path(meta)
    meta = _hydrate_filters(dict(meta))
    meta["checkpoint_available"] = bool(ckpt)
    if ckpt:
        try:
            meta["checkpoint_resolved"] = str(ckpt.relative_to(_PROJECT_ROOT)).replace(
                "\\", "/"
            )
        except ValueError:
            meta["checkpoint_resolved"] = str(ckpt)
    return meta


def public_row(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_run_id": meta.get("model_run_id"),
        "status": meta.get("status"),
        "config_id": meta.get("config_id"),
        "enhanced_pool_id": meta.get("enhanced_pool_id"),
        "algorithm": meta.get("algorithm"),
        "epsilon": meta.get("epsilon"),
        "epochs": meta.get("epochs"),
        "action_space": meta.get("action_space"),
        "selected_core_attributes": meta.get("selected_core_attributes") or [],
        "selected_supplement_attributes": meta.get("selected_supplement_attributes")
        or [],
        "filter_attrs": list(meta.get("filter_attrs") or []),
        "filter_values": dict(meta.get("filter_values") or {}),
        "attributes": list(meta.get("attributes") or []),
        "preference_directions": dict(meta.get("preference_directions") or {}),
        "brand": meta.get("brand"),
        "brand_id": meta.get("brand_id"),
        "sample_n": meta.get("sample_n"),
        "seed": meta.get("seed"),
        "candidate_pool_strategy": meta.get("candidate_pool_strategy")
        or meta.get("pool_mode"),
        "pool_mode": meta.get("pool_mode")
        or meta.get("candidate_pool_strategy"),
        "pool_target": meta.get("pool_target"),
        "pool_multiplier": meta.get("pool_multiplier"),
        "algorithm_input_path": meta.get("algorithm_input_path"),
        "use_legacy_car": bool(meta.get("use_legacy_car")),
        "dataset_id": meta.get("dataset_id"),
        "checkpoint_path": meta.get("checkpoint_path"),
        "checkpoint_available": meta.get("checkpoint_available"),
        "checkpoint_resolved": meta.get("checkpoint_resolved"),
        "created_at": meta.get("created_at"),
        "completed_at": meta.get("completed_at"),
        "updated_at": meta.get("updated_at"),
    }
