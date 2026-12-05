"""Step 5 Matching Profile: build / load per dataset (Core pool + confirmed schema context)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from structure import data_lineage as dl
from structure import preprocess_tasks as pt

_NEWINPUT = pt.newinput_dir()


def _mp():
    ni = str(_NEWINPUT)
    if ni not in sys.path:
        sys.path.insert(0, ni)
    import matching_profile

    return matching_profile


def load_context(dataset_id: str, text_run_dir: Path | None = None) -> dict[str, Any]:
    """Confirmed schema context: the text run's snapshot when present, else the current one."""
    if text_run_dir is not None:
        p = Path(text_run_dir) / "dataset_context.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    from structure.soft_aspects import build_dataset_context

    return build_dataset_context(dataset_id)


def _sample_texts(text_run_dir: Path | None, n: int = 3) -> list[str]:
    if text_run_dir is None:
        return []
    p = Path(text_run_dir) / "text_pool.csv"
    if not p.is_file():
        return []
    try:
        df = pd.read_csv(p, nrows=200)
    except Exception:
        return []
    col = "description_text" if "description_text" in df.columns else (
        "generated_text" if "generated_text" in df.columns else None
    )
    if col is None:
        return []
    return [str(t) for t in df[col].dropna().sample(n=min(n, len(df)), random_state=1).tolist()]


def get_profile(
    dataset_id: str,
    *,
    text_run_dir: Path | None = None,
    use_llm: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    mp = _mp()
    pool_path = dl.pool_path(dataset_id)
    if not pool_path.is_file():
        raise FileNotFoundError("Core pool missing: run Step 2 Core cleaning first")
    state = dl.core4_state(dataset_id)
    pool = pd.read_csv(pool_path)
    return mp.build_profile(
        dataset_id=dataset_id,
        pool_df=pool,
        ctx=load_context(dataset_id, text_run_dir),
        sample_texts=_sample_texts(text_run_dir),
        pool_hash=str(state.get("core4_pool_hash") or ""),
        use_llm=use_llm,
        force=force,
    )


def cached_profile(dataset_id: str) -> dict[str, Any] | None:
    """Profile cached for the current Core pool, without building one."""
    mp = _mp()
    d = mp.profile_cache_dir(dataset_id)
    if not d.is_dir():
        return None
    pool_hash = str(dl.core4_state(dataset_id).get("core4_pool_hash") or "")
    best = None
    for p in sorted(d.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("core4_pool_hash") != pool_hash:
            continue
        if doc.get("source") == "llm_validated":
            return doc
        best = best or doc
    return best


def summarize(profile: dict | None) -> dict[str, Any] | None:
    if not profile:
        return None
    return _mp().summarize_for_ui(profile)


def has_vehicle_columns(columns: list[str] | set[str]) -> bool:
    return all(c in set(columns) for c in ("model", "year", "fuelType", "transmission"))
