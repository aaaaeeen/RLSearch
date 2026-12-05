"""
Versioned core / supplement attribute snapshot bound to an enhanced_run.

Training / Query Config / Inference must read this file for the selected
enhanced_pool_id — never the live core4_current pointer or hardcoded CORE_ATTRS.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from structure import run_registry as rr

_PROJECT = Path(__file__).resolve().parent.parent
_NEWINPUT = _PROJECT / "input" / "newInput"

LEGACY_CORE_ATTRS = ["year", "price", "mileage", "tax"]

META_EXCLUDE = {
    "entity_id",
    "source_row",
    "description_text",
    "aspects",
    "prompt_version",
    "missing_text",
    "matched_text_id",
    "matching_confidence",
    "candidate_rank",
    "tfidf_score",
    "matching_reason",
    "match_strategy",
    "text_source",
}
# Categorical columns that must never become linear RL extras (they can be D filters).
NEVER_NUMERIC_EXTRA = {
    "model",
    "transmission",
    "fuelType",
    "make",
    "brand",
    "address",
}
EXCLUDE_SUFFIXES = ("_confidence", "_evidence")

SNAPSHOT_NAME = "core_attribute_snapshot.json"


def _utc_now() -> str:
    """Local machine time with offset (e.g. +08:00), not UTC-only Zulu."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _load_core4_config(dataset_id: str) -> dict[str, Any]:
    import sys

    if str(_NEWINPUT) not in sys.path:
        sys.path.insert(0, str(_NEWINPUT))
    try:
        from core_cleaning import load_core4_config  # type: ignore

        cfg = load_core4_config(dataset_id) or {}
        if cfg:
            return cfg
    except Exception:
        pass
    for path in (
        _NEWINPUT / "preprocess_runs" / dataset_id / "core4_config.json",
        _NEWINPUT / "core4_config.json",
    ):
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def _pool_columns(pool_path: Path | None) -> list[str]:
    if not pool_path or not pool_path.is_file():
        return []
    try:
        return [str(c) for c in pd.read_csv(pool_path, nrows=0).columns.tolist()]
    except Exception:
        return []


def _filter_value_options(
    pool_path: Path | None, cols: list[str], *, limit: int = 200
) -> dict[str, dict]:
    """Distinct values + counts for nominal filter columns in this enhanced pool."""
    out: dict[str, dict] = {}
    if not pool_path or not pool_path.is_file() or not cols:
        return out
    have = set(_pool_columns(pool_path))
    use = [c for c in cols if c in have]
    if not use:
        return out
    try:
        df = pd.read_csv(pool_path, usecols=use)
    except Exception:
        return out
    n_pool = int(len(df))
    for c in use:
        s = df[c].map(lambda x: "" if pd.isna(x) else str(x).strip())
        s = s[s != ""]
        vc = s.value_counts()
        items = [
            {"value": str(idx), "count": int(n)}
            for idx, n in vc.head(limit).items()
        ]
        out[c] = {
            "n_distinct": int(vc.size),
            "n_non_empty": int(len(s)),
            "n_pool": n_pool,
            "truncated": bool(vc.size > limit),
            "values": items,
        }
    return out


def _is_meta_col(name: str) -> bool:
    n = str(name)
    if n in META_EXCLUDE or n in NEVER_NUMERIC_EXTRA:
        return True
    return any(n.endswith(suf) for suf in EXCLUDE_SUFFIXES)


def _is_id_or_score_col(name: str) -> bool:
    n = str(name)
    if n in META_EXCLUDE or n.startswith("_"):
        return True
    if n.endswith("_score") or any(n.endswith(suf) for suf in EXCLUDE_SUFFIXES):
        return True
    return False


def _schema_filter_columns(
    dataset_id: str,
    cols: list[str],
    core: list[str],
) -> list[str]:
    """Nominal / filter_only columns from the upload schema that still exist in the pool."""
    core_set = {str(a).lower() for a in core}
    colset = set(cols)
    named: list[str] = []
    try:
        from structure.soft_aspects import build_dataset_context

        ctx = build_dataset_context(dataset_id) or {}
        for row in ctx.get("columns") or []:
            name = str(row.get("name") or "").strip()
            if not name or name not in colset or name.lower() in core_set:
                continue
            if _is_id_or_score_col(name):
                continue
            semantic = str(row.get("semantic_type") or row.get("field_type") or "").lower()
            role = str(row.get("role") or "").lower()
            if semantic == "nominal" or role == "filter_only":
                named.append(name)
        if not named:
            for name in ctx.get("available_categorical_fields") or []:
                n = str(name).strip()
                if n in colset and n.lower() not in core_set and not _is_id_or_score_col(n):
                    named.append(n)
    except Exception:
        named = []
    if not named and str(dataset_id or "").lower() in ("ukaudi", "uk_audi", "audi"):
        for n in ("model", "transmission", "fuelType"):
            if n in colset and n.lower() not in core_set:
                named.append(n)
    return list(dict.fromkeys(named))


def build_snapshot_from_sources(
    *,
    dataset_id: str,
    enhanced_pool_id: str,
    core4_config_id: str | None,
    pool_path: Path | None,
    catalog: dict | None,
    created_at: str | None = None,
    legacy_fallback: bool = False,
) -> dict[str, Any]:
    """Assemble snapshot dict from core4_config + pool columns + attribute_catalog."""
    cfg = _load_core4_config(dataset_id)
    selected = list(cfg.get("selected_core_attributes") or [])
    if not selected:
        selected = list(LEGACY_CORE_ATTRS)
        legacy_fallback = True
    directions = dict(cfg.get("preference_directions") or {})
    cat = catalog or {}
    cols = _pool_columns(pool_path)
    if not cols and cat.get("attributes"):
        cols = [a.get("name") for a in cat["attributes"] if a.get("name")]

    struct_extra = list(cat.get("structured_extra_attributes") or [])
    text_attrs = list(cat.get("candidate_text_attributes") or [])
    if cols:
        colset = set(cols)
        struct_extra = [a for a in struct_extra if a in colset] or [
            c
            for c in cols
            if c not in selected
            and not _is_meta_col(c)
            and not str(c).endswith("_score")
            and c
            not in (
                "description_text",
            )
        ]
        # Prefer catalog text list ∩ columns; else *_score columns
        text_from_cat = [a for a in text_attrs if a in colset]
        text_attrs = text_from_cat or [
            c for c in cols if str(c).endswith("_score") and c not in selected
        ]
        # structured extras: numeric-ish non-core non-meta non-score from pool, prefer catalog
        if not cat.get("structured_extra_attributes"):
            struct_extra = [
                c
                for c in cols
                if c not in selected
                and not _is_meta_col(c)
                and not str(c).endswith("_score")
                and c
                not in (
                    "make",
                    "brand",
                )
            ][:8]

    # Deduplicate: structured extras must not include text scores or core
    core_set = {str(a).lower() for a in selected}
    struct_extra = [
        a
        for a in struct_extra
        if str(a).lower() not in core_set and not str(a).endswith("_score") and not _is_meta_col(a)
    ]
    text_attrs = [
        a for a in text_attrs if str(a).lower() not in core_set and not _is_meta_col(a)
    ]
    cat_filters = list(cat.get("filter_only_attributes") or [])
    schema_filters = _schema_filter_columns(dataset_id, cols, selected)
    filter_only = [
        a
        for a in list(dict.fromkeys(cat_filters + schema_filters))
        if str(a).lower() not in core_set
        and a not in struct_extra
        and a not in text_attrs
        and not _is_id_or_score_col(a)
        and (not cols or a in set(cols))
    ]

    return {
        "dataset": dataset_id,
        "enhanced_pool_id": enhanced_pool_id,
        "source_core4_config_id": core4_config_id or "core4_current",
        "selected_core_attributes": selected,
        "preference_directions": directions,
        "structured_extra_candidates": struct_extra,
        "filter_only_candidates": filter_only,
        "text_enhanced_attributes": text_attrs,
        "all_pool_columns": cols,
        "created_at": created_at or _utc_now(),
        "legacy_fallback": bool(legacy_fallback),
    }


def annotate_catalog_roles(catalog: dict, snapshot: dict) -> dict:
    """Return a copy of catalog with role/type fields aligned to snapshot."""
    cat = dict(catalog or {})
    core = list(snapshot.get("selected_core_attributes") or [])
    struct = set(snapshot.get("structured_extra_candidates") or [])
    text = set(snapshot.get("text_enhanced_attributes") or [])
    filters = set(snapshot.get("filter_only_candidates") or [])
    core_set = {str(a).lower() for a in core}
    cat["core_fixed_attributes"] = core
    cat["core_attributes"] = core
    cat["structured_extra_attributes"] = list(
        snapshot.get("structured_extra_candidates") or cat.get("structured_extra_attributes") or []
    )
    cat["filter_only_attributes"] = list(
        snapshot.get("filter_only_candidates") or cat.get("filter_only_attributes") or []
    )
    cat["candidate_text_attributes"] = list(
        snapshot.get("text_enhanced_attributes") or cat.get("candidate_text_attributes") or []
    )
    attrs = []
    for row in list(cat.get("attributes") or []):
        r = dict(row)
        name = str(r.get("name") or "")
        low = name.lower()
        if low in core_set:
            r["role"] = "core"
            r["core_fixed"] = True
            r["type_group"] = "structured"
        elif name in text or name.endswith("_score"):
            r["role"] = "supplement_candidate"
            r["core_fixed"] = False
            r["type_group"] = "text_enhanced"
            r.setdefault("recommended_for_query_config", bool(r.get("eligible_for_rl")))
        elif name in filters or r.get("filter_only") or r.get("type") == "nominal":
            r["role"] = "filter_only"
            r["core_fixed"] = False
            r["type_group"] = "filter"
            r["filter_only"] = True
            r["eligible_for_rl"] = False
            r.setdefault("type", "nominal")
        elif name in struct or r.get("source") == "structured_original":
            r["role"] = "supplement_candidate"
            r["core_fixed"] = False
            r["type_group"] = "structured"
        else:
            r.setdefault("role", "supplement_candidate")
            r["core_fixed"] = False
        attrs.append(r)
    # Ensure core attrs appear even if missing from attributes[]
    present = {str(a.get("name") or "").lower() for a in attrs}
    dirs = snapshot.get("preference_directions") or {}
    for c in core:
        if c.lower() in present:
            continue
        direction = dirs.get(c) or ""
        # map higher_is_better → higher_better for catalog convention
        if direction == "higher_is_better":
            direction = "higher_better"
        elif direction == "lower_is_better":
            direction = "lower_better"
        attrs.insert(
            0,
            {
                "name": c,
                "label": c,
                "type": "numeric",
                "source": "structured_original",
                "direction": direction or "user_confirm_required",
                "role": "core",
                "core_fixed": True,
                "type_group": "structured",
                "eligible_for_rl": True,
            },
        )
    present = {str(a.get("name") or "").lower() for a in attrs}
    for f in snapshot.get("filter_only_candidates") or []:
        if str(f).lower() in present:
            continue
        attrs.append(
            {
                "name": f,
                "label": f,
                "type": "nominal",
                "source": "structured_original",
                "semantic_type": "nominal",
                "role": "filter_only",
                "core_fixed": False,
                "type_group": "filter",
                "filter_only": True,
                "eligible_for_rl": False,
            }
        )
    cat["attributes"] = attrs
    return cat


def write_snapshot(run_dir: Path, snapshot: dict) -> Path:
    path = run_dir / SNAPSHOT_NAME
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_snapshot(run_dir: Path) -> dict | None:
    path = run_dir / SNAPSHOT_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def enhanced_run_dir(dataset_id: str, enhanced_pool_id: str) -> Path | None:
    return rr.find_run(
        enhanced_pool_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_ENHANCED
    )


def get_query_config_attrs(
    dataset_id: str,
    enhanced_pool_id: str,
    *,
    allow_legacy_fallback: bool = True,
) -> dict[str, Any]:
    """
    Resolve core + supplement candidates for Training / Inference Query Config.
    """
    erd = enhanced_run_dir(dataset_id, enhanced_pool_id)
    if erd is None:
        raise FileNotFoundError(f"enhanced run not found: {enhanced_pool_id}")

    catalog_path = erd / "attribute_catalog.json"
    catalog: dict = {}
    if catalog_path.is_file():
        try:
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        except Exception:
            catalog = {}

    pool_path = erd / "enhanced_pool.csv"
    snap = load_snapshot(erd)
    legacy = False
    if snap is None:
        if not allow_legacy_fallback:
            raise FileNotFoundError(
                f"missing {SNAPSHOT_NAME} for {enhanced_pool_id}; rebuild enhanced pool"
            )
        legacy = True
        meta = rr.read_meta(erd) or {}
        lineage = meta.get("lineage") or {}
        enrich = {}
        ep = erd / "enrich_meta.json"
        if ep.is_file():
            try:
                enrich = json.loads(ep.read_text(encoding="utf-8"))
            except Exception:
                pass
        snap = build_snapshot_from_sources(
            dataset_id=dataset_id,
            enhanced_pool_id=enhanced_pool_id,
            core4_config_id=enrich.get("core4_config_id")
            or lineage.get("core4_config_id")
            or "core4_current",
            pool_path=pool_path if pool_path.is_file() else None,
            catalog=catalog,
            created_at=meta.get("created_at") or enrich.get("created_at"),
            legacy_fallback=True,
        )

    core = list(snap.get("selected_core_attributes") or LEGACY_CORE_ATTRS)
    struct = list(snap.get("structured_extra_candidates") or [])
    text = list(snap.get("text_enhanced_attributes") or [])
    filters = list(snap.get("filter_only_candidates") or [])
    core_set = {c.lower() for c in core}
    struct = [a for a in struct if a.lower() not in core_set]
    text = [a for a in text if a.lower() not in core_set]
    schema_filters = _schema_filter_columns(
        dataset_id, list(snap.get("all_pool_columns") or []), core
    )
    filters = [
        a
        for a in list(dict.fromkeys(filters + schema_filters))
        if a.lower() not in core_set and a not in struct and a not in text
    ]
    supplement = list(dict.fromkeys(struct + text))
    snap = dict(snap)
    snap["filter_only_candidates"] = filters

    meta = rr.read_meta(erd) or {}
    lineage = meta.get("lineage") or {}
    enrich: dict[str, Any] = {}
    ep = erd / "enrich_meta.json"
    if ep.is_file():
        try:
            enrich = json.loads(ep.read_text(encoding="utf-8"))
        except Exception:
            enrich = {}
    readiness: dict[str, Any] = {}
    rp = erd / "readiness_report.json"
    if rp.is_file():
        try:
            readiness = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            readiness = {}

    pool_size = (
        enrich.get("pool_size")
        or readiness.get("pool_size")
        or catalog.get("pool_rows")
    )
    reliable = (
        enrich.get("reliable_matched_entities")
        or readiness.get("reliable_matched_entities")
    )
    coverage = (
        enrich.get("reliable_matched_text_coverage")
        or readiness.get("reliable_matched_text_coverage")
    )
    # Step-5 funnel denominators: matchable = 已有生成文本; pool_size ≈ 本次实体 n
    matchable = (
        readiness.get("step5_left_entity_count")
        or enrich.get("step5_left_entity_count")
        or enrich.get("matchable_left_count")
        or readiness.get("matchable_left_count")
    )
    unmatched_or_missing = (
        enrich.get("unmatched_or_missing_text_entities")
        or readiness.get("unmatched_or_missing_text_entities")
    )
    if matchable is None and reliable is not None and unmatched_or_missing is not None:
        # fallback: matched + (pool − matched) is pool; prefer step5_left when available
        try:
            matchable = int(reliable) + int(unmatched_or_missing)
        except (TypeError, ValueError):
            matchable = None

    text_run_id = lineage.get("text_run_id") or enrich.get("text_run_id")
    focus_soft: list[str] = []
    focus_ratio = None
    text_meta_params: dict[str, Any] = {}
    if text_run_id:
        trd = rr.find_run(
            text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT
        )
        if trd is not None:
            tmeta = rr.read_meta(trd) or {}
            text_meta_params = dict(tmeta.get("params") or {})
            focus_soft = list(
                text_meta_params.get("focus_soft_clues")
                or text_meta_params.get("selected_soft_clues")
                or text_meta_params.get("soft_aspects")
                or []
            )
            fr = text_meta_params.get("focus_ratio")
            if fr is not None:
                try:
                    focus_ratio = float(fr)
                except (TypeError, ValueError):
                    focus_ratio = None

    focus_set = {str(a).strip().lower() for a in focus_soft if str(a).strip()}

    def _aspect_of_score(name: str) -> str:
        n = str(name).strip().lower()
        if n.endswith("_score"):
            n = n[: -len("_score")]
        return n

    # Prefer catalog attribute.source == focus/background when present
    by_name_src: dict[str, str] = {}
    for row in catalog.get("attributes") or []:
        nm = str(row.get("name") or "")
        src = str(row.get("source") or "").lower()
        if nm and src in ("focus", "background"):
            by_name_src[nm.lower()] = src

    focus_attrs: list[str] = []
    background_attrs: list[str] = []
    for tname in text:
        low = str(tname).lower()
        src = by_name_src.get(low)
        if not src:
            asp = _aspect_of_score(tname)
            if focus_set and asp in focus_set:
                src = "focus"
            elif focus_set:
                src = "background"
            else:
                src = "text_enhanced"
        if src == "focus":
            focus_attrs.append(tname)
        elif src == "background":
            background_attrs.append(tname)
        else:
            # unknown → treat as background for display grouping
            background_attrs.append(tname)

    return {
        "dataset_id": dataset_id,
        "enhanced_pool_id": enhanced_pool_id,
        "status": meta.get("status") or "completed",
        "enhanced_pool_file": str(pool_path) if pool_path.is_file() else None,
        "attribute_catalog_file": str(catalog_path) if catalog_path.is_file() else None,
        "source_core4_config_id": snap.get("source_core4_config_id"),
        "selected_core_attributes": core,
        "preference_directions": snap.get("preference_directions") or {},
        "structured_extra_candidates": struct,
        "filter_only_candidates": filters,
        "filter_value_options": _filter_value_options(pool_path, filters),
        "text_enhanced_attributes": text,
        "text_focus_attributes": focus_attrs,
        "text_background_attributes": background_attrs,
        "focus_soft_clues": focus_soft,
        "focus_ratio": focus_ratio,
        "supplement_candidates": supplement,
        "all_pool_columns": snap.get("all_pool_columns") or [],
        "legacy_fallback": bool(snap.get("legacy_fallback") or legacy),
        "created_at": snap.get("created_at") or meta.get("created_at"),
        "supplement_select_max": int(
            (catalog.get("eligibility_rules") or {}).get("supplement_select_max", 3)
        ),
        "pool_size": pool_size,
        "reliable_matched_entities": reliable,
        "reliable_matched_text_coverage": coverage,
        "matchable_left_count": matchable,
        "unmatched_or_missing_text_entities": unmatched_or_missing,
        "text_run_id": text_run_id,
        "matching_run_id": lineage.get("matching_run_id") or enrich.get("matching_run_id"),
        "deid_shuffle_run_id": lineage.get("deid_shuffle_run_id")
        or enrich.get("deid_shuffle_run_id"),
        "lineage": lineage,
        "attribute_catalog": annotate_catalog_roles(catalog, snap) if catalog else None,
    }


def write_snapshot_for_enhanced_run(
    *,
    dataset_id: str,
    enhanced_pool_id: str,
    run_dir: Path,
    core4_config_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build + write snapshot and rewrite attribute_catalog.json with roles."""
    catalog: dict = {}
    cat_path = run_dir / "attribute_catalog.json"
    if cat_path.is_file():
        try:
            catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        except Exception:
            catalog = {}
    pool_path = run_dir / "enhanced_pool.csv"
    snap = build_snapshot_from_sources(
        dataset_id=dataset_id,
        enhanced_pool_id=enhanced_pool_id,
        core4_config_id=core4_config_id or "core4_current",
        pool_path=pool_path if pool_path.is_file() else None,
        catalog=catalog,
        created_at=created_at,
        legacy_fallback=False,
    )
    write_snapshot(run_dir, snap)
    if catalog or snap.get("selected_core_attributes"):
        annotated = annotate_catalog_roles(catalog, snap)
        cat_path.write_text(
            json.dumps(annotated, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return snap
