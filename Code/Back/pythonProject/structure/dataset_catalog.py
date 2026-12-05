"""
Dataset catalog for UI: brands, sample sizes, core/extra attributes, config_id rules.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

from structure.attribute_recommend import DEFAULT_SLIDERS, load_attribute_catalog
from structure.dataset_config import list_config_ids, load_dataset_config

_PROJECT = Path(__file__).resolve().parent.parent
_NEWINPUT = _PROJECT / "input" / "newInput"
_ALGO_INPUT = _NEWINPUT / "algorithm_input"

# Legacy fallback only — real Training core must come from enhanced_run snapshot
LEGACY_CORE_ATTRS = ["year", "price", "mileage", "tax"]
CORE_ATTRS = list(LEGACY_CORE_ATTRS)  # kept for backward-compatible imports
# Never offered as RL extras (categorical / id / match provenance)
EXCLUDE_FROM_EXTRA = {
    "entity_id", "source_row", "model", "transmission", "fuelType",
    "year", "price", "mileage", "tax",
    "description_text", "aspects", "prompt_version", "missing_text",
    "matched_text_id", "matching_confidence", "candidate_rank", "tfidf_score",
    "matching_reason", "match_strategy", "text_source",
}
# evidence / confidence helper columns — not RL dimensions
EXCLUDE_SUFFIXES = ("_confidence", "_evidence")

STRUCTURED_EXTRA_DEFAULT = ["mpg", "engineSize"]

# brand_id -> pool csv under newInput
# Official training prefers GLEAM-matched enrichment; Stage A entity_id join is oracle only.
BRAND_POOLS = {
    "audi": {
        "label": "UK Used Car — Audi",
        "prefix": "ukaudi",
        "pool_file": "ukaudi_entity_pool_raw.csv",
        "enriched_pool_file": "ukaudi_entity_pool_enriched_matched.csv",
        "enriched_oracle_file": "ukaudi_entity_pool_enriched_oracle.csv",
        "enriched_legacy_file": "ukaudi_entity_pool_enriched.csv",
        "available": True,
    },
    "bmw": {
        "label": "UK Used Car — BMW",
        "prefix": "ukbmw",
        "pool_file": "ukbmw_entity_pool_raw.csv",
        "enriched_pool_file": "ukbmw_entity_pool_enriched_matched.csv",
        "enriched_oracle_file": "ukbmw_entity_pool_enriched_oracle.csv",
        "enriched_legacy_file": "ukbmw_entity_pool_enriched.csv",
        "available": False,
    },
}

DEFAULT_SEED = 42
SAMPLE_SIZE_OPTIONS = [100, 200]
DEFAULT_POOL_MODE = "near_skyline"
DEFAULT_POOL_MULTIPLIER = 2.5
DEFAULT_POOL_MIN_EXTRA = 50


def canonicalize_attributes(core: list[str], extras: list[str]) -> list[str]:
    """
    Order for config_id / training matrix:
    selected core (from enhanced-pool snapshot) in given order,
    then extras sorted alphabetically (never overlapping core).
    """
    core_fixed = [str(a).strip() for a in (core or []) if str(a).strip()]
    if not core_fixed:
        core_fixed = list(LEGACY_CORE_ATTRS)
    core_lower = {c.lower() for c in core_fixed}
    extra_set = {
        str(a).strip().lower()
        for a in extras
        if str(a).strip() and str(a).strip().lower() not in core_lower
    }
    extras_sorted = sorted(extra_set)
    return core_fixed + extras_sorted


def resolve_pool_target(
    n: int,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
) -> int:
    if pool_target is not None:
        return int(pool_target)
    return max(int(n * pool_multiplier), n + int(pool_min_extra))


def make_config_id(
    prefix: str,
    seed: int,
    n: int,
    attrs: list[str],
    pool_mode: str = DEFAULT_POOL_MODE,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
    filter_values: dict | None = None,
) -> str:
    """
    ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax
    ukaudi_s42_n100_strict_attrs-year-price-mileage-tax
    """
    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    if mode in ("near", "near_skyline"):
        target = resolve_pool_target(n, pool_target, pool_multiplier, pool_min_extra)
        mid = f"pool{target}_near"
    elif mode in ("strict", "skyline", "strict_skyline"):
        mid = "strict"
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")
    nf = ""
    try:
        nf = _load_export_module().nominal_filter_suffix(filter_values)
    except Exception:
        nf = ""
    return f"{prefix}_s{seed}_n{n}_{mid}_attrs-{'-'.join(attrs)}{nf}"


def resolve_training_pool(
    *,
    dataset_id: str | None,
    brand_id: str | None,
    attrs: list[str] | None,
    enhanced_pool_id: str | None = None,
) -> Path | None:
    """
    Universe for skyline / near-skyline / training sample: the selected
    enhanced pool when provided, otherwise the brand default pool.
    """
    ds = str(dataset_id or "").strip()
    if enhanced_pool_id:
        try:
            from structure import run_registry as rr

            erd = rr.find_run(
                str(enhanced_pool_id),
                dataset_id=ds or None,
                run_type=rr.RUN_TYPE_ENHANCED,
            )
            if erd is None:
                erd = rr.find_run(
                    str(enhanced_pool_id),
                    dataset_id=None,
                    run_type=rr.RUN_TYPE_ENHANCED,
                )
            if erd is not None and (erd / "enhanced_pool.csv").is_file():
                return erd / "enhanced_pool.csv"
        except Exception:
            pass
    wants_text = any(str(a).endswith("_score") for a in (attrs or []))
    return _pool_path(brand_id or "audi", prefer_enriched=wants_text or True)


def _pool_path(brand_id: str, prefer_enriched: bool = True) -> Path | None:
    meta = BRAND_POOLS.get(brand_id)
    if not meta:
        return None
    if prefer_enriched:
        # Prefer GLEAM-matched official pool, then legacy/oracle fallbacks
        for key in (
            "enriched_pool_file",
            "enriched_legacy_file",
            "enriched_oracle_file",
        ):
            name = meta.get(key)
            if not name:
                continue
            ep = _NEWINPUT / name
            if ep.is_file():
                return ep
    p = _NEWINPUT / meta["pool_file"]
    return p if p.is_file() else None


def _is_score_column(name: str) -> bool:
    return name.endswith("_score")


def extra_attrs_for_pool(pool_path: Path) -> list[str]:
    cols = list(pd.read_csv(pool_path, nrows=0).columns)
    extras = []
    for c in cols:
        cl = c.strip()
        if cl.lower() in EXCLUDE_FROM_EXTRA or cl in EXCLUDE_FROM_EXTRA:
            continue
        if any(cl.endswith(suf) for suf in EXCLUDE_SUFFIXES):
            continue
        if cl in STRUCTURED_EXTRA_DEFAULT or _is_score_column(cl):
            extras.append(cl)
    return sorted(set(extras))


def _extras_from_attribute_catalog() -> tuple[list[str], list[str], list[str]]:
    """Return (all_extras, structured_extras, text_extras) from attribute_catalog.json."""
    cat = load_attribute_catalog()
    structured = list(cat.get("structured_extra_attributes") or STRUCTURED_EXTRA_DEFAULT)
    text = list(cat.get("candidate_text_attributes") or [])
    all_extras = sorted(set(structured + text))
    return all_extras, structured, text


def get_catalog() -> dict:
    attr_cat = load_attribute_catalog()
    catalog_extras, structured_extras, text_extras = _extras_from_attribute_catalog()

    brands = []
    for bid, meta in BRAND_POOLS.items():
        pool = _pool_path(bid) if meta.get("available") else None
        available = bool(meta.get("available") and pool is not None)
        if available:
            pool_extras = extra_attrs_for_pool(pool)
            # Prefer catalog lists when present; still intersect with pool columns
            pool_cols = set(pd.read_csv(pool, nrows=0).columns)
            if catalog_extras:
                extras = [a for a in catalog_extras if a in pool_cols]
            else:
                extras = pool_extras
            struct_e = [a for a in structured_extras if a in pool_cols]
            text_e = [a for a in text_extras if a in pool_cols]
        else:
            extras = list(meta.get("extras_hint", STRUCTURED_EXTRA_DEFAULT))
            struct_e = list(STRUCTURED_EXTRA_DEFAULT)
            text_e = []
        brands.append({
            "id": bid,
            "label": meta["label"],
            "prefix": meta["prefix"],
            "available": available,
            "core_attrs": list(CORE_ATTRS),
            "extra_attrs": extras,
            "structured_extra_attrs": struct_e,
            "text_extra_attrs": text_e,
            "pool_file": pool.name if pool else meta.get("pool_file"),
            "sample_sizes": SAMPLE_SIZE_OPTIONS,
            "default_seed": DEFAULT_SEED,
        })

    return {
        "type": "dataset_catalog",
        "core_attrs": list(CORE_ATTRS),
        "default_seed": DEFAULT_SEED,
        "sample_sizes": SAMPLE_SIZE_OPTIONS,
        "default_pool_mode": DEFAULT_POOL_MODE,
        "default_pool_multiplier": DEFAULT_POOL_MULTIPLIER,
        "default_pool_min_extra": DEFAULT_POOL_MIN_EXTRA,
        "supplement_select_max": int(
            (attr_cat.get("eligibility_rules") or {}).get("supplement_select_max", 3)
        ),
        "attribute_recommend_defaults": dict(DEFAULT_SLIDERS),
        "attribute_catalog_available": bool(attr_cat.get("attributes")),
        "brands": brands,
        "existing_config_ids": [c for c in list_config_ids() if c != "car"],
        "legacy_car_available": True,
    }


def _load_export_module():
    path = _NEWINPUT / "export_algorithm_input.py"
    spec = importlib.util.spec_from_file_location("export_algorithm_input", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ensure_config_exported(
    prefix: str,
    seed: int,
    n: int,
    attrs: list[str],
    brand_id: str = "audi",
    pool_mode: str = DEFAULT_POOL_MODE,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
    recommend_meta: dict | None = None,
    core_attrs: list[str] | None = None,
    enhanced_pool_id: str | None = None,
    dataset_id: str | None = None,
    filter_attrs: list[str] | None = None,
    filter_values: dict | None = None,
):
    """Canonicalize attrs, export algorithm_input if missing/outdated, return loaded config dict.
    core_attrs should come from the selected enhanced_run snapshot when available.
    """
    core = list(core_attrs) if core_attrs else list(LEGACY_CORE_ATTRS)
    core_lower = {c.lower() for c in core}
    extras_only = [a for a in attrs if str(a).strip().lower() not in core_lower]
    if attrs and str(attrs[0]).lower() in core_lower:
        extras_only = [a for a in attrs if str(a).strip().lower() not in core_lower]
    filter_lower = {str(a).strip().lower() for a in (filter_attrs or []) if str(a).strip()}
    extras_only = [a for a in extras_only if str(a).strip().lower() not in filter_lower]
    attrs = canonicalize_attributes(core, extras_only)
    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    if mode in ("near", "near_skyline"):
        mode = "near_skyline"
    elif mode in ("strict", "skyline", "strict_skyline"):
        mode = "strict"
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")

    resolved_target = resolve_pool_target(n, pool_target, pool_multiplier, pool_min_extra)
    pool = resolve_training_pool(
        dataset_id=dataset_id, brand_id=brand_id, attrs=attrs, enhanced_pool_id=enhanced_pool_id
    )
    pool_suffix = ""
    if enhanced_pool_id:
        from structure.data_lineage import file_sha256

        if (
            pool is None or pool.name != "enhanced_pool.csv"
            or pool.parent.name != enhanced_pool_id
            or (dataset_id and pool.parent.parent.parent.name != dataset_id)
        ):
            raise FileNotFoundError(f"Enhanced pool {enhanced_pool_id} not found for {dataset_id}")
        digest = file_sha256(pool)
        if digest is None:
            raise FileNotFoundError(pool)
        identity = f"{pool.resolve().relative_to(_NEWINPUT)}:{digest}"
        pool_suffix = "_p" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    config_id = make_config_id(
        prefix,
        seed,
        n,
        attrs,
        pool_mode=mode,
        pool_target=resolved_target,
        pool_multiplier=pool_multiplier,
        pool_min_extra=pool_min_extra,
        filter_values=filter_values,
    ) + pool_suffix + ("_sp1" if mode == "near_skyline" else "")
    config_id = _load_export_module().compact_config_id(config_id)
    cfg_path = _ALGO_INPUT / config_id / "config.json"
    need_export = True
    if cfg_path.is_file():
        try:
            old = json.loads(cfg_path.read_text(encoding="utf-8"))
            sky = old.get("skyline") or {}
            old_mode = (old.get("pool_mode") or sky.get("pool_mode") or "").strip().lower()
            old_target = old.get("pool_target", sky.get("pool_target"))
            old_pool = (old.get("pool_file") or "").replace("\\", "/")
            wants_enriched = any(a.endswith("_score") for a in attrs)
            intended_pool = resolve_training_pool(
                dataset_id=dataset_id,
                brand_id=brand_id,
                attrs=attrs,
                enhanced_pool_id=enhanced_pool_id,
            )
            if intended_pool is not None:
                pool_ok = old_pool.endswith(intended_pool.name) or (
                    intended_pool.name in old_pool.replace("\\", "/")
                )
            else:
                matched_pool = _NEWINPUT / (
                    BRAND_POOLS.get(brand_id, {}).get("enriched_pool_file") or ""
                )
                if wants_enriched and matched_pool.is_file():
                    pool_ok = "matched" in old_pool
                else:
                    pool_ok = (not wants_enriched) or ("enriched" in old_pool)
            old_missing = ((old.get("missing_policy") or {}).get("text_scores") or "")
            missing_ok = (not wants_enriched) or (
                old_missing == "prior_fallback_confidence_weighted"
            )
            try:
                old_nf = json.dumps(
                    _load_export_module().normalize_filter_values(old.get("filter_values")),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                new_nf = json.dumps(
                    _load_export_module().normalize_filter_values(filter_values),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                nf_ok = old_nf == new_nf
            except Exception:
                nf_ok = not filter_values
            if (
                sky.get("space") == "selected_attributes"
                and old_mode == mode
                and (mode == "strict" or int(old_target or -1) == int(resolved_target))
                and pool_ok
                and missing_ok
                and nf_ok
            ):
                need_export = False
        except Exception:
            need_export = True
    if need_export:
        pool = resolve_training_pool(
            dataset_id=dataset_id,
            brand_id=brand_id,
            attrs=attrs,
            enhanced_pool_id=enhanced_pool_id,
        )
        if pool is None:
            raise FileNotFoundError(f"No entity pool for brand={brand_id}")
        mod = _load_export_module()
        mod.export(
            seed,
            n,
            attrs,
            prefix=prefix,
            pool_path=pool,
            pool_mode=mode,
            pool_target=pool_target,
            pool_multiplier=pool_multiplier,
            pool_min_extra=pool_min_extra,
            recommend_meta=recommend_meta,
            filter_values=filter_values,
            pool_suffix=pool_suffix,
        )
    elif recommend_meta:
        try:
            old = json.loads(cfg_path.read_text(encoding="utf-8"))
            old["attribute_recommendation"] = recommend_meta
            cfg_path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
            meta_path = cfg_path.parent / "meta.json"
            meta_path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return load_dataset_config(config_id)


def resolve_from_ui_params(params: dict) -> dict:
    """
    Build/load config from UI fields:
      brand_id, sample_n, seed, extra_attrs (list),
      pool_mode / pool_target / pool_multiplier (optional),
      attribute_recommendation / recommend_meta (optional),
      or config_id / use_legacy_car
    """
    if params.get("use_legacy_car") or params.get("config_id") == "car":
        return load_dataset_config("car")

    if params.get("config_id") and not params.get("brand_id"):
        return load_dataset_config(params["config_id"])

    seed = int(params.get("seed", DEFAULT_SEED))
    n = int(params.get("sample_n") or params.get("n") or 100)
    extras = params.get("extra_attrs") or params.get("extras") or []
    if isinstance(extras, str):
        extras = [x.strip() for x in extras.split(",") if x.strip()]
    filter_attrs = params.get("filter_attrs") or []
    if isinstance(filter_attrs, str):
        filter_attrs = [x.strip() for x in filter_attrs.split(",") if x.strip()]
    filter_lower = {str(a).strip().lower() for a in filter_attrs if str(a).strip()}
    extras = [a for a in extras if str(a).strip().lower() not in filter_lower]
    dataset_id = params.get("dataset_id") or "ukaudi"
    brand_id = params.get("brand_id") or "audi"
    meta = BRAND_POOLS.get(brand_id) or {}
    is_ukaudi = str(dataset_id).lower() in ("ukaudi", "uk_audi", "audi")
    if is_ukaudi:
        if not meta.get("available"):
            raise FileNotFoundError(f"Brand '{brand_id}' is not available yet.")
        prefix = meta["prefix"]
    else:
        prefix = str(params.get("prefix") or dataset_id)

    enhanced_pool_id = params.get("enhanced_pool_id") or params.get("enhanced_run_id")
    core_attrs = params.get("core_attrs") or params.get("selected_core_attributes")
    recommend_meta_extra = {}
    if enhanced_pool_id:
        if not core_attrs:
            try:
                from structure.core_attr_snapshot import get_query_config_attrs

                qca = get_query_config_attrs(dataset_id, str(enhanced_pool_id))
                core_attrs = qca.get("selected_core_attributes")
                recommend_meta_extra = {
                    "enhanced_pool_id": enhanced_pool_id,
                    "legacy_fallback": qca.get("legacy_fallback"),
                    "source_core4_config_id": qca.get("source_core4_config_id"),
                }
            except Exception:
                recommend_meta_extra = {"enhanced_pool_id": enhanced_pool_id}
                core_attrs = None
        else:
            recommend_meta_extra = {"enhanced_pool_id": enhanced_pool_id}
    if not core_attrs:
        core_attrs = list(LEGACY_CORE_ATTRS)
    pool_mode = params.get("pool_mode") or DEFAULT_POOL_MODE
    pool_target = params.get("pool_target")
    if pool_target is not None:
        pool_target = int(pool_target)
    pool_multiplier = float(params.get("pool_multiplier") or DEFAULT_POOL_MULTIPLIER)
    pool_min_extra = int(params.get("pool_min_extra") or DEFAULT_POOL_MIN_EXTRA)
    recommend_meta = (
        params.get("attribute_recommendation")
        or params.get("recommend_meta")
        or None
    )
    if recommend_meta_extra:
        recommend_meta = {**(recommend_meta or {}), **recommend_meta_extra}
    return ensure_config_exported(
        prefix,
        seed,
        n,
        list(core_attrs) + list(extras),
        brand_id=brand_id,
        pool_mode=pool_mode,
        pool_target=pool_target,
        pool_multiplier=pool_multiplier,
        pool_min_extra=pool_min_extra,
        recommend_meta=recommend_meta,
        core_attrs=list(core_attrs),
        enhanced_pool_id=enhanced_pool_id,
        dataset_id=dataset_id,
        filter_attrs=filter_attrs,
        filter_values=params.get("filter_values") or {},
    )
