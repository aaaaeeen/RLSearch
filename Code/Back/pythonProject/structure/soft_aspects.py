"""LLM soft-aspect suggestion + profiling for Schema-driven Step 3 text gen."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from structure.schema_analysis import _chat_json

_ASPECT_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_NEWINPUT = Path(__file__).resolve().parents[1] / "input" / "newInput"


def _norm_aspect(name: str) -> str:
    text = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _occupied_tokens(columns: list[dict], extra: list[str] | None = None) -> set[str]:
    occupied: set[str] = set()
    for c in columns or []:
        name = _norm_aspect(c.get("name") or "")
        if name:
            occupied.add(name)
            occupied.update(p for p in name.split("_") if len(p) > 2)
        for key in ("label", "description"):
            raw = str(c.get(key) or "").lower()
            for tok in re.findall(r"[a-z][a-z0-9]{2,}", raw):
                occupied.add(tok)
    for item in extra or []:
        n = _norm_aspect(item)
        if n:
            occupied.add(n)
    return occupied


def _is_vehicle_schema(columns: list[dict] | list[str] | None) -> bool:
    if not columns:
        return False
    if columns and isinstance(columns[0], dict):
        cols = {str(c.get("name") or "") for c in columns}
    else:
        cols = {str(c) for c in columns}
    return ("model" in cols or "fuelType" in cols) and (
        "mileage" in cols or "engineSize" in cols or "transmission" in cols
    )


def resolve_generation_mode(
    *,
    dataset_id: str = "",
    entity_type: str = "",
    columns: list[dict] | None = None,
    force: str | None = None,
) -> str:
    """Single mode for prompt / opener / hard clues / coverage.

    New uploads default to generic. Known vehicle demo (ukaudi or vehicle schema
    with entity_type vehicle) keeps the vehicle compatibility path.
    """
    if force in ("vehicle", "generic"):
        return force
    et = str(entity_type or "").strip().lower()
    schema_vehicle = _is_vehicle_schema(columns)
    if dataset_id == "ukaudi":
        return "vehicle"
    if schema_vehicle and et in ("", "vehicle", "car", "automobile", "other"):
        # Built-in / car-shaped pools stay on vehicle path when schema matches.
        if et in ("vehicle", "car", "automobile") or dataset_id == "ukaudi":
            return "vehicle"
        # Custom upload that happens to have car-like columns still vehicle.
        if schema_vehicle:
            return "vehicle"
    if schema_vehicle:
        return "vehicle"
    return "generic"


def profile_hash(profiles: list[dict] | dict | None) -> str:
    """Content hash of confirmed aspect profiles (names + editable fields)."""
    if not profiles:
        return ""
    if isinstance(profiles, dict):
        items = list(profiles.values())
    else:
        items = list(profiles)
    norm = []
    for p in items:
        if not isinstance(p, dict):
            continue
        norm.append(
            {
                "name": _norm_aspect(p.get("name") or ""),
                "description": str(p.get("description") or "").strip(),
                "evidence_fields": sorted(
                    str(x) for x in (p.get("evidence_fields") or []) if x
                ),
                "generation_instruction": str(
                    p.get("generation_instruction") or ""
                ).strip(),
                "evidence_level": str(p.get("evidence_level") or "").strip(),
                "generation_mode": str(p.get("generation_mode") or "").strip(),
            }
        )
    norm.sort(key=lambda x: x["name"])
    raw = json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _representative_samples(series, k: int = 6) -> list[str]:
    """Non-empty representative samples (not just head rows)."""
    try:
        import pandas as pd

        s = series.dropna().astype(str).str.strip()
        s = s[(s != "") & (~s.str.lower().isin(["nan", "none", "null", "<na>"]))]
        if s.empty:
            return []
        # Prefer frequent values then diversify.
        vc = s.value_counts()
        out: list[str] = []
        for val, _cnt in vc.items():
            text = str(val)[:80]
            if text and text not in out:
                out.append(text)
            if len(out) >= k:
                break
        return out
    except Exception:
        return []


def build_dataset_context(dataset_id: str) -> dict[str, Any]:
    """Schema metadata (confirmed profile) + samples from current entity pool.

    Respects Include/Exclude: only included / present-in-pool columns are listed.
    """
    from structure.dataset_upload import load_dataset_profile

    profile = load_dataset_profile(dataset_id) or {}
    if not profile and dataset_id == "ukaudi":
        profile = {
            "dataset_id": "ukaudi",
            "label": "UK Audi used cars",
            "entity_type": "vehicle",
            "description": (
                "Structured used-car listings for Audi vehicles in the UK market."
            ),
            "available_numeric_fields": [
                "year",
                "price",
                "mileage",
                "tax",
                "mpg",
                "engineSize",
            ],
            "available_categorical_fields": ["model", "transmission", "fuelType"],
            "columns": [],
        }

    label = str(profile.get("label") or dataset_id)
    entity_type = str(profile.get("entity_type") or "other")
    description = str(profile.get("description") or "")

    schema_cols = [c for c in (profile.get("columns") or []) if isinstance(c, dict)]
    ders = profile.get("derivations") or {}
    der_by_name = {
        str(d.get("name") or der_id): d
        for der_id, d in ders.items()
        if isinstance(d, dict)
    }

    pool_path = (
        _NEWINPUT / "preprocess_runs" / dataset_id / "core_cleaned_structured_pool.csv"
    )
    pool_df = None
    if pool_path.is_file():
        try:
            import pandas as pd

            pool_df = pd.read_csv(pool_path, nrows=5000)
        except Exception:
            pool_df = None

    columns_out: list[dict] = []
    if schema_cols:
        for c in schema_cols:
            name = str(c.get("name") or "").strip()
            if not name:
                continue
            included = bool(c.get("included", not c.get("excluded", False)))
            if not included:
                continue
            # If pool exists, only keep columns that still appear there
            # (excluded/split sources may be gone after working-view / Core).
            if pool_df is not None and name not in pool_df.columns:
                # Still keep included derived names if they exist under der alias.
                if name not in der_by_name:
                    continue
            samples = []
            if pool_df is not None and name in pool_df.columns:
                samples = _representative_samples(pool_df[name], 6)
            der = der_by_name.get(name) or {}
            columns_out.append(
                {
                    "name": name,
                    "semantic_type": str(
                        c.get("semantic_type") or c.get("field_type") or ""
                    ),
                    "unit": str(c.get("unit") or ""),
                    "description": str(c.get("description") or ""),
                    "role": str(c.get("role") or ""),
                    "samples": samples,
                    "derived_from": der.get("source_column") or None,
                    "extract_target_key": der.get("extract_target_key") or None,
                }
            )
        # Derived / typed-only columns live in the Working Dataset (and so in the pool)
        # but not in the upload schema list.
        if pool_df is not None:
            seen = {c["name"] for c in columns_out}
            for name in pool_df.columns:
                name = str(name)
                if name in seen or name in ("entity_id", "source_row") or name.startswith("_"):
                    continue
                der = der_by_name.get(name) or {}
                columns_out.append(
                    {
                        "name": name,
                        "semantic_type": str(der.get("semantic_type") or "numeric"),
                        "unit": str(der.get("unit") or ""),
                        "description": str(der.get("description") or ""),
                        "role": "derived" if der else "",
                        "samples": _representative_samples(pool_df[name], 6),
                        "derived_from": der.get("source_column") or None,
                        "extract_target_key": der.get("extract_target_key") or None,
                    }
                )
        _attach_value_labels(dataset_id, columns_out)
    elif pool_df is not None:
        skip = {"entity_id", "source_row"}
        for name in pool_df.columns:
            if name in skip or str(name).startswith("_"):
                continue
            columns_out.append(
                {
                    "name": str(name),
                    "semantic_type": "",
                    "unit": "",
                    "description": "",
                    "role": "",
                    "samples": _representative_samples(pool_df[name], 6),
                    "derived_from": None,
                    "extract_target_key": None,
                }
            )
    else:
        # ukaudi fallback without pool read
        for name in profile.get("available_numeric_fields") or []:
            columns_out.append(
                {
                    "name": name,
                    "semantic_type": "numeric",
                    "unit": "",
                    "description": "",
                    "role": "",
                    "samples": [],
                    "derived_from": None,
                    "extract_target_key": None,
                }
            )
        for name in profile.get("available_categorical_fields") or []:
            columns_out.append(
                {
                    "name": name,
                    "semantic_type": "nominal",
                    "unit": "",
                    "description": "",
                    "role": "",
                    "samples": [],
                    "derived_from": None,
                    "extract_target_key": None,
                }
            )

    gen_mode = resolve_generation_mode(
        dataset_id=dataset_id, entity_type=entity_type, columns=columns_out
    )
    schema_fp = str(profile.get("schema_fingerprint") or "")
    try:
        from structure.data_lineage import read_core4_config

        core4_cfg = read_core4_config(dataset_id)
    except Exception:
        core4_cfg = {}
    return {
        "dataset_id": dataset_id,
        "label": label,
        "entity_type": entity_type,
        "description": description,
        "scenario": "",
        "generation_mode": gen_mode,
        "is_vehicle": gen_mode == "vehicle",
        "schema_fingerprint": schema_fp,
        "columns": columns_out,
        "pool_file": str(pool_path.name) if pool_path.is_file() else None,
        "core4_pool_hash": core4_cfg.get("core4_pool_hash"),
        "working_dataset_hash": core4_cfg.get("working_dataset_hash"),
    }


def _attach_value_labels(dataset_id: str, columns: list[dict]) -> None:
    """Ordinal/binary typed columns: score → confirmed level label (for readable facts)."""
    try:
        from structure.dataset_upload import load_accepted_transform_meta
    except Exception:
        return
    from structure.english_display_labels import english_value_label

    for c in columns:
        try:
            meta = load_accepted_transform_meta(dataset_id, c["name"]) or {}
        except Exception:
            continue
        levels = ((meta.get("rule") or {}).get("params") or {}).get("levels") or []
        labels = {}
        for lv in levels:
            if isinstance(lv, dict) and lv.get("label") is not None and lv.get("score") is not None:
                try:
                    labels[f"{float(lv['score']):g}"] = english_value_label(
                        dataset_id, c["name"], str(lv["label"])
                    )
                except (TypeError, ValueError):
                    continue
        if labels:
            c["value_labels"] = labels


def suggest_soft_aspects(
    *,
    dataset_id: str,
    label: str = "",
    description: str = "",
    entity_type: str = "",
    columns: list[dict] | None = None,
    exclude_aspects: list[str] | None = None,
    context: dict | None = None,
) -> dict[str, Any]:
    """Recommend soft aspects with short Description in one LLM call."""
    ctx = context or {}
    columns = columns if columns is not None else list(ctx.get("columns") or [])
    label = label or str(ctx.get("label") or dataset_id)
    description = description or str(ctx.get("description") or "")
    entity_type = entity_type or str(ctx.get("entity_type") or "other")
    occupied = _occupied_tokens(columns, exclude_aspects)
    col_summary = [
        {
            "name": c.get("name"),
            "semantic_type": c.get("semantic_type") or c.get("field_type") or "",
            "unit": c.get("unit") or "",
            "role": c.get("role") or "",
            "description": (c.get("description") or "")[:160],
            "samples": (c.get("samples") or [])[:4],
            "derived_from": c.get("derived_from"),
        }
        for c in columns
        if c.get("name")
    ][:40]

    system = (
        "You propose soft qualitative angles for LLM listing-style text generation. "
        "Soft aspects are preference / experience dimensions NOT already covered by "
        "structured columns (e.g. lighting_quality, portability) — never raw field "
        "names like price, year, mileage, bedrooms, area. "
        "Return JSON only: "
        '{"scenario":"short domain phrase","soft_aspects":['
        '{"name":"snake_case","description":"one short definition of the soft angle",'
        '"rationale":"why it fits this dataset"}]} '
        "Provide 8 to 12 distinct soft_aspects. Names: lowercase snake_case, 2-32 chars. "
        "description must be a clear definition (not just repeating the name). "
        "Avoid duplicates of provided column names or exclude_aspects."
    )
    user_payload = {
        "dataset_id": dataset_id,
        "label": label,
        "description": (description or "")[:800],
        "entity_type": entity_type,
        "generation_mode": ctx.get("generation_mode")
        or resolve_generation_mode(
            dataset_id=dataset_id, entity_type=entity_type, columns=columns
        ),
        "structured_columns": col_summary,
        "exclude_aspects": sorted(occupied)[:80],
        "need_count": 10,
    }

    try:
        raw = _chat_json(system, user_payload)
    except Exception as e:
        return {
            "ok": False,
            "llm_unavailable": True,
            "error": str(e),
            "scenario": "",
            "soft_aspects": [],
            "aspect_details": [],
            "rationale_by_name": {},
            "description_by_name": {},
        }

    scenario = str(raw.get("scenario") or "").strip()
    items = raw.get("soft_aspects") or raw.get("aspects") or []
    ordered: list[str] = []
    rationale_by_name: dict[str, str] = {}
    description_by_name: dict[str, str] = {}
    aspect_details: list[dict] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            name, rationale, desc = item, "", ""
        elif isinstance(item, dict):
            name = item.get("name") or item.get("aspect") or ""
            rationale = str(item.get("rationale") or item.get("why") or "").strip()
            desc = str(
                item.get("description") or item.get("definition") or rationale or ""
            ).strip()
        else:
            continue
        name = _norm_aspect(name)
        if not name or not _ASPECT_RE.match(name):
            continue
        if name in seen or name in occupied:
            continue
        seen.add(name)
        ordered.append(name)
        if rationale:
            rationale_by_name[name] = rationale[:180]
        if desc:
            description_by_name[name] = desc[:220]
        aspect_details.append(
            {
                "name": name,
                "description": description_by_name.get(name, ""),
                "rationale": rationale_by_name.get(name, ""),
            }
        )
        if len(ordered) >= 12:
            break

    return {
        "ok": True,
        "llm_unavailable": False,
        "scenario": scenario,
        "soft_aspects": ordered,
        "aspect_details": aspect_details,
        "rationale_by_name": rationale_by_name,
        "description_by_name": description_by_name,
        "excluded_overlap_count": len(occupied),
        "generation_mode": user_payload["generation_mode"],
    }


def _filter_evidence_fields(
    candidates: list[str], allowed: set[str]
) -> list[str]:
    out: list[str] = []
    for c in candidates or []:
        name = str(c or "").strip()
        if name in allowed and name not in out:
            out.append(name)
    return out


def _heuristic_evidence(
    aspect: str, columns: list[dict], description: str
) -> tuple[list[str], str]:
    """Weak lexical match for evidence fields when LLM omits them."""
    allowed = {str(c.get("name") or "") for c in columns if c.get("name")}
    tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", f"{aspect} {description}".lower()))
    hits: list[str] = []
    for col in allowed:
        parts = set(col.lower().replace("-", "_").split("_"))
        if parts & tokens:
            hits.append(col)
    if not hits:
        return [], "none"
    if len(hits) == 1:
        return hits[:3], "weak"
    return hits[:4], "weak"


def profile_soft_aspects(
    *,
    dataset_id: str,
    aspect_names: list[str],
    prior_descriptions: dict[str, str] | None = None,
    context: dict | None = None,
) -> dict[str, Any]:
    """Fill evidence_fields / instructions / modes for selected aspects.

    Does not redefine aspect meaning when prior_descriptions already exist
    (from suggest). User-added aspects without description get one here.
    """
    ctx = context or build_dataset_context(dataset_id)
    columns = list(ctx.get("columns") or [])
    allowed = {str(c.get("name") or "") for c in columns if c.get("name")}
    gen_mode_dataset = str(ctx.get("generation_mode") or "generic")
    prior_descriptions = prior_descriptions or {}
    names = [_norm_aspect(a) for a in aspect_names if _norm_aspect(a)]
    names = [a for a in names if _ASPECT_RE.match(a)]
    if not names:
        return {
            "ok": True,
            "profiles": [],
            "profile_hash": "",
            "llm_unavailable": False,
            "generation_mode": gen_mode_dataset,
        }

    col_summary = [
        {
            "name": c.get("name"),
            "semantic_type": c.get("semantic_type") or "",
            "unit": c.get("unit") or "",
            "description": (c.get("description") or "")[:120],
            "samples": (c.get("samples") or [])[:3],
            "derived_from": c.get("derived_from"),
        }
        for c in columns
        if c.get("name")
    ][:40]

    system = (
        "You profile soft text-generation aspects for a structured dataset. "
        "For each aspect return JSON: "
        '{"profiles":[{"name":"...", "description":"keep or refine short definition",'
        '"evidence_fields":["only exact column names from structured_columns"],'
        '"evidence_level":"none|weak|ok",'
        '"generation_mode":"evidence_grounded|synthetic",'
        '"generation_instruction":"how to write this soft angle; include limits",'
        '"warning":"optional risk note"}]} '
        "Rules: evidence_fields MUST be subset of provided column names (or empty). "
        "evidence_level=ok only if fields can support a factual soft claim; "
        "weak if only indirect; none if no support. "
        "If evidence_level is none or weak, generation_mode should usually be synthetic "
        "and instruction must say the evaluation is synthetic/demo — not a real measurement. "
        "If evidence is ok, generation_mode may be evidence_grounded and must not invent "
        "numbers not present in facts. Do not treat orientation alone as proof of good lighting."
    )
    user_payload = {
        "dataset_id": dataset_id,
        "label": ctx.get("label"),
        "entity_type": ctx.get("entity_type"),
        "description": (ctx.get("description") or "")[:600],
        "dataset_generation_mode": gen_mode_dataset,
        "structured_columns": col_summary,
        "aspects": [
            {
                "name": n,
                "description": prior_descriptions.get(n) or "",
            }
            for n in names
        ],
    }

    llm_profiles: dict[str, dict] = {}
    llm_unavailable = False
    err = None
    try:
        raw = _chat_json(system, user_payload)
        for item in raw.get("profiles") or []:
            if not isinstance(item, dict):
                continue
            name = _norm_aspect(item.get("name") or "")
            if name not in names:
                continue
            llm_profiles[name] = item
    except Exception as e:
        llm_unavailable = True
        err = str(e)

    profiles: list[dict] = []
    for name in names:
        prior = prior_descriptions.get(name) or ""
        item = llm_profiles.get(name) or {}
        desc = str(item.get("description") or prior or name.replace("_", " ")).strip()
        evidence = _filter_evidence_fields(
            list(item.get("evidence_fields") or []), allowed
        )
        level = str(item.get("evidence_level") or "").strip().lower()
        if level not in ("none", "weak", "ok"):
            if not evidence:
                heur_e, heur_l = _heuristic_evidence(name, columns, desc)
                evidence, level = heur_e, heur_l
            else:
                level = "weak" if len(evidence) <= 1 else "ok"
        mode = str(item.get("generation_mode") or "").strip().lower()
        if mode not in ("evidence_grounded", "synthetic"):
            mode = "evidence_grounded" if level == "ok" else "synthetic"
        # Safety: none evidence cannot claim grounded.
        if level == "none":
            mode = "synthetic"
        instruction = str(item.get("generation_instruction") or "").strip()
        if not instruction:
            if mode == "synthetic":
                instruction = (
                    f"Generate a reproducible synthetic evaluation of {desc}. "
                    "Do not claim it comes from a real measurement or unobserved field."
                )
            else:
                instruction = (
                    f"Describe {desc} only using provided entity facts and evidence fields "
                    f"{evidence}. Do not invent numeric specs."
                )
        warning = str(item.get("warning") or "").strip()
        if level in ("none", "weak") and not warning:
            warning = (
                "Limited or no structured evidence — synthetic soft evaluation only; "
                "do not present as measured fact."
            )
        profiles.append(
            {
                "name": name,
                "description": desc[:220],
                "evidence_fields": evidence,
                "evidence_level": level,
                "generation_mode": mode,
                "generation_instruction": instruction[:400],
                "warning": warning[:240],
            }
        )

    ph = profile_hash(profiles)
    return {
        "ok": True,
        "llm_unavailable": llm_unavailable,
        "error": err,
        "profiles": profiles,
        "profile_hash": ph,
        "generation_mode": gen_mode_dataset,
        "schema_fingerprint": ctx.get("schema_fingerprint") or "",
    }


def stable_synthetic_score(seed: int, entity_id: int, aspect: str) -> float:
    """Deterministic soft score in [0.22, 0.96] for synthetic phrasing.

    Mirrors extract-side stability idea (seed + entity + aspect) so the same
    entity keeps a consistent synthetic evaluation across regenerations with
    the same seed.
    """
    digest = hashlib.md5(
        f"{int(seed)}|{int(entity_id)}|{_norm_aspect(aspect)}".encode("utf-8")
    ).hexdigest()
    x = int(digest[:8], 16) / float(0xFFFFFFFF)
    return round(0.22 + 0.74 * x, 4)


def stable_synthetic_level(seed: int, entity_id: int, aspect: str) -> str:
    score = stable_synthetic_score(seed, entity_id, aspect)
    if score < 0.40:
        return "low"
    if score < 0.65:
        return "mid"
    return "high"
