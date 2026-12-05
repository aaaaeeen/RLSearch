"""
Step 6 schema-driven enrichment helpers (any dataset).

Text scores are not re-extracted: they come from the Step 4 anonymous matrix
(text_attribute_matrix_no_id.csv, produced by Step 3 extraction) via the matched
anonymous_text_id. The aspect set follows the text run's aspect_profiles.json, or the
matrix's own *_score columns when the run has no custom profile (e.g. vehicle mode).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

META_COLUMNS = {
    "id", "entity_id", "source_row", "text_id", "anonymous_text_id", "row_id",
    "matched_text_id", "matching_confidence", "candidate_rank", "tfidf_score",
}
SCORE_SUFFIXES = ("_score", "_confidence", "_observed", "_evidence")


def _label(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def aspect_set(text_run_dir: Path | None, matrix_cols: list[str]) -> list[dict[str, Any]]:
    """Aspects that this text run scored, with their origin (synthetic vs attribute-grounded)."""
    have = {c[: -len("_score")] for c in matrix_cols if c.endswith("_score")}
    out: list[dict[str, Any]] = []
    prof_path = Path(text_run_dir) / "aspect_profiles.json" if text_run_dir else None
    profiles: list[dict] = []
    if prof_path is not None and prof_path.is_file():
        try:
            profiles = json.loads(prof_path.read_text(encoding="utf-8")).get("profiles") or []
        except Exception:
            profiles = []
    for p in profiles:
        name = str(p.get("name") or "")
        if name not in have:
            continue
        mode = str(p.get("generation_mode") or "")
        level = str(p.get("evidence_level") or "")
        out.append(
            {
                "name": name,
                "label": _label(name),
                "description": p.get("description"),
                "generation_mode": mode or None,
                "evidence_level": level or None,
                "evidence_fields": list(p.get("evidence_fields") or []),
                "origin": (
                    "synthetic"
                    if mode == "synthetic" or level in ("none", "")
                    else "grounded_in_attributes"
                ),
                "aspect_source": "aspect_profiles",
            }
        )
    if not out:
        try:
            from extract_and_profile_attributes import ATTR_META
        except Exception:
            ATTR_META = {}
        for name in sorted(have):
            meta = ATTR_META.get(f"{name}_score") or {}
            out.append(
                {
                    "name": name,
                    "label": meta.get("label") or _label(name),
                    "description": None,
                    "generation_mode": None,
                    "evidence_level": None,
                    "evidence_fields": [],
                    "origin": "text_extracted",
                    "aspect_source": "matrix_columns",
                }
            )
    return out


def attach_scores(enriched: pd.DataFrame, matrix: pd.DataFrame, aspects: list[dict]) -> pd.DataFrame:
    """Join {aspect}_score/_confidence/_observed/_evidence by matched anonymous_text_id."""
    keep = ["anonymous_text_id"]
    for a in aspects:
        keep += [f"{a['name']}{s}" for s in SCORE_SUFFIXES if f"{a['name']}{s}" in matrix.columns]
    m = matrix[keep].drop_duplicates("anonymous_text_id").copy()
    m["anonymous_text_id"] = m["anonymous_text_id"].astype(str)
    drop = [
        c for c in enriched.columns
        if any(c.endswith(s) for s in SCORE_SUFFIXES)
        and c not in ("matching_confidence", "tfidf_score")
    ]
    out = enriched.drop(columns=drop, errors="ignore").copy()
    out["anonymous_text_id"] = out["anonymous_text_id"].astype("object")
    mask = out["anonymous_text_id"].notna()
    out.loc[mask, "anonymous_text_id"] = out.loc[mask, "anonymous_text_id"].astype(str)
    return out.merge(m, on="anonymous_text_id", how="left")


def to_long(enriched: pd.DataFrame, aspects: list[dict]) -> pd.DataFrame:
    rows = []
    for a in aspects:
        sc, cf, ev = f"{a['name']}_score", f"{a['name']}_confidence", f"{a['name']}_evidence"
        if sc not in enriched.columns:
            continue
        sub = enriched[pd.to_numeric(enriched[sc], errors="coerce").notna()]
        for r in sub.itertuples(index=False):
            d = r._asdict()
            rows.append(
                {
                    "entity_id": int(d["entity_id"]),
                    "attribute": sc,
                    "score": float(d[sc]),
                    "confidence": float(d.get(cf)) if pd.notna(d.get(cf)) else None,
                    "evidence_text": d.get(ev),
                }
            )
    return pd.DataFrame(rows, columns=["entity_id", "attribute", "score", "confidence", "evidence_text"])


def _norm_variance(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.clip(float(np.var(values)) / 0.25, 0.0, 1.0))


def _numeric_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    out = []
    for c in cols:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().mean() >= 0.5:
            out.append(c)
    return out


def _max_abs_corr(x: pd.Series, df: pd.DataFrame, others: list[str]) -> float:
    best = 0.0
    for c in others:
        y = pd.to_numeric(df[c], errors="coerce")
        m = x.notna() & y.notna()
        if m.sum() < 30 or x[m].nunique() < 2 or y[m].nunique() < 2:
            continue
        corr = float(np.corrcoef(x[m], y[m])[0, 1])
        if np.isfinite(corr):
            best = max(best, abs(corr))
    return best


def structured_columns(enriched: pd.DataFrame, core_attrs: list[str]) -> tuple[list[str], list[str]]:
    base = [
        c for c in enriched.columns
        if c not in META_COLUMNS
        and not c.startswith("_")
        and not any(c.endswith(s) for s in SCORE_SUFFIXES)
        and c not in (
            "description_text", "aspects", "prompt_version", "matching_reason",
            "match_strategy", "text_source", "missing_text",
        )
    ]
    core = [c for c in core_attrs if c in enriched.columns]
    extras = [c for c in _numeric_cols(enriched, base) if c not in core]
    return core, extras


def filter_only_columns(
    enriched: pd.DataFrame,
    core: list[str],
    extras: list[str],
    schema_columns: list[dict] | None = None,
) -> list[str]:
    """Nominal / filter_only structured columns: shrink the pool, never a linear utility dim."""
    blocked = set(core) | set(extras) | set(META_COLUMNS)
    blocked.update(
        {
            "description_text", "aspects", "prompt_version", "matching_reason",
            "match_strategy", "text_source", "missing_text", "make", "brand",
        }
    )
    named: list[str] = []
    for row in schema_columns or []:
        name = str(row.get("name") or "").strip()
        if not name or name not in enriched.columns or name in blocked:
            continue
        semantic = str(row.get("semantic_type") or row.get("field_type") or "").lower()
        role = str(row.get("role") or "").lower()
        if semantic == "nominal" or role == "filter_only":
            named.append(name)
    if named:
        return list(dict.fromkeys(named))
    # Fallback: non-numeric leftover structured columns (e.g. ukaudi model/transmission).
    out: list[str] = []
    numeric = set(_numeric_cols(enriched, list(enriched.columns)))
    for c in enriched.columns:
        if c in blocked or c in numeric or str(c).startswith("_"):
            continue
        if any(str(c).endswith(s) for s in SCORE_SUFFIXES):
            continue
        nuniq = int(enriched[c].nunique(dropna=True))
        if 2 <= nuniq <= max(80, int(len(enriched) * 0.5)):
            out.append(c)
    return out


def profile_filter_only(enriched: pd.DataFrame, names: list[str]) -> list[dict]:
    out: list[dict] = []
    n_pool = len(enriched)
    for c in names:
        if c not in enriched.columns:
            continue
        s = enriched[c]
        n_has = int(s.notna().sum())
        nuniq = int(s.nunique(dropna=True))
        out.append(
            {
                "name": c,
                "label": c,
                "type": "nominal",
                "source": "structured_original",
                "semantic_type": "nominal",
                "direction": None,
                "interpretability": "high",
                "coverage_pool": round(float(n_has / n_pool), 4) if n_pool else 0.0,
                "coverage_among_text": 1.0,
                "missing_rate_pool": round(float(1.0 - (n_has / n_pool)), 4) if n_pool else 1.0,
                "average_confidence": 1.0,
                "variance_normalized": None,
                "non_redundancy": None,
                "attribute_value_score": None,
                "eligible_for_rl": False,
                "display_only": False,
                "filter_only": True,
                "n_distinct_values": nuniq,
                "n_entities_with_score": n_has,
            }
        )
    return out


def profile_text_aspects(enriched: pd.DataFrame, aspects: list[dict], structured_numeric: list[str]) -> list[dict]:
    n_pool = len(enriched)
    n_text = int((~enriched["missing_text"]).sum()) if "missing_text" in enriched.columns else n_pool
    out = []
    for a in aspects:
        sc, cf = f"{a['name']}_score", f"{a['name']}_confidence"
        if sc not in enriched.columns:
            continue
        x = pd.to_numeric(enriched[sc], errors="coerce")
        has = x.notna()
        cov_pool = float(has.sum()) / n_pool if n_pool else 0.0
        cov_text = float(has.sum()) / n_text if n_text else 0.0
        conf = pd.to_numeric(enriched.get(cf), errors="coerce") if cf in enriched.columns else None
        avg_conf = float(conf[has].mean()) if conf is not None and has.any() else 0.0
        var_n = _norm_variance(x[has].to_numpy(dtype=float))
        non_red = float(np.clip(1.0 - _max_abs_corr(x, enriched, structured_numeric), 0.0, 1.0))
        eligible = cov_text >= 0.15 and avg_conf >= 0.68 and var_n >= 0.04 and non_red >= 0.40
        value = (0.40 + 0.60 * cov_text) * avg_conf * max(var_n, 1e-6) * non_red
        out.append(
            {
                "name": sc,
                "aspect": a["name"],
                "label": a["label"],
                "description": a.get("description"),
                "type": "numeric",
                "source": "extracted_from_description",
                "origin": a["origin"],
                "generation_mode": a.get("generation_mode"),
                "evidence_level": a.get("evidence_level"),
                "evidence_fields": a.get("evidence_fields"),
                "direction": "higher_better",
                "interpretability": "medium" if a["origin"] == "synthetic" else "high",
                "coverage_pool": round(cov_pool, 4),
                "coverage_among_text": round(cov_text, 4),
                "missing_rate_pool": round(1.0 - cov_pool, 4),
                "average_confidence": round(avg_conf, 4),
                "variance_normalized": round(var_n, 4),
                "non_redundancy": round(non_red, 4),
                "attribute_value_score": round(float(value), 6),
                "eligible_for_rl": bool(eligible),
                "recommended_eligible": bool(eligible),
                "display_only": False,
                "filter_only": False,
                "n_entities_with_score": int(has.sum()),
            }
        )
    return out


def profile_structured(
    enriched: pd.DataFrame, core: list[str], extras: list[str], directions: dict[str, str]
) -> list[dict]:
    out = []
    numeric_all = core + extras
    for c in extras:
        x = pd.to_numeric(enriched[c], errors="coerce")
        vals = x.dropna().to_numpy(dtype=float)
        var_n = (
            _norm_variance((vals - vals.min()) / (vals.max() - vals.min()))
            if len(vals) >= 2 and vals.max() > vals.min()
            else 0.0
        )
        non_red = float(np.clip(1.0 - _max_abs_corr(x, enriched, [o for o in numeric_all if o != c]), 0.0, 1.0))
        out.append(
            {
                "name": c,
                "label": c,
                "type": "numeric",
                "source": "structured_original",
                "direction": "higher_better",
                "direction_source": "default",
                "interpretability": "high",
                "coverage_pool": round(float(x.notna().mean()), 4),
                "coverage_among_text": 1.0,
                "missing_rate_pool": round(float(1.0 - x.notna().mean()), 4),
                "average_confidence": 1.0,
                "variance_normalized": round(var_n, 4),
                "non_redundancy": round(non_red, 4),
                "attribute_value_score": round(float(max(var_n, 1e-6) * non_red), 6),
                "eligible_for_rl": True,
                "display_only": False,
                "filter_only": False,
                "n_entities_with_score": int(x.notna().sum()),
            }
        )
    for c in core:
        d = str(directions.get(c) or "")
        out.append(
            {
                "name": c,
                "label": c,
                "type": "numeric",
                "source": "structured_original",
                "direction": "lower_better" if d.startswith("lower") else "higher_better",
                "direction_source": "core4_config",
                "interpretability": "high",
                "coverage_pool": 1.0,
                "coverage_among_text": 1.0,
                "missing_rate_pool": 0.0,
                "average_confidence": 1.0,
                "variance_normalized": None,
                "non_redundancy": None,
                "attribute_value_score": None,
                "eligible_for_rl": True,
                "display_only": False,
                "filter_only": False,
                "core_fixed": True,
                "n_entities_with_score": int(len(enriched)),
            }
        )
    out.append(
        {
            "name": "description_text",
            "label": "Generated description",
            "type": "text",
            "source": "llm_generated_synthetic",
            "direction": None,
            "interpretability": "high",
            "coverage_pool": None,
            "eligible_for_rl": False,
            "display_only": True,
            "filter_only": False,
            "attribute_value_score": None,
        }
    )
    return out


def recommend(profiles: list[dict], top_k: int) -> list[dict]:
    cands = [
        p for p in profiles
        if p.get("attribute_value_score") is not None
        and not p.get("core_fixed")
        and not p.get("filter_only")
        and p.get("type") == "numeric"
    ]
    return sorted(cands, key=lambda p: p["attribute_value_score"], reverse=True)[:top_k]
