"""
Weighted supplementary-attribute recommendation from attribute_catalog.json.

User sliders (0–100): coverage, confidence, variance, non_redundancy, interpretability.
Hard filters before ranking; Top-K returned with per-attribute reasons.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parent.parent
_NEWINPUT = _PROJECT / "input" / "newInput"
_CATALOG_PATH = _NEWINPUT / "attribute_catalog.json"

METRIC_KEYS = (
    "coverage",
    "confidence",
    "variance",
    "non_redundancy",
    "interpretability",
)

DEFAULT_SLIDERS = {
    "coverage": 20,
    "confidence": 25,
    "variance": 20,
    "non_redundancy": 25,
    "interpretability": 10,
}

# Hard gates (text coverage uses coverage_among_text; structured uses coverage_pool)
COVERAGE_TEXT_MIN = 0.15
COVERAGE_STRUCTURED_MIN = 0.30
CONFIDENCE_MIN = 0.60
VARIANCE_MIN = 0.04

# Soft training-quality notes (shown as UI remarks; do NOT hard-block selection)
COVERAGE_NOTE_LOW = 0.40
PRIOR_N_NOTE_LOW = 80
MISSING_POLICY_DEFAULT = "prior_fallback_confidence_weighted"

INTERPRETABILITY_MAP = {
    "high": 1.0,
    "medium": 0.7,
    "low": 0.4,
}

CLEAR_DIRECTIONS = {"higher_better", "lower_better"}

SLIDER_HINTS = {
    "coverage": {
        "label": "Coverage",
        "high": "Higher: prefer attributes with more complete values and fewer missing entries.",
        "low": "Lower: allow sparser but more distinctive attributes.",
    },
    "confidence": {
        "label": "Confidence",
        "high": "Higher: prefer attributes with clearer extraction evidence and higher confidence.",
        "low": "Lower: allow weaker evidence that may still be informative.",
    },
    "variance": {
        "label": "Discriminability",
        "high": "Higher: prefer attributes that separate cars more clearly.",
        "low": "Lower: allow attributes with milder score differences.",
    },
    "non_redundancy": {
        "label": "Complementarity",
        "high": "Higher: prefer attributes that add new information beyond original fields.",
        "low": "Lower: allow attributes related to mpg, mileage, price, etc.",
    },
    "interpretability": {
        "label": "Interpretability",
        "high": "Higher: prefer clear semantics that are easy to explain in the UI.",
        "low": "Lower: allow more technical attributes that are harder to explain.",
    },
}


def load_attribute_catalog(path: Path | None = None) -> dict:
    p = path or _CATALOG_PATH
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _interp_norm(val: Any) -> float:
    if val is None:
        return 0.5
    if isinstance(val, (int, float)):
        return float(max(0.0, min(1.0, val)))
    return INTERPRETABILITY_MAP.get(str(val).strip().lower(), 0.5)


def _is_text_source(source: str | None) -> bool:
    s = (source or "").lower()
    return "extract" in s or "text" in s or "description" in s


def _coverage_for(attr: dict) -> float:
    if _is_text_source(attr.get("source")):
        v = attr.get("coverage_among_text")
        if v is None:
            v = attr.get("coverage_pool")
    else:
        v = attr.get("coverage_pool")
        if v is None:
            v = attr.get("coverage_among_text")
    try:
        return float(v if v is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0


def _direction_clear(attr: dict) -> bool:
    d = attr.get("direction")
    return d in CLEAR_DIRECTIONS


def normalize_weights(sliders: dict | None) -> dict[str, float]:
    raw = dict(DEFAULT_SLIDERS)
    if isinstance(sliders, dict):
        for k in METRIC_KEYS:
            if k in sliders and sliders[k] is not None:
                try:
                    raw[k] = max(0.0, float(sliders[k]))
                except (TypeError, ValueError):
                    pass
    total = sum(raw.values())
    if total <= 1e-12:
        raw = dict(DEFAULT_SLIDERS)
        total = sum(raw.values())
    return {k: raw[k] / total for k in METRIC_KEYS}


def preference_summary(weights: dict[str, float], sliders: dict | None = None) -> str:
    ordered = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    top = [k for k, w in ordered if w > 0][:2]
    labels = {k: SLIDER_HINTS[k]["label"] for k in METRIC_KEYS}
    if not top:
        return (
            "Using default preferences: more weight on confidence and complementarity, "
            "with moderate coverage and discriminability."
        )
    if len(top) == 1:
        focus = labels[top[0]]
        return (
            f"You currently emphasize {focus}, so recommendations prioritize that metric; "
            "other metrics have lower weight and are relaxed."
        )
    a, b = labels[top[0]], labels[top[1]]
    cov_w = weights.get("coverage", 0)
    cov_note = (
        "Coverage is weighted highly, so more complete attributes are preferred."
        if cov_w >= 0.22
        else "Coverage is moderate, so limited missing values are acceptable."
        if cov_w >= 0.12
        else "Coverage weight is low, so sparser but more distinctive attributes are allowed."
    )
    return (
        f"You currently emphasize {a} and {b}, so attributes that score well on both are preferred; {cov_note}"
    )


def _prior_n_estimate(attr: dict, pool_rows: int | None) -> int | None:
    """Approximate observed count for a text score = coverage_pool * pool_rows."""
    if pool_rows is None or pool_rows <= 0:
        return None
    try:
        cov_pool = float(attr.get("coverage_pool") or 0.0)
    except (TypeError, ValueError):
        return None
    return int(round(cov_pool * pool_rows))


def _training_quality_notes(attr: dict, pool_rows: int | None = None) -> list[str]:
    """
    Soft remarks for the supplement picker. Never block selection.
    Flags low coverage / small prior_n so users know unmentioned cars
    will mostly sit at the attribute prior under prior-fallback export.
    """
    notes: list[str] = []
    is_text = _is_text_source(attr.get("source"))
    if not is_text and attr.get("name") not in ("mpg", "engineSize"):
        # Still allow notes on text-like scores by name
        if not str(attr.get("name") or "").endswith("_score"):
            return notes

    cov = _coverage_for(attr)
    prior_n = _prior_n_estimate(attr, pool_rows)
    if cov < COVERAGE_NOTE_LOW:
        notes.append(
            f"Note: coverage is low ({cov * 100:.0f}%). "
            "Unmentioned cars fall back to this attribute's data prior "
            "(median of observed scores); the dimension may weakly separate entities."
        )
    if prior_n is not None and prior_n < PRIOR_N_NOTE_LOW:
        notes.append(
            f"Note: only about {prior_n} entities have explicit text evidence "
            f"(prior_n < {PRIOR_N_NOTE_LOW}). Prefer as a soft signal; "
            "missing values use prior fallback, not deletion."
        )
    if notes:
        notes.append(
            "Missing-value policy: prior fallback + confidence weighting "
            "(not neutral 0.5; observed flag does not enter preference learning)."
        )
    return notes


def _passes_hard_filter(attr: dict) -> tuple[bool, str | None]:
    if attr.get("core_fixed"):
        return False, "core_fixed"
    if attr.get("display_only") or attr.get("type") == "text":
        return False, "display_only"
    name = attr.get("name")
    is_structured_extra = name in ("mpg", "engineSize") or (
        attr.get("source") == "structured_original" and not attr.get("core_fixed")
    )
    if attr.get("attribute_value_score") is None and not is_structured_extra:
        if attr.get("variance_normalized") is None and attr.get("average_confidence") is None:
            return False, "no_metrics"
    if not _direction_clear(attr):
        return False, "direction_unclear"
    if attr.get("eligible_for_rl") is False:
        return False, "not_eligible_for_rl"

    # Structured extras (mpg / engineSize) are always selectable candidates;
    # only soft-rank them — do not hard-drop for variance.
    if is_structured_extra:
        cov = _coverage_for(attr)
        if cov < COVERAGE_STRUCTURED_MIN:
            return False, "low_coverage"
        return True, None

    cov = _coverage_for(attr)
    is_text = _is_text_source(attr.get("source"))
    cov_min = COVERAGE_TEXT_MIN if is_text else COVERAGE_STRUCTURED_MIN
    if cov < cov_min:
        return False, "low_coverage"

    conf = float(attr.get("average_confidence") or 0.0)
    if conf < CONFIDENCE_MIN:
        return False, "low_confidence"

    var_n = attr.get("variance_normalized")
    if var_n is None:
        var_n = 0.0
    if float(var_n) < VARIANCE_MIN:
        return False, "low_variance"

    return True, None


def _metric_vector(attr: dict) -> dict[str, float]:
    return {
        "coverage": max(0.0, min(1.0, _coverage_for(attr))),
        "confidence": max(0.0, min(1.0, float(attr.get("average_confidence") or 0.0))),
        "variance": max(0.0, min(1.0, float(attr.get("variance_normalized") or 0.0))),
        "non_redundancy": max(0.0, min(1.0, float(attr.get("non_redundancy") or 0.0))),
        "interpretability": _interp_norm(attr.get("interpretability")),
    }


def _build_reason(attr: dict, metrics: dict[str, float], score: float) -> str:
    parts = []
    if metrics["coverage"] >= 0.5:
        parts.append("good coverage")
    elif metrics["coverage"] >= 0.2:
        parts.append("acceptable coverage")
    if metrics["confidence"] >= 0.75:
        parts.append("high extraction confidence")
    elif metrics["confidence"] >= 0.6:
        parts.append("reliable extraction")
    if metrics["variance"] >= 0.08:
        parts.append("strong discriminability")
    if metrics["non_redundancy"] >= 0.7:
        parts.append("complements original structured fields")
    elif metrics["non_redundancy"] >= 0.45:
        parts.append("adds some new information")
    if metrics["interpretability"] >= 0.9:
        parts.append("easy to explain")
    if not parts:
        parts.append("meets overall metric thresholds")
    return f"Score {score:.2f}: " + "; ".join(parts)


def _enrich_candidate(
    attr: dict,
    weights: dict[str, float],
    passed: bool,
    reject_reason: str | None,
    pool_rows: int | None = None,
) -> dict:
    metrics = _metric_vector(attr)
    score = sum(weights[k] * metrics[k] for k in METRIC_KEYS) if passed else None
    notes = _training_quality_notes(attr, pool_rows=pool_rows)
    prior_n = _prior_n_estimate(attr, pool_rows)
    out = {
        "name": attr.get("name"),
        "label": attr.get("label") or attr.get("name"),
        "source": attr.get("source"),
        "direction": attr.get("direction"),
        "interpretability": attr.get("interpretability"),
        "coverage_pool": attr.get("coverage_pool"),
        "coverage_among_text": attr.get("coverage_among_text"),
        "missing_rate_pool": attr.get("missing_rate_pool"),
        "average_confidence": attr.get("average_confidence"),
        "variance_normalized": attr.get("variance_normalized"),
        "non_redundancy": attr.get("non_redundancy"),
        "eligible_for_rl": attr.get("eligible_for_rl"),
        "metrics": {k: round(metrics[k], 4) for k in METRIC_KEYS},
        "recommend_score": round(float(score), 6) if score is not None else None,
        "passes_hard_filter": passed,
        "reject_reason": reject_reason,
        "is_text": _is_text_source(attr.get("source")),
        "is_structured_extra": attr.get("name") in ("mpg", "engineSize")
        or (attr.get("source") == "structured_original" and not attr.get("core_fixed")),
        "prior_n_estimate": prior_n,
        "training_notes": notes,
        "training_note": notes[0] if notes else None,
    }
    if passed and score is not None:
        out["reason"] = _build_reason(attr, metrics, float(score))
    return out


def recommend_supplements(
    sliders: dict | None = None,
    top_k: int = 3,
    catalog: dict | None = None,
    core_attributes: list | None = None,
    catalog_path: Path | None = None,
) -> dict:
    """
    Rank supplement candidates under user preference weights.
    Returns Top-K (eligible only), plus structured/text lists for UI.
    Pass catalog / core_attributes from the selected enhanced_run when available.
    """
    if catalog is not None:
        cat = catalog
    elif catalog_path is not None:
        cat = load_attribute_catalog(catalog_path)
    else:
        cat = load_attribute_catalog()
    attrs = list(cat.get("attributes") or [])
    core_block = {
        str(a).lower()
        for a in (
            core_attributes
            or cat.get("core_attributes")
            or cat.get("core_fixed_attributes")
            or ["year", "price", "mileage", "tax"]
        )
    }
    pool_rows = cat.get("pool_rows")
    try:
        pool_rows_i = int(pool_rows) if pool_rows is not None else None
    except (TypeError, ValueError):
        pool_rows_i = None
    weights = normalize_weights(sliders)
    raw_sliders = dict(DEFAULT_SLIDERS)
    if isinstance(sliders, dict):
        for k in METRIC_KEYS:
            if k in sliders and sliders[k] is not None:
                try:
                    raw_sliders[k] = max(0.0, float(sliders[k]))
                except (TypeError, ValueError):
                    pass

    scored: list[dict] = []
    filtered_out: list[dict] = []
    struct_names = set(cat.get("structured_extra_attributes") or ["mpg", "engineSize"])
    filter_names = {
        str(n)
        for n in (cat.get("filter_only_attributes") or [])
        if str(n).strip() and str(n).lower() not in core_block and str(n) not in struct_names
    }
    for a in attrs:
        name = str(a.get("name") or "")
        if a.get("core_fixed") or a.get("role") == "core" or name.lower() in core_block:
            continue
        if a.get("display_only") or a.get("type") == "text":
            continue
        if name in struct_names:
            pass
        elif a.get("filter_only") or a.get("role") == "filter_only" or a.get("type") == "nominal":
            if name:
                filter_names.add(name)
            continue
        name = a.get("name")
        if not name:
            continue
        # Only numeric supplement candidates from catalog lists or known extras
        text_names = set(cat.get("candidate_text_attributes") or [])
        if name not in text_names and name not in struct_names:
            continue

        ok, why = _passes_hard_filter(a)
        row = _enrich_candidate(a, weights, ok, why, pool_rows=pool_rows_i)
        if ok:
            scored.append(row)
        else:
            filtered_out.append(row)

    scored.sort(key=lambda r: r["recommend_score"] or 0.0, reverse=True)

    # Top-K is text-enhanced only; structured extras are always listed separately
    text_scored = [r for r in scored if r.get("is_text")]
    top = []
    for i, r in enumerate(text_scored[: max(1, int(top_k))]):
        item = dict(r)
        item["rank"] = i + 1
        top.append(item)

    structured = [
        r for r in scored + filtered_out
        if r.get("is_structured_extra")
    ]
    # unique by name, prefer scored version
    seen = set()
    structured_u = []
    for r in structured:
        if r["name"] in seen:
            continue
        seen.add(r["name"])
        structured_u.append(r)
    structured_u.sort(
        key=lambda r: (r["recommend_score"] is not None, r["recommend_score"] or 0.0),
        reverse=True,
    )

    text_all = [
        r for r in scored + filtered_out
        if r.get("is_text")
    ]
    seen_t = set()
    text_u = []
    for r in text_all:
        if r["name"] in seen_t:
            continue
        seen_t.add(r["name"])
        text_u.append(r)
    text_u.sort(
        key=lambda r: (r["recommend_score"] is not None, r["recommend_score"] or 0.0),
        reverse=True,
    )

    by_name = {str(a.get("name") or ""): a for a in attrs}
    filter_rows: list[dict] = []
    seen_f: set[str] = set()
    for name in filter_names:
        if not name or name in seen_f or str(name).lower() in core_block:
            continue
        seen_f.add(name)
        src = by_name.get(name) or {
            "name": name,
            "label": name,
            "type": "nominal",
            "source": "structured_original",
            "filter_only": True,
            "eligible_for_rl": False,
            "coverage_pool": 1.0,
            "average_confidence": 1.0,
        }
        nuniq = src.get("n_distinct_values")
        reason = "Nominal filter: shrinks the candidate set; not a linear utility dimension."
        if nuniq is not None:
            reason = f"{reason} {nuniq} distinct values in this pool."
        filter_rows.append(
            {
                "name": name,
                "label": src.get("label") or name,
                "source": src.get("source") or "structured_original",
                "type": "nominal",
                "filter_only": True,
                "eligible_for_rl": False,
                "n_distinct_values": nuniq,
                "coverage_pool": src.get("coverage_pool"),
                "metrics": {
                    "coverage": max(0.0, min(1.0, float(src.get("coverage_pool") or 0.0))),
                    "confidence": 1.0,
                    "variance": 0.0,
                    "non_redundancy": 0.0,
                    "interpretability": 1.0,
                },
                "recommend_score": None,
                "passes_hard_filter": True,
                "reject_reason": None,
                "is_text": False,
                "is_structured_extra": False,
                "is_filter_only": True,
                "reason": reason,
            }
        )

    return {
        "type": "attribute_recommend",
        "weights_normalized": {k: round(weights[k], 4) for k in METRIC_KEYS},
        "sliders": raw_sliders,
        "default_sliders": dict(DEFAULT_SLIDERS),
        "slider_hints": SLIDER_HINTS,
        "preference_summary": preference_summary(weights, raw_sliders),
        "hard_filters": {
            "coverage_text_min": COVERAGE_TEXT_MIN,
            "coverage_structured_min": COVERAGE_STRUCTURED_MIN,
            "average_confidence_min": CONFIDENCE_MIN,
            "variance_normalized_min": VARIANCE_MIN,
            "direction_clarity": True,
            "eligible_for_rl": True,
        },
        "soft_training_notes": {
            "coverage_note_below": COVERAGE_NOTE_LOW,
            "prior_n_note_below": PRIOR_N_NOTE_LOW,
            "missing_policy": MISSING_POLICY_DEFAULT,
            "note": (
                "Low coverage / small prior_n only appear as remarks in the picker; "
                "they do not block attribute selection. Export uses prior fallback."
            ),
        },
        "supplement_select_max": int(
            (cat.get("eligibility_rules") or {}).get("supplement_select_max", top_k)
        ),
        "core_attributes": list(
            core_attributes
            or cat.get("core_attributes")
            or cat.get("core_fixed_attributes")
            or ["year", "price", "mileage", "tax"]
        ),
        "structured_extra_attributes": [
            a
            for a in list(cat.get("structured_extra_attributes") or ["mpg", "engineSize"])
            if str(a).lower() not in core_block
        ],
        "filter_only_attributes": [
            a for a in (cat.get("filter_only_attributes") or list(filter_names))
            if str(a).lower() not in core_block
        ],
        "candidate_text_attributes": [
            a
            for a in list(cat.get("candidate_text_attributes") or [])
            if str(a).lower() not in core_block
        ],
        "recommended_top": top,
        "structured_candidates": [
            r for r in structured_u if str(r.get("name") or "").lower() not in core_block
        ],
        "filter_candidates": filter_rows,
        "text_candidates": [
            r for r in text_u if str(r.get("name") or "").lower() not in core_block
        ],
        "filtered_out_count": len(filtered_out),
        "catalog_available": bool(attrs),
    }


def build_export_recommend_meta(
    recommend_result: dict | None,
    selected_extras: list[str],
) -> dict:
    """Slice of recommendation state to persist in config.json / meta.json."""
    rr = recommend_result or {}
    notes_by_attr = {}
    for bucket in ("recommended_top", "text_candidates", "structured_candidates"):
        for t in rr.get(bucket) or []:
            name = t.get("name")
            if name and name in selected_extras:
                notes_by_attr[name] = t.get("training_notes") or []
    return {
        "core_attributes": rr.get("core_attributes") or ["year", "price", "mileage", "tax"],
        "candidate_supplementary_attributes": list(
            dict.fromkeys(
                list(rr.get("structured_extra_attributes") or [])
                + list(rr.get("candidate_text_attributes") or [])
            )
        ),
        "selected_supplementary_attributes": list(selected_extras),
        "attribute_recommendation_weights": rr.get("weights_normalized") or normalize_weights(None),
        "sliders": rr.get("sliders") or dict(DEFAULT_SLIDERS),
        "preference_summary": rr.get("preference_summary"),
        "recommended_top3": [
            {
                "attribute": t.get("name"),
                "score": t.get("recommend_score"),
                "reason": t.get("reason"),
                "source": t.get("source"),
                "training_notes": t.get("training_notes") or [],
            }
            for t in (rr.get("recommended_top") or [])[:3]
        ],
        "selected_training_notes": notes_by_attr,
        "missing_policy": MISSING_POLICY_DEFAULT,
        "confidence_threshold": CONFIDENCE_MIN,
        "coverage_threshold_text": COVERAGE_TEXT_MIN,
        "coverage_threshold_structured": COVERAGE_STRUCTURED_MIN,
        "soft_training_notes": rr.get("soft_training_notes"),
    }
