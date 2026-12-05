"""
P1 quality verification / explainability helpers.

Builds generation_verification_report, enriches extraction reports with
evidence examples, and post-processes matching quality artifacts.
Does not change Prepare Data main flow.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

OPENER_CLUE_KEYS = ["model", "year", "fuel", "transmission"]
ADDITIONAL_HARD_CLUE_KEYS = [
    "mileage_band",
    "price_band",
    "engine_size",
    "tax_band",
    "mpg_band",
    "running_cost",
]
HARD_CLUE_KEYS = OPENER_CLUE_KEYS + ADDITIONAL_HARD_CLUE_KEYS

HARD_CLUE_ALIASES = {
    "model": ("model", "model_clue"),
    "year": ("year", "year_clue"),
    "fuel": ("fuel", "fuelType", "fuel_type"),
    "transmission": ("transmission", "gear", "gearbox"),
    "mileage_band": ("mileage_band", "mileage", "odometer"),
    "price_band": ("price_band", "price", "budget"),
    "engine_size": ("engine_size", "engine", "engineSize"),
    "tax_band": ("tax_band", "tax"),
    "mpg_band": ("mpg_band", "mpg", "fuel_economy"),
    "running_cost": (
        "running_cost",
        "running_cost_level",
        "running-cost",
        "ownership",
    ),
}

_OPENER_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_OPENER_FUEL_RE = re.compile(
    r"\b(petrol|diesel|hybrid|electric|gasoline|plug-in)\b", re.I
)
_OPENER_TRANS_RE = re.compile(
    r"\b(manual|automatic|semi-?auto|semi automatic)\b", re.I
)
_OPENER_MODEL_RE = re.compile(
    r"\b(A[1-8]|Q[2-8]|TT|R8|RS[3-7]|S[3-5]|SQ[57])\b", re.I
)

HARD_DENSITY_EXPECTED = {
    "low": (1.0, 2.0),
    "medium": (2.0, 3.0),
    "high": (3.0, 5.0),
}

EXTRACT_LOW_CONF = 0.55
MATCH_LOW_CONF = 0.65
FOCUS_RATIO_TOL = 0.08  # ±8 percentage points (UI shows as ±8%)

# Bump when report semantics change so cached reports get rebuilt on preview.
VERIFICATION_REPORT_VERSION = 2

_VEHICLE_CLUE_KINDS = {
    "mileage_band",
    "engine_size",
    "tax_band",
    "mpg_band",
    "running_cost",
    "running_cost_level",
}


def _resolve_generation_mode(meta: dict, df: pd.DataFrame) -> str:
    mode = str(meta.get("generation_mode") or "").strip().lower()
    if mode in ("vehicle", "generic"):
        return mode
    if str(meta.get("dataset_id") or "") == "ukaudi":
        return "vehicle"
    if "listing_clues" in df.columns:
        kinds: set[str] = set()
        for v in df["listing_clues"].head(500):
            kinds.update(x.lower() for x in _split_pipe(v))
        if kinds & _VEHICLE_CLUE_KINDS:
            return "vehicle"
    return "generic"


def _split_pipe(v) -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [x.strip() for x in str(v).split("|") if x.strip()]


def _norm_aspect(a: str) -> str:
    k = str(a or "").strip().lower().replace(" ", "_")
    return {"family": "family_use", "tech": "technology", "family_score": "family_use"}.get(k, k)


def build_generation_verification_report(
    text_pool_csv: Path,
    generation_meta: dict | None = None,
    text_run_id: str | None = None,
) -> dict:
    """Derive verification stats from existing text_pool (+ meta). No regenerator."""
    meta = generation_meta or {}
    df = pd.read_csv(text_pool_csv)
    if "has_text_description" in df.columns:
        df = df[df["has_text_description"] == True].copy()
    n = len(df)
    hard_density = str(meta.get("hard_clue_density") or meta.get("hard_density") or "medium").lower()
    focus = [_norm_aspect(a) for a in (meta.get("focus_soft_clues") or meta.get("selected_soft_clues") or [])]
    focus_set = set(focus)
    configured_fr = float(meta.get("focus_ratio") if meta.get("focus_ratio") is not None else 0.8)
    mode = _resolve_generation_mode(meta, df)
    is_vehicle = mode == "vehicle"

    # Hard clues. Vehicle: fixed opener (model/year/fuel/transmission) + vehicle
    # listing_clues. Generic: whatever clue kinds this dataset's fields produced.
    opener_keys = OPENER_CLUE_KEYS if is_vehicle else []
    opener_counts = {k: 0 for k in opener_keys}
    add_counts: dict[str, int] = (
        {k: 0 for k in ADDITIONAL_HARD_CLUE_KEYS} if is_vehicle else {}
    )
    total_additional = 0
    text_col = (
        "description_text"
        if "description_text" in df.columns
        else ("generated_text" if "generated_text" in df.columns else None)
    )
    if n:
        for _, row in df.iterrows():
            kinds = {x.lower() for x in _split_pipe(row.get("listing_clues"))}
            if not is_vehicle:
                for k in kinds:
                    add_counts[k] = add_counts.get(k, 0) + 1
                total_additional += len(kinds)
                continue

            text = str(row.get(text_col) or "") if text_col else ""
            if _OPENER_MODEL_RE.search(text) or re.search(r"\bAudi\b", text, re.I):
                opener_counts["model"] += 1
            if _OPENER_YEAR_RE.search(text):
                opener_counts["year"] += 1
            if _OPENER_FUEL_RE.search(text):
                opener_counts["fuel"] += 1
            if _OPENER_TRANS_RE.search(text):
                opener_counts["transmission"] += 1

            hit_add = 0
            for key in ADDITIONAL_HARD_CLUE_KEYS:
                aliases = HARD_CLUE_ALIASES.get(key, (key,))
                if any(
                    a.lower() in kinds or any(a.lower() in k for k in kinds)
                    for a in aliases
                ):
                    add_counts[key] += 1
                    hit_add += 1
            total_additional += hit_add

    opener_cov = {
        k: round(opener_counts[k] / n, 4) if n else 0.0 for k in opener_keys
    }
    add_keys = (
        ADDITIONAL_HARD_CLUE_KEYS
        if is_vehicle
        else sorted(add_counts, key=lambda k: (-add_counts[k], k))
    )
    additional_cov = {
        k: round(add_counts.get(k, 0) / n, 4) if n else 0.0 for k in add_keys
    }
    # density setting controls *additional* listing clues (opener is always present)
    avg_hard = round(total_additional / n, 4) if n else 0.0
    avg_opener = (
        round(sum(opener_counts.values()) / n, 4) if n else 0.0
    )
    hard_cov: dict[str, Any] = {
        **opener_cov,
        **additional_cov,
        "opener_clues": opener_cov,
        "additional_hard_clues": additional_cov,
        "avg_opener_clues_per_text": avg_opener,
        "avg_hard_clues_per_text": avg_hard,
        "avg_additional_hard_clues_per_text": avg_hard,
        "note": (
            "Opener clues (model/year/fuel/transmission) come from the listing opener. "
            "Additional hard clues come from listing_clues sampled by hard_density."
            if is_vehicle
            else "Hard clues are sampled by hard_density from this dataset's included "
            "structured fields; no fixed domain opener is required."
        ),
    }
    lo, hi = HARD_DENSITY_EXPECTED.get(hard_density, (2.0, 3.0))
    hard_status = "pass"
    warnings: list[str] = []
    if hard_density == "high" and avg_hard < 2.5:
        hard_status = "warning"
        warnings.append(
            f"Hard clue density is set to High, but avg additional hard clues per text is only {avg_hard}."
        )
    elif hard_density == "medium" and avg_hard < 1.5:
        hard_status = "warning"
        warnings.append(
            f"Hard clue density is Medium, but avg additional hard clues per text is only {avg_hard}."
        )
    elif hard_density == "low" and avg_hard > 3.5:
        hard_status = "warning"
        warnings.append(
            f"Hard clue density is Low, but avg additional hard clues per text is {avg_hard} (higher than expected)."
        )
    hard_cov["status"] = hard_status
    hard_cov["expected_avg_range"] = [lo, hi]

    # Soft clue mentions (for focus check + ratio; detail table stays in Step3 D)
    aspect_mentions: dict[str, int] = {}
    focus_mentions = 0
    background_mentions = 0
    focus_observed: set[str] = set()
    background_observed: set[str] = set()
    if n and "aspects" in df.columns:
        for _, row in df.iterrows():
            aspects = [_norm_aspect(a) for a in _split_pipe(row.get("aspects"))]
            sources = (
                _split_pipe(row.get("aspect_sources"))
                if "aspect_sources" in df.columns
                else []
            )
            for j, asp in enumerate(aspects):
                aspect_mentions[asp] = aspect_mentions.get(asp, 0) + 1
                src = (
                    sources[j].lower()
                    if j < len(sources)
                    else ("focus" if asp in focus_set else "background")
                )
                if src == "focus" or (not sources and asp in focus_set):
                    focus_mentions += 1
                    focus_observed.add(asp)
                else:
                    background_mentions += 1
                    background_observed.add(asp)

    soft_dist = []
    for asp, cnt in sorted(aspect_mentions.items(), key=lambda x: (-x[1], x[0])):
        src = "focus" if asp in focus_set else "background"
        soft_dist.append(
            {
                "aspect": asp,
                "source": src,
                "selected_by_user": asp in focus_set,
                "mentioned_count": int(cnt),
                "coverage": round(cnt / n, 4) if n else 0.0,
            }
        )

    focus_selected_n = len(focus_set)
    focus_observed_n = len(focus_set & focus_observed) if focus_set else 0
    focus_rows = [r for r in soft_dist if r["source"] == "focus"]
    bg_rows = [r for r in soft_dist if r["source"] == "background"]
    top_focus = focus_rows[0] if focus_rows else None
    top_bg = bg_rows[0] if bg_rows else None
    focus_check_status = "pass"
    if focus_selected_n and focus_observed_n < focus_selected_n:
        focus_check_status = "warning"
        warnings.append(
            f"Only {focus_observed_n}/{focus_selected_n} selected focus aspects appear in generated texts."
        )
    # concentration: top focus share among focus mentions
    focus_total_cnt = sum(int(r["mentioned_count"]) for r in focus_rows) or 0
    top_focus_share = (
        round(int(top_focus["mentioned_count"]) / focus_total_cnt, 4)
        if top_focus and focus_total_cnt
        else None
    )
    strong_attrs = [r for r in focus_rows if float(r.get("coverage") or 0) >= 0.35][:5]
    weak_focus = [r for r in focus_rows if float(r.get("coverage") or 0) < 0.25]
    sparse_bg = [r for r in bg_rows if float(r.get("coverage") or 0) < 0.15][:5]

    focus_coverage_check = {
        "focus_aspects_selected": focus_selected_n,
        "focus_aspects_selected_list": sorted(focus_set),
        "focus_aspects_observed": focus_observed_n,
        "background_aspects_observed": len(background_observed),
        "top_focus_aspect": (top_focus or {}).get("aspect"),
        "top_focus_coverage": (top_focus or {}).get("coverage"),
        "top_focus_share_among_focus": top_focus_share,
        "top_background_aspect": (top_bg or {}).get("aspect"),
        "top_background_coverage": (top_bg or {}).get("coverage"),
        "status": focus_check_status,
        "summary": (
            f"All {focus_selected_n} selected focus aspects appear in generated texts."
            if focus_selected_n and focus_observed_n == focus_selected_n
            else f"{focus_observed_n}/{focus_selected_n} selected focus aspects appear in generated texts."
        ),
    }

    total_mentions = focus_mentions + background_mentions
    actual_fr = round(focus_mentions / total_mentions, 4) if total_mentions else None
    actual_br = round(background_mentions / total_mentions, 4) if total_mentions else None
    ratio_delta_signed = (
        round((actual_fr or 0) - configured_fr, 4) if actual_fr is not None else None
    )
    ratio_delta = (
        round(abs(ratio_delta_signed), 4) if ratio_delta_signed is not None else None
    )
    ratio_status = "pass"
    if configured_fr >= 0.999 and (actual_br or 0) > 0:
        ratio_status = "fail"
        warnings.append(
            "Focus priority is 100%, but background aspects were generated. Please check generation constraints."
        )
    elif actual_fr is not None and ratio_delta is not None and ratio_delta > FOCUS_RATIO_TOL:
        ratio_status = "warning"
        warnings.append(
            f"Configured focus ratio {configured_fr} vs actual {actual_fr} "
            f"(delta {ratio_delta_signed}, tolerance ±{FOCUS_RATIO_TOL})."
        )

    # --- Quality judgments for UI (conclusion / impact / recommendation) ---
    if is_vehicle:
        matching_readiness = _vehicle_matching_readiness(
            avg_hard, opener_cov, additional_cov, hard_status
        )
    else:
        matching_readiness = _generic_matching_readiness(
            avg_hard, additional_cov, hard_status
        )
    match_status = matching_readiness["status"]

    # Attribute readiness
    if focus_observed_n < max(1, focus_selected_n):
        attr_status = "weak"
        attr_label = "Incomplete focus coverage"
    elif top_focus_share is not None and top_focus_share >= 0.45 and len(strong_attrs) < 3:
        attr_status = "warning"
        attr_label = "Focus covered, but concentrated"
    elif len(strong_attrs) >= 3:
        attr_status = "good"
        attr_label = "Good for focus attributes"
    else:
        attr_status = "warning"
        attr_label = "Focus present, coverage uneven"

    strong_lines = [
        f"{r['aspect']}: {float(r['coverage']) * 100:.1f}%" for r in strong_attrs
    ]
    sparse_lines = [
        f"{r['aspect']}: {float(r['coverage']) * 100:.1f}%"
        for r in (sparse_bg or bg_rows[:3])
    ]
    if weak_focus:
        sparse_lines = [
            f"{r['aspect']}: {float(r['coverage']) * 100:.1f}% (focus, still sparse)"
            for r in weak_focus
        ] + sparse_lines

    attr_interp = (
        "This generation is best suited to enhance "
        + (", ".join(r["aspect"] for r in strong_attrs) if strong_attrs else "observed focus attributes")
        + "; background attributes are display-only and should not enter Query Config by default."
    )
    if attr_status == "weak":
        attr_rec = (
            "Some focus aspects are missing — check soft-clue config and re-run before Step 6."
        )
    elif attr_status == "warning" and top_focus_share and top_focus_share >= 0.45:
        attr_rec = (
            f"Focus aspects are overly concentrated on {(top_focus or {}).get('aspect')}. "
            "For more balanced focus, raise soft clues per text or adjust focus-list weights."
        )
    else:
        attr_rec = (
            "Focus attributes are good enhancement candidates; background should not enter "
            "Query Config by default."
        )

    attribute_readiness = {
        "status": attr_status,
        "label": attr_label,
        "strong_attributes": strong_lines,
        "sparse_attributes": sparse_lines[:6],
        "interpretation": attr_interp,
        "recommendation": attr_rec,
        "focus_observed": f"{focus_observed_n} / {focus_selected_n}" if focus_selected_n else "—",
    }

    # Focus distribution
    dist_status = ratio_status if ratio_status != "fail" else "fail"
    if dist_status == "pass":
        dist_label = "Within tolerance"
        dist_meaning = (
            "Actual focus share is close to config. Focus/background opportunity roughly "
            "matches the setting."
        )
        dist_action = "Keep this run and continue to Step 4/5."
    elif dist_status == "fail":
        dist_label = "Constraint violated"
        dist_meaning = (
            "Config asked for focus-only, but background still appeared — generation "
            "constraints did not fully apply."
        )
        dist_action = "Check focus priority=100% generation constraints and re-run."
    elif ratio_delta_signed is not None and ratio_delta_signed > 0:
        dist_label = "Focus is stronger than configured"
        dist_meaning = (
            "Texts concentrate more on focus aspects than expected — higher focus coverage, "
            "less background opportunity."
        )
        dist_action = (
            "To emphasize focus attributes: keep this run. For more balanced background: "
            "lower focus priority to 70% or raise soft clues per text."
        )
    else:
        dist_label = "Focus is weaker than configured"
        dist_meaning = (
            "Actual focus share is below config; background took more space and focus "
            "attributes may be thinner than expected."
        )
        dist_action = (
            "To emphasize focus attributes, raise focus priority or reduce background "
            "sampling in soft clues per text."
        )

    focus_distribution = {
        "status": dist_status,
        "label": dist_label,
        "configured_focus_ratio": configured_fr,
        "actual_focus_ratio": actual_fr,
        "actual_background_ratio": actual_br,
        "tolerance": FOCUS_RATIO_TOL,
        "ratio_delta_signed": ratio_delta_signed,
        "meaning": dist_meaning,
        "suggested_action": dist_action,
    }

    # Overall verdict
    ranks = {"good": 0, "pass": 0, "warning": 1, "usable_with_gaps": 1, "weak": 2, "fail": 3}
    worst = max(
        ranks.get(match_status, 1),
        ranks.get(attr_status, 1),
        ranks.get(dist_status, 1),
    )
    if worst >= 3 or match_status == "weak" or attr_status == "weak":
        verdict_key = "rerun_recommended"
        verdict_label = "Rerun recommended"
        verdict_summary = (
            "This text run has weak hard clues or incomplete focus coverage. Adjust "
            "parameters and re-run before Step 4/5."
        )
    elif worst >= 1:
        verdict_key = "usable_with_warning"
        skew = ""
        focus_skew = False
        if dist_status == "warning" and ratio_delta_signed and ratio_delta_signed > 0:
            focus_skew = True
            skew = (
                f"but actual focus share is {actual_fr * 100:.0f}%, above the configured "
                f"{configured_fr * 100:.0f}%, so texts lean slightly toward focus aspects "
                "and background aspects are sparser."
            )
        elif dist_status == "warning":
            skew = (
                f"but actual focus share is {actual_fr * 100:.0f}%, below the configured "
                f"{configured_fr * 100:.0f}%; focus attributes may be thinner than expected."
            )
        else:
            skew = (
                "Some clue/attribute coverage gaps remain — watch them in later steps."
            )
        verdict_label = (
            "Usable, with minor focus skew" if focus_skew else "Usable, with warnings"
        )
        if dist_status == "warning" and ratio_delta_signed and ratio_delta_signed > 0:
            verdict_label = "Usable, with minor focus skew"
        verdict_summary = (
            f"This text run can proceed to Step 4/5."
            f"{' Texts include enough hard clues for entity matching;' if match_status != 'weak' else ''}"
            f"{' all focus aspects are covered;' if focus_observed_n == focus_selected_n and focus_selected_n else ''}"
            f" {skew}"
        )
    else:
        verdict_key = "usable"
        verdict_label = "Usable"
        verdict_summary = (
            "This text run can proceed to Step 4/5. Hard clues are sufficient, focus "
            "coverage is good, and focus/background mix is within tolerance."
        )

    quality_check = {
        "overall_verdict": {
            "key": verdict_key,
            "label": verdict_label,
            "summary": verdict_summary,
        },
        "matching_readiness": matching_readiness,
        "attribute_readiness": attribute_readiness,
        "focus_distribution": focus_distribution,
    }

    return {
        "report_version": VERIFICATION_REPORT_VERSION,
        "generation_mode": mode,
        "text_run_id": text_run_id or meta.get("text_run_id"),
        "executor": meta.get("executor") or "llm",
        "reason_source": "heuristic",
        "hard_clue_density": hard_density,
        "hard_clue_coverage": hard_cov,
        "soft_clue_distribution": soft_dist,
        "focus_coverage_check": focus_coverage_check,
        "focus_background_ratio": {
            "configured_focus_ratio": configured_fr,
            "actual_focus_ratio": actual_fr,
            "actual_background_ratio": actual_br,
            "focus_mentions": int(focus_mentions),
            "background_mentions": int(background_mentions),
            "ratio_delta": ratio_delta,
            "ratio_delta_signed": ratio_delta_signed,
            "tolerance": FOCUS_RATIO_TOL,
            "status": ratio_status,
        },
        "quality_check": quality_check,
        "warnings": warnings,
    }


def _vehicle_matching_readiness(
    avg_hard: float,
    opener_cov: dict[str, float],
    additional_cov: dict[str, float],
    hard_status: str,
) -> dict:
    mile_cov = float(additional_cov.get("mileage_band") or 0)
    price_cov = float(additional_cov.get("price_band") or 0)
    engine_cov = float(additional_cov.get("engine_size") or 0)
    opener_ok = all(float(opener_cov.get(k) or 0) >= 0.95 for k in OPENER_CLUE_KEYS)

    if avg_hard < 1.2 or not opener_ok or (mile_cov < 0.4 and price_cov < 0.4):
        status, label = "weak", "Weak"
    elif avg_hard > 4.5:
        status, label = "warning", "Usable, but dense"
    elif hard_status == "warning" or mile_cov < 0.55 or price_cov < 0.55:
        status, label = "warning", "Usable, with gaps"
    else:
        status, label = "good", "Good"

    why = [
        f"Each text averages {avg_hard:.2f} additional hard clue(s).",
        (
            "model / year / fuel / transmission appear stably in the opener."
            if opener_ok
            else "Opener coverage for model / year / fuel / transmission is incomplete."
        ),
        f"mileage_band coverage {mile_cov * 100:.0f}%, price_band coverage {price_cov * 100:.0f}%.",
        f"engine_size coverage {engine_cov * 100:.0f}%; useful as an auxiliary clue.",
    ]
    issues = []
    for key in ("tax_band", "mpg_band", "running_cost"):
        if float(additional_cov.get(key) or 0) < 0.35:
            issues.append(
                f"{key} coverage is low; limited help distinguishing near-duplicate vehicles."
            )
    if avg_hard > 4.5:
        issues.append(
            "Too many additional hard clues — texts may be overly “leaky”; matching becomes "
            "easier but less natural."
        )
    if avg_hard < 1.5:
        issues.append(
            "Too few additional hard clues — Step 5 may struggle to separate near-duplicate vehicles."
        )

    if status == "weak":
        rec = "Raise hard density or mileage/price clue sampling before Step 4/5."
    elif status == "warning":
        rec = (
            "Current config can enter Step 4/5. If Step 5 still has many near-duplicate "
            "mismatches, raise hard density or mileage/price clue rates."
        )
    else:
        rec = "Current config can proceed to Step 4/5."
    return {
        "status": status,
        "label": label,
        "why": why,
        "potential_issues": issues,
        "recommendation": rec,
    }


def _generic_matching_readiness(
    avg_hard: float,
    additional_cov: dict[str, float],
    hard_status: str,
) -> dict:
    ranked = sorted(additional_cov.items(), key=lambda kv: (-kv[1], kv[0]))
    used = [(k, c) for k, c in ranked if c > 0]
    best = used[0][1] if used else 0.0

    if avg_hard < 1.0 or not used:
        status, label = "weak", "Weak"
    elif avg_hard > 4.5:
        status, label = "warning", "Usable, but dense"
    elif hard_status == "warning" or len(used) < 2 or best < 0.3:
        status, label = "warning", "Usable, with gaps"
    else:
        status, label = "good", "Good"

    top_line = ", ".join(f"{k} {c * 100:.0f}%" for k, c in used[:5]) or "none"
    why = [
        f"Each text averages {avg_hard:.2f} structured hard clue(s) drawn from this "
        "dataset's own fields.",
        f"{len(used)} distinct hard-clue field(s) appear across texts: {top_line}.",
        "No domain-specific opener is required; entity identity comes from the "
        "dataset's included columns.",
    ]
    issues = []
    rare = [(k, c) for k, c in used if c < 0.15][:3]
    for k, c in rare:
        issues.append(
            f"{k} appears in only {c * 100:.0f}% of texts; limited help distinguishing "
            "near-duplicate entities."
        )
    if len(used) == 1:
        issues.append(
            "Only one hard-clue field is used — entities that share its value will be "
            "hard to separate in Step 5."
        )
    if avg_hard > 4.5:
        issues.append(
            "Too many hard clues — texts may be overly “leaky”; matching becomes easier "
            "but less natural."
        )
    if avg_hard < 1.5:
        issues.append(
            "Few hard clues per text — Step 5 may struggle to separate near-duplicate entities."
        )

    if status == "weak":
        rec = (
            "Raise hard clue density before Step 4/5 so each text carries more "
            "distinguishing structured facts."
        )
    elif status == "warning":
        rec = (
            "Current config can enter Step 4/5. If Step 5 still has many near-duplicate "
            "mismatches, raise hard clue density."
        )
    else:
        rec = "Current config can proceed to Step 4/5."
    return {
        "status": status,
        "label": label,
        "why": why,
        "potential_issues": issues,
        "recommendation": rec,
    }


def enrich_extraction_report(
    report: dict,
    matrix_csv: Path | None,
    text_pool_csv: Path | None = None,
    generation_meta: dict | None = None,
    low_conf_threshold: float = EXTRACT_LOW_CONF,
    examples_per_attr: int = 3,
) -> dict:
    """Add evidence_examples / low_confidence_count / usable; keep score semantics."""
    meta = generation_meta or {}
    focus = {_norm_aspect(a) for a in (meta.get("focus_soft_clues") or meta.get("selected_soft_clues") or [])}
    out = dict(report or {})
    out["confidence_thresholds"] = {
        "high": 0.75,
        "medium": low_conf_threshold,
        "low": low_conf_threshold,
    }
    out["executor"] = meta.get("executor") or out.get("executor") or "llm"
    out["reason_source"] = "heuristic"

    attrs = dict(out.get("attributes") or {})
    # normalize keys without _score for UI convenience while keeping originals
    if matrix_csv is None or not Path(matrix_csv).is_file():
        out["attributes"] = attrs
        return out

    wide = pd.read_csv(matrix_csv)
    source_by_eid: dict[int, dict[str, str]] = {}
    if text_pool_csv and Path(text_pool_csv).is_file():
        tdf = pd.read_csv(text_pool_csv)
        if "aspects" in tdf.columns and "aspect_sources" in tdf.columns:
            for _, row in tdf.iterrows():
                try:
                    eid = int(row["entity_id"])
                except Exception:
                    continue
                aspects = [_norm_aspect(a) for a in _split_pipe(row.get("aspects"))]
                sources = _split_pipe(row.get("aspect_sources"))
                source_by_eid[eid] = {
                    aspects[j]: (sources[j] if j < len(sources) else "background")
                    for j in range(len(aspects))
                }

    score_cols = [c for c in wide.columns if c.endswith("_score")]
    for score_c in score_cols:
        base = score_c.replace("_score", "")
        conf_c = f"{base}_confidence"
        evid_c = f"{base}_evidence"
        tid_c = "text_id" if "text_id" in wide.columns else None
        conf = pd.to_numeric(wide[conf_c], errors="coerce") if conf_c in wide.columns else pd.Series([np.nan] * len(wide))
        score = pd.to_numeric(wide[score_c], errors="coerce")
        observed = score.notna()
        low_mask = observed & conf.notna() & (conf < low_conf_threshold)
        low_count = int(low_mask.sum())
        avg_conf = float(conf[observed].mean()) if int(observed.sum()) else None

        examples = []
        if evid_c in wide.columns:
            cand = wide.loc[observed & wide[evid_c].notna()].copy()
            if conf_c in cand.columns:
                cand = cand.sort_values(conf_c, ascending=False)
            for _, row in cand.head(examples_per_attr).iterrows():
                eid = int(row["entity_id"]) if "entity_id" in row and pd.notna(row["entity_id"]) else None
                aspect_key = _norm_aspect(base)
                src = "focus" if aspect_key in focus or aspect_key.replace("_use", "") in focus else "background"
                if eid is not None and eid in source_by_eid:
                    src = source_by_eid[eid].get(aspect_key) or source_by_eid[eid].get(base) or src
                examples.append(
                    {
                        "text_id": str(row[tid_c]) if tid_c and pd.notna(row.get(tid_c)) else (f"TXT_{eid:06d}" if eid is not None else None),
                        "entity_id": eid,
                        "score": None if pd.isna(row[score_c]) else round(float(row[score_c]), 4),
                        "confidence": None if conf_c not in row or pd.isna(row[conf_c]) else round(float(row[conf_c]), 4),
                        "evidence": str(row[evid_c]) if pd.notna(row[evid_c]) else "",
                        "source": src,
                    }
                )

        aspect_key = base if base in attrs else score_c
        # also store under short name without _score
        short = base
        block = dict(attrs.get(aspect_key) or attrs.get(score_c) or {})
        block.update(
            {
                "coverage": block.get("coverage")
                if block.get("coverage") is not None
                else round(float(observed.mean()), 4),
                "avg_confidence": round(avg_conf, 4) if avg_conf is not None else block.get("avg_confidence"),
                "observed_count": block.get("observed_count")
                if block.get("observed_count") is not None
                else int(observed.sum()),
                "low_confidence_count": low_count,
                "usable": bool((avg_conf or 0) >= low_conf_threshold and float(observed.mean() or 0) > 0),
                "source": "focus" if _norm_aspect(base) in focus or base in {"economy", "comfort", "family", "maintenance", "condition", "family_use"} and _norm_aspect(base) in focus else (
                    "focus" if _norm_aspect(base) in focus else "background"
                ),
                "evidence_examples": examples,
            }
        )
        # fix source properly
        block["source"] = "focus" if _norm_aspect(base) in focus else "background"
        attrs[score_c] = block
        attrs[short] = block

    out["attributes"] = attrs
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_matching_quality_artifacts(
    matching_run_dir: Path,
    *,
    pilot_dir: Path | None = None,
    deid_run_dir: Path | None = None,
    matching_run_id: str | None = None,
    low_conf_threshold: float = MATCH_LOW_CONF,
) -> dict:
    """
    Enrich matched_pairs_final and write:
      confidence_distribution.json
      wrong_examples.json (only if gold available)
      low_confidence_pairs.csv
    """
    mrd = Path(matching_run_dir)
    mrd.mkdir(parents=True, exist_ok=True)
    run_id = matching_run_id or mrd.name

    pairs_path = mrd / "matched_pairs_final.csv"
    if not pairs_path.is_file() and pilot_dir:
        alt = Path(pilot_dir) / "matched_pairs_final.csv"
        if alt.is_file():
            pairs_path = alt

    if not pairs_path.is_file():
        return {"ok": False, "error": "matched_pairs_final.csv missing"}

    pairs = pd.read_csv(pairs_path)

    # Normalize column names
    rename = {}
    if "entity_id" not in pairs.columns and "ltable_id" in pairs.columns:
        rename["ltable_id"] = "left_row_id"
    if "anonymous_text_id" not in pairs.columns and "rtable_id" in pairs.columns:
        rename["rtable_id"] = "right_row_id"
    if rename:
        pairs = pairs.rename(columns=rename)

    # Map row ids → entity_id / anonymous_text_id when possible
    left_df = None
    right_df = None
    for base in [mrd, Path(pilot_dir) if pilot_dir else None, Path(deid_run_dir) if deid_run_dir else None]:
        if base is None:
            continue
        for name in ("structured_left.csv", "structured.csv", "structured_with_gold.csv"):
            p = base / name
            if p.is_file() and left_df is None:
                left_df = pd.read_csv(p)
        for name in (
            "right_text_no_id_shuffled.csv",
            "text_no_id_shuffled.csv",
            "gold_text.csv",
        ):
            p = base / name
            if p.is_file() and right_df is None:
                right_df = pd.read_csv(p)

    # Prefer ground_truth entity_id map when structured left has only row ids
    gt_entity_by_left = None
    for base in [mrd, Path(pilot_dir) if pilot_dir else None, Path(deid_run_dir) if deid_run_dir else None]:
        if base is None:
            continue
        gtp = base / "ground_truth.csv"
        if gtp.is_file():
            try:
                gtdf = pd.read_csv(gtp)
                if "ltable_id" in gtdf.columns and "entity_id" in gtdf.columns:
                    gt_entity_by_left = {
                        int(r.ltable_id): int(r.entity_id)
                        for r in gtdf.itertuples(index=False)
                        if pd.notna(r.ltable_id) and pd.notna(r.entity_id)
                    }
                    break
            except Exception:
                pass

    if "entity_id" not in pairs.columns:
        if gt_entity_by_left is not None and "left_row_id" in pairs.columns:
            pairs["entity_id"] = pairs["left_row_id"].map(
                lambda i: gt_entity_by_left.get(int(i)) if pd.notna(i) else None
            )
        elif left_df is not None and "entity_id" in left_df.columns and "left_row_id" in pairs.columns:
            pairs["entity_id"] = pairs["left_row_id"].map(
                lambda i: int(left_df.iloc[int(i)]["entity_id"])
                if pd.notna(i) and 0 <= int(i) < len(left_df)
                else None
            )
        elif "left_row_id" in pairs.columns:
            pairs["entity_id"] = pairs["left_row_id"]

    if "anonymous_text_id" not in pairs.columns:
        if right_df is not None and "anonymous_text_id" in right_df.columns and "right_row_id" in pairs.columns:
            pairs["anonymous_text_id"] = pairs["right_row_id"].map(
                lambda i: str(right_df.iloc[int(i)]["anonymous_text_id"])
                if pd.notna(i) and 0 <= int(i) < len(right_df)
                else None
            )
        elif right_df is not None and "right_row_id" in pairs.columns:
            # fallback: invent ANON from row
            pairs["anonymous_text_id"] = pairs["right_row_id"].map(
                lambda i: f"ANON_{int(i)+1:06d}" if pd.notna(i) else None
            )
        elif "right_row_id" in pairs.columns:
            pairs["anonymous_text_id"] = pairs["right_row_id"].map(
                lambda i: f"ANON_{int(i)+1:06d}" if pd.notna(i) else None
            )

    if "confidence" not in pairs.columns:
        for c in ("matching_confidence", "score", "llm_confidence"):
            if c in pairs.columns:
                pairs["confidence"] = pd.to_numeric(pairs[c], errors="coerce")
                break
        else:
            pairs["confidence"] = np.nan

    pairs["confidence"] = pd.to_numeric(pairs["confidence"], errors="coerce")
    pairs["decision"] = pairs.apply(
        lambda r: "accepted"
        if pd.notna(r.get("confidence")) and float(r["confidence"]) >= low_conf_threshold
        else ("low_confidence" if pd.notna(r.get("confidence")) else "unknown"),
        axis=1,
    )
    if "candidate_rank" not in pairs.columns or pairs["candidate_rank"].isna().all():
        pairs["candidate_rank"] = 1
    if "match_strategy" not in pairs.columns or pairs["match_strategy"].isna().all():
        pairs["match_strategy"] = "left_matching_top1_conf"
    pairs["reason_source"] = "heuristic"
    if "reason" not in pairs.columns:
        pairs["reason"] = pairs.apply(
            lambda r: (
                f"Top-1 candidate accepted with confidence {float(r['confidence']):.2f}."
                if pd.notna(r.get("confidence")) and float(r["confidence"]) >= low_conf_threshold
                else (
                    f"Low confidence ({float(r['confidence']):.2f}) under threshold {low_conf_threshold}."
                    if pd.notna(r.get("confidence"))
                    else "Heuristic matcher output without confidence."
                )
            ),
            axis=1,
        )

    out_cols = [
        c
        for c in [
            "entity_id",
            "anonymous_text_id",
            "confidence",
            "reason",
            "decision",
            "candidate_rank",
            "match_strategy",
            "reason_source",
            "left_row_id",
            "right_row_id",
            "predicted",
        ]
        if c in pairs.columns
    ]
    enriched = pairs[out_cols].copy()
    out_pairs = mrd / "matched_pairs_final.csv"
    enriched.to_csv(out_pairs, index=False)

    # confidence distribution
    buckets_def = [
        ("0.9-1.0", 0.9, 1.01),
        ("0.8-0.9", 0.8, 0.9),
        ("0.7-0.8", 0.7, 0.8),
        ("0.6-0.7", 0.6, 0.7),
        ("0.5-0.6", 0.5, 0.6),
        ("<0.5", -0.01, 0.5),
    ]
    conf = enriched["confidence"]
    gold = _load_gold(mrd, pilot_dir, deid_run_dir)
    buckets = []
    for label, lo, hi in buckets_def:
        mask = conf.notna() & (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        acc = None
        if gold is not None and cnt and "entity_id" in enriched.columns and "anonymous_text_id" in enriched.columns:
            sub = enriched.loc[mask]
            correct = 0
            total = 0
            for _, r in sub.iterrows():
                if pd.isna(r.get("entity_id")) or pd.isna(r.get("anonymous_text_id")):
                    continue
                total += 1
                g = gold.get(int(r["entity_id"]))
                if g is not None and str(g) == str(r["anonymous_text_id"]):
                    correct += 1
            acc = round(correct / total, 4) if total else None
        buckets.append({"range": label, "count": cnt, "accuracy": acc})

    dist = {
        "matching_run_id": run_id,
        "reason_source": "heuristic",
        "confidence_thresholds": {
            "high": 0.85,
            "medium": low_conf_threshold,
            "low": low_conf_threshold,
        },
        "buckets": buckets,
        "has_gold": gold is not None,
    }
    write_json(mrd / "confidence_distribution.json", dist)

    # low confidence pairs
    low = enriched[conf.notna() & (conf < low_conf_threshold)].copy()
    low_path = mrd / "low_confidence_pairs.csv"
    low.to_csv(low_path, index=False)

    # wrong examples only with gold
    wrong = {"matching_run_id": run_id, "examples": [], "note": None}
    if gold is None:
        wrong["note"] = "No hidden gold available; wrong_examples not computed."
    else:
        examples = []
        for _, r in enriched.iterrows():
            if pd.isna(r.get("entity_id")) or pd.isna(r.get("anonymous_text_id")):
                continue
            eid = int(r["entity_id"])
            pred = str(r["anonymous_text_id"])
            g = gold.get(eid)
            if g is None or str(g) == pred:
                continue
            examples.append(
                {
                    "entity_id": eid,
                    "predicted_anonymous_text_id": pred,
                    "gold_anonymous_text_id": str(g),
                    "confidence": None if pd.isna(r.get("confidence")) else float(r["confidence"]),
                    "error_type": "mismatch",
                    "reason": str(r.get("reason") or "Predicted text differs from hidden gold mapping."),
                    "reason_source": "heuristic",
                }
            )
            if len(examples) >= 50:
                break
        wrong["examples"] = examples
    write_json(mrd / "wrong_examples.json", wrong)

    return {
        "ok": True,
        "matched_pairs_final": str(out_pairs),
        "confidence_distribution": str(mrd / "confidence_distribution.json"),
        "wrong_examples": str(mrd / "wrong_examples.json"),
        "low_confidence_pairs": str(low_path),
        "low_confidence_count": int(len(low)),
        "has_gold": gold is not None,
    }


def _load_gold(
    matching_run_dir: Path,
    pilot_dir: Path | None,
    deid_run_dir: Path | None,
) -> dict[int, str] | None:
    candidates = []
    for base in [matching_run_dir, Path(pilot_dir) if pilot_dir else None, Path(deid_run_dir) if deid_run_dir else None]:
        if base is None:
            continue
        for name in ("gold_mapping_hidden.csv", "ground_truth.csv", "gold_text.csv"):
            p = base / name
            if p.is_file():
                candidates.append(p)
    for p in candidates:
        try:
            gdf = pd.read_csv(p)
        except Exception:
            continue
        # entity_id + anonymous_text_id
        if "entity_id" in gdf.columns and "anonymous_text_id" in gdf.columns:
            return {
                int(r.entity_id): str(r.anonymous_text_id)
                for r in gdf.itertuples(index=False)
                if pd.notna(r.entity_id) and pd.notna(r.anonymous_text_id)
            }
        # ground_truth style: entity_id + rtable_id → ANON
        if "entity_id" in gdf.columns and "rtable_id" in gdf.columns:
            return {
                int(r.entity_id): f"ANON_{int(r.rtable_id)+1:06d}"
                for r in gdf.itertuples(index=False)
                if pd.notna(r.entity_id) and pd.notna(r.rtable_id)
            }
        # ground_truth style: ltable_id/rtable_id only
        if "ltable_id" in gdf.columns and "rtable_id" in gdf.columns:
            # map via ltable→entity if available elsewhere; else skip
            continue
    return None


def build_attribute_catalog_from_extraction(
    extraction_report: dict,
    generation_meta: dict | None = None,
) -> list[dict]:
    """Catalog rows for Step 6 UI."""
    meta = generation_meta or {}
    focus = {_norm_aspect(a) for a in (meta.get("focus_soft_clues") or meta.get("selected_soft_clues") or [])}
    attrs = extraction_report.get("attributes") or {}
    rows = []
    seen = set()
    for key, block in attrs.items():
        if not isinstance(block, dict):
            continue
        if key.endswith("_score"):
            name = key
            short = key.replace("_score", "")
        else:
            # prefer score-key rows
            if f"{key}_score" in attrs:
                continue
            name = f"{key}_score" if not key.endswith("_score") else key
            short = key
        if name in seen:
            continue
        seen.add(name)
        cov = float(block.get("coverage") or 0)
        avg_c = block.get("avg_confidence")
        avg_c_f = float(avg_c) if avg_c is not None else 0.0
        src = block.get("source") or ("focus" if _norm_aspect(short) in focus else "background")
        recommended = bool(cov >= 0.2 and avg_c_f >= 0.7 and src == "focus")
        if src == "background":
            recommended = bool(cov >= 0.25 and avg_c_f >= 0.75)
        rows.append(
            {
                "attribute": name,
                "source": src,
                "coverage": cov,
                "avg_confidence": avg_c,
                "low_confidence_count": int(block.get("low_confidence_count") or 0),
                "evidence_examples": block.get("evidence_examples") or [],
                "recommended_for_query_config": recommended,
                "recommendation_reason": recommendation_reason(
                    src, cov, avg_c_f, recommended
                ),
                "usable": block.get("usable", True),
            }
        )
    rows.sort(key=lambda r: (-(r["coverage"] or 0), r["attribute"]))
    return rows


def recommendation_reason(
    source: str, coverage: float, avg_confidence: float, recommended: bool
) -> str:
    """Human-readable why an attribute is / isn't recommended for Query Config."""
    src = (source or "text_enhanced").lower()
    if recommended:
        if src == "focus":
            return "Recommended: focus attribute with adequate coverage and avg confidence."
        return (
            "Recommended: background attribute, but coverage and confidence clear a "
            "higher bar."
        )
    if src == "background" and coverage < 0.25:
        return "Not recommended: background attribute with low coverage."
    if avg_confidence < 0.7:
        return "Not recommended: avg confidence below threshold."
    if coverage < 0.2:
        return "Not recommended: non-missing rate after reliable matching is too low."
    return "Not recommended: coverage and confidence thresholds are not both met."


def build_enhanced_readiness_report(
    pool_csv: Path,
    *,
    matching_run_dir: Path | None = None,
    enrich_meta: dict | None = None,
    catalog_rows: list[dict] | None = None,
) -> dict:
    """
    Readiness metrics for Step 6 UI.
    Primary coverage = reliable_matched_entities / pool_size (description_text present).
    """
    meta = enrich_meta or {}
    df = pd.read_csv(pool_csv)
    n = len(df)
    if "missing_text" in df.columns:
        matched_mask = ~df["missing_text"].fillna(True).astype(bool)
    elif "description_text" in df.columns:
        matched_mask = df["description_text"].notna() & df["description_text"].astype(str).str.strip().ne("")
    else:
        matched_mask = pd.Series([False] * n)

    n_matched = int(matched_mask.sum())
    n_unmatched = int(n - n_matched)
    reliable_cov = round(n_matched / n, 4) if n else None

    conf_series = None
    for col in ("adjusted_confidence", "matching_confidence", "confidence"):
        if col in df.columns:
            conf_series = pd.to_numeric(df.loc[matched_mask, col], errors="coerce")
            break

    avg_conf = (
        round(float(conf_series.mean()), 4)
        if conf_series is not None and conf_series.notna().any()
        else None
    )
    med_conf = (
        round(float(conf_series.median()), 4)
        if conf_series is not None and conf_series.notna().any()
        else None
    )

    comparison = {}
    if matching_run_dir is not None:
        cmp_p = Path(matching_run_dir) / "matching_comparison_report.json"
        if cmp_p.is_file():
            try:
                comparison = json.loads(cmp_p.read_text(encoding="utf-8"))
            except Exception:
                comparison = {}

    score_cols = [c for c in df.columns if c.endswith("_score") and c != "tfidf_score"]
    recommended_n = 0
    if catalog_rows:
        recommended_n = sum(1 for r in catalog_rows if r.get("recommended_for_query_config"))
    else:
        recommended_n = None

    # Training readiness
    if n == 0:
        readiness_status = "not_ready"
        readiness_label = "Not ready"
        readiness_reason = "Enhanced pool is empty; cannot enter Training."
    elif n_matched == 0:
        readiness_status = "not_ready"
        readiness_label = "Not ready"
        readiness_reason = (
            "No reliable text matches; all text-enhanced attributes are missing."
        )
    elif reliable_cov is not None and reliable_cov < 0.5:
        readiness_status = "ready_with_warnings"
        readiness_label = "Ready with warnings"
        readiness_reason = (
            "Can enter Training, but reliable text coverage is low. Text-enhanced "
            "attributes are only available on matched entities; Query Config must "
            "handle missing values."
        )
    elif n_unmatched > 0:
        readiness_status = "ready_with_warnings"
        readiness_label = "Ready with warnings"
        readiness_reason = (
            "Can enter Training with notes. Text-enhanced attributes are only available "
            "on reliably matched entities. Query Config should handle missing values "
            "before selecting text-enhanced attributes."
        )
    else:
        readiness_status = "ready"
        readiness_label = "Ready"
        readiness_reason = (
            "Enhanced pool built; all entities have reliably matched text and can "
            "enter Training."
        )

    step5_cov = comparison.get("adjusted_coverage")
    step5_left = comparison.get("left_entity_count")
    step5_sel = comparison.get("adjusted_selected_count")

    summary = (
        f"Enhanced pool built. {n_matched} of {n} entities have reliably matched text; "
        f"the remaining {n_unmatched} stay in the pool with empty text-enhanced "
        f"attributes. The pool can enter Training, but Query Config must handle "
        f"missing text attributes."
        if n_unmatched
        else f"Enhanced pool built. All {n} entities have reliably matched text and can enter Training."
    )

    return {
        "pool_size": n,
        "reliable_matched_entities": n_matched,
        "unmatched_or_missing_text_entities": n_unmatched,
        "reliable_matched_text_coverage": reliable_cov,
        "text_enhanced_attribute_count": len(score_cols),
        "recommended_attribute_count": recommended_n,
        "avg_adjusted_confidence": avg_conf,
        "median_adjusted_confidence": med_conf,
        "selection_mode": comparison.get("selection_mode")
        or meta.get("selection_mode")
        or "adjusted_score_reranking",
        "reason_source": comparison.get("reason_source") or meta.get("reason_source") or "heuristic",
        "conflict_after_resolution": comparison.get("multi_match_after"),
        "risky_count": comparison.get("risky_count"),
        "step5_adjusted_coverage": step5_cov,
        "step5_adjusted_selected_count": step5_sel,
        "step5_left_entity_count": step5_left,
        "coverage_denominator_note": (
            "Step 5 adjusted coverage uses matching left count as denominator. "
            "Step 6 uses enhanced pool size as denominator."
        ),
        "verdict": {
            "key": readiness_status if readiness_status != "ready_with_warnings" else "ready_with_warnings",
            "label": (
                "Enhanced pool built successfully"
                if n_matched
                else "Enhanced pool incomplete"
            ),
            "summary": summary,
        },
        "training_readiness": {
            "status": readiness_status,
            "label": readiness_label,
            "reason": readiness_reason,
            "expected_downstream_handling": (
                "Query Config should handle missing text-enhanced attributes "
                "before selecting them into the utility space."
            ),
        },
        "matching_run_id": meta.get("matching_run_id") or comparison.get("matching_run_id"),
        "enhanced_pool_id": meta.get("enhanced_pool_id"),
        "legacy_text_coverage_alias": reliable_cov,  # old name; do not show as primary
    }
