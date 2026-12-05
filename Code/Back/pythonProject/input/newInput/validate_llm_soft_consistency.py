"""
Small-scale real-LLM validation for Schema-driven Step 3 soft aspects.

Measures (per domain run):
  1) Soft Aspect actual coverage in generated text (not only schedule plan)
  2) Text tone vs bound stable_synthetic_level (heuristic)
  3) Extracted score vs preset stable_synthetic_score (custom/synthetic aspects)

Usage (yolo_build env recommended):
  python validate_llm_soft_consistency.py --domains house,vehicle --limit 30
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # pythonProject
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from structure.soft_aspects import (  # noqa: E402
    build_dataset_context,
    profile_hash,
    stable_synthetic_level,
    stable_synthetic_score,
)
import generate_entity_text as gen  # noqa: E402
from extract_and_profile_attributes import aspect_to_attr, extract_long  # noqa: E402

OUT_ROOT = HERE / "preprocess_runs" / "_llm_soft_validation"

HIGH_CUES = [
    "favorable",
    "above-average",
    "above average",
    "outstanding",
    "excellent",
    "strong",
    "good",
    "bright",
    "well-lit",
    "well lit",
    "ample",
    "spacious",
    "quiet",
    "convenient",
    "efficient",
    "较好",
    "充足",
    "优秀",
    "出色",
]
MID_CUES = [
    "moderate",
    "typical",
    "average",
    "decent",
    "adequate",
    "acceptable",
    "一般",
    "适中",
]
LOW_CUES = [
    "modest",
    "below-average",
    "below average",
    "limited",
    "poor",
    "weak",
    "constrained",
    "不足",
    "有限",
    "较差",
]

DOMAIN_BLEED_VEHICLE = ["audi", "bmw", "mileage", "mpg", "fuel type", "diesel", "petrol"]
# For house texts, these are bleed; for vehicle they are expected.


def _house_profiles() -> list[dict]:
    return [
        {
            "name": "lighting_quality",
            "description": "residential natural lighting",
            "evidence_fields": ["toward"],
            "evidence_level": "weak",
            "generation_mode": "synthetic",
            "generation_instruction": (
                "Generate a reproducible synthetic lighting evaluation matching the "
                "provided soft cue tone (modest/moderate/favorable). Do not claim measurement."
            ),
            "warning": "synthetic",
        },
        {
            "name": "quietness",
            "description": "noise comfort of the residence",
            "evidence_fields": [],
            "evidence_level": "none",
            "generation_mode": "synthetic",
            "generation_instruction": (
                "Synthetic quietness evaluation; follow cue tone; not a survey result."
            ),
            "warning": "synthetic",
        },
        {
            "name": "commute_convenience",
            "description": "daily commute convenience",
            "evidence_fields": ["city", "address"],
            "evidence_level": "weak",
            "generation_mode": "synthetic",
            "generation_instruction": "Synthetic commute cue; follow tone; no invented transit facts.",
            "warning": "synthetic",
        },
        {
            "name": "space_efficiency",
            "description": "usable space efficiency relative to area",
            "evidence_fields": ["area"],
            "evidence_level": "weak",
            "generation_mode": "synthetic",
            "generation_instruction": "Synthetic space-efficiency cue; may reference area fact only.",
            "warning": "synthetic",
        },
    ]


def _vehicle_profiles() -> list[dict]:
    # Keep vehicle bank names so phrases stay on existing path; still pass profiles for LLM.
    return [
        {
            "name": "economy",
            "description": "running cost / fuel economy feel",
            "evidence_fields": ["mpg", "tax", "price"],
            "evidence_level": "ok",
            "generation_mode": "evidence_grounded",
            "generation_instruction": "Ground economy wording in mpg/tax/price facts when present.",
            "warning": "",
        },
        {
            "name": "comfort",
            "description": "cabin comfort for daily driving",
            "evidence_fields": [],
            "evidence_level": "none",
            "generation_mode": "synthetic",
            "generation_instruction": "Synthetic comfort evaluation; follow soft cue tone.",
            "warning": "synthetic",
        },
        {
            "name": "safety",
            "description": "safety feel",
            "evidence_fields": [],
            "evidence_level": "none",
            "generation_mode": "synthetic",
            "generation_instruction": "Synthetic safety-feel cue; follow tone.",
            "warning": "synthetic",
        },
        {
            "name": "technology",
            "description": "onboard technology / features feel",
            "evidence_fields": [],
            "evidence_level": "none",
            "generation_mode": "synthetic",
            "generation_instruction": "Synthetic tech cue; follow tone.",
            "warning": "synthetic",
        },
    ]


def _tone_match(text: str, level: str) -> str:
    low = text.lower()
    h = sum(1 for c in HIGH_CUES if c in low)
    m = sum(1 for c in MID_CUES if c in low)
    l = sum(1 for c in LOW_CUES if c in low)
    if h + m + l == 0:
        return "unknown"
    scores = {"high": h, "mid": m, "low": l}
    pred = max(scores, key=scores.get)
    if pred == level:
        return "match"
    # adjacent mid↔high / mid↔low counts as soft_match
    if level == "mid" and pred in ("high", "low"):
        return "soft_mismatch"
    if pred == "mid" and level in ("high", "low"):
        return "soft_mismatch"
    return "mismatch"


def _aspect_mentioned(text: str, aspect: str, description: str = "") -> bool:
    low = text.lower()
    keys = [aspect.replace("_", " "), aspect.replace("_", "")]
    if description:
        # first 2 content words from description
        words = re.findall(r"[a-zA-Z\u4e00-\u9fff]{3,}", description.lower())
        keys.extend(words[:3])
    # aspect-specific extras
    extras = {
        "lighting_quality": ["light", "lighting", "daylight", "采光", "日照"],
        "quietness": ["quiet", "noise", "安静", "噪音"],
        "commute_convenience": ["commute", "transit", "convenient", "通勤"],
        "space_efficiency": ["space", "layout", "efficient", "空间"],
        "economy": ["economy", "fuel", "running cost", "mpg"],
        "comfort": ["comfort", "cabin", "seat"],
        "safety": ["safety", "safe"],
        "technology": ["tech", "infotainment", "digital", "screen"],
    }.get(aspect, [])
    keys.extend(extras)
    return any(k and k.lower() in low for k in keys)


def run_domain(
    *,
    domain: str,
    dataset_id: str,
    pool: Path,
    profiles: list[dict],
    limit: int,
    seed: int,
    max_workers: int,
    llm_model: str,
) -> dict:
    out_dir = OUT_ROOT / f"{domain}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        ctx = build_dataset_context(dataset_id)
    except Exception:
        ctx = {
            "dataset_id": dataset_id,
            "label": dataset_id,
            "entity_type": "vehicle" if domain == "vehicle" else "housing",
            "generation_mode": "vehicle" if domain == "vehicle" else "generic",
            "is_vehicle": domain == "vehicle",
            "columns": [],
        }
    force_mode = "vehicle" if domain == "vehicle" else "generic"
    ctx["generation_mode"] = force_mode
    ctx["is_vehicle"] = force_mode == "vehicle"
    ctx["aspect_profiles"] = profiles
    ctx["profile_hash"] = profile_hash(profiles)
    ctx["scenario"] = domain

    focus = [p["name"] for p in profiles]
    text_csv = out_dir / "text_pool.csv"
    meta_json = out_dir / "text_pool_meta.json"
    profiles_path = out_dir / "aspect_profiles.json"
    profiles_path.write_text(
        json.dumps(
            {"profile_hash": ctx["profile_hash"], "profiles": profiles},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "dataset_context.json").write_text(
        json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    t0 = time.time()
    print(f"\n=== {domain} LLM gen limit={limit} workers={max_workers} ===", flush=True)
    meta = gen.run(
        pool,
        text_csv,
        meta_json,
        seed=seed,
        coverage=1.0,
        limit=limit,
        prefix=dataset_id,
        version="v4",
        focus_aspects=focus,
        soft_per_text="2-3",
        focus_ratio=1.0,
        hard_density="medium",
        executor="llm",
        llm_model=llm_model,
        max_workers=max_workers,
        dataset_context=ctx,
        aspect_profiles=profiles,
    )
    elapsed = time.time() - t0
    text_df = pd.read_csv(text_csv)
    long_df = extract_long(text_df, seed=seed)

    desc_by = {p["name"]: p.get("description") or "" for p in profiles}
    mode_by = {p["name"]: p.get("generation_mode") or "synthetic" for p in profiles}

    records = []
    tone_stats = {"match": 0, "soft_mismatch": 0, "mismatch": 0, "unknown": 0, "n": 0}
    mention_stats = {a: {"planned": 0, "mentioned": 0} for a in focus}
    extract_stats = {"n": 0, "abs_err_sum": 0.0, "within_0_05": 0, "within_0_10": 0}

    for _, row in text_df.iterrows():
        eid = int(row["entity_id"])
        text = str(row.get("description_text") or "")
        aspects = [a for a in str(row.get("aspects") or "").split("|") if a.strip()]
        soft_phrases = str(row.get("soft_phrases") or "")  # may be absent
        bleed_hits = []
        if domain == "house":
            low = text.lower()
            bleed_hits = [b for b in DOMAIN_BLEED_VEHICLE if b in low]

        for aspect in aspects:
            level = stable_synthetic_level(seed, eid, aspect)
            score = stable_synthetic_score(seed, eid, aspect)
            mentioned = _aspect_mentioned(text, aspect, desc_by.get(aspect, ""))
            tone = _tone_match(text, level) if mentioned else "unknown"
            if aspect in mention_stats:
                mention_stats[aspect]["planned"] += 1
                if mentioned:
                    mention_stats[aspect]["mentioned"] += 1
            if mentioned:
                tone_stats["n"] += 1
                tone_stats[tone] = tone_stats.get(tone, 0) + 1

            attr = aspect_to_attr(aspect)
            extracted = None
            abs_err = None
            # Extract↔stable alignment only for custom aspects (extract uses
            # stable_synthetic_score there). Vehicle bank still uses heuristic.
            vehicle_bank = {
                "economy",
                "condition",
                "comfort",
                "maintenance",
                "family_use",
                "sportiness",
                "technology",
                "appearance",
                "safety",
                "reliability",
                "family",
                "tech",
            }
            if aspect not in vehicle_bank:
                sub = long_df[
                    (long_df["entity_id"] == eid) & (long_df["attribute"] == attr)
                ]
                if len(sub):
                    extracted = float(sub.iloc[0]["score"])
                    abs_err = abs(extracted - score)
                    extract_stats["n"] += 1
                    extract_stats["abs_err_sum"] += abs_err
                    if abs_err <= 0.05:
                        extract_stats["within_0_05"] += 1
                    if abs_err <= 0.10:
                        extract_stats["within_0_10"] += 1

            records.append(
                {
                    "domain": domain,
                    "entity_id": eid,
                    "aspect": aspect,
                    "generation_mode": mode_by.get(aspect, ""),
                    "stable_score": score,
                    "stable_level": level,
                    "aspect_mentioned_in_text": mentioned,
                    "tone_vs_level": tone,
                    "extracted_score": extracted,
                    "abs_err_vs_stable": abs_err,
                    "domain_bleed_hits": "|".join(bleed_hits),
                    "description_text": text,
                }
            )

    # coverage rates
    coverage = {
        a: {
            "planned": v["planned"],
            "mentioned": v["mentioned"],
            "mention_rate": round(v["mentioned"] / v["planned"], 4) if v["planned"] else 0.0,
        }
        for a, v in mention_stats.items()
    }
    tone_rate = {
        "n_mentioned_aspects": tone_stats["n"],
        "match_rate": round(tone_stats["match"] / tone_stats["n"], 4) if tone_stats["n"] else None,
        "soft_or_match_rate": (
            round(
                (tone_stats["match"] + tone_stats["soft_mismatch"]) / tone_stats["n"],
                4,
            )
            if tone_stats["n"]
            else None
        ),
        "mismatch_rate": (
            round(tone_stats["mismatch"] / tone_stats["n"], 4) if tone_stats["n"] else None
        ),
        "unknown_among_mentioned": tone_stats["unknown"],
        "raw": tone_stats,
    }
    extract_rate = {
        "n": extract_stats["n"],
        "mae": (
            round(extract_stats["abs_err_sum"] / extract_stats["n"], 4)
            if extract_stats["n"]
            else None
        ),
        "within_0_05_rate": (
            round(extract_stats["within_0_05"] / extract_stats["n"], 4)
            if extract_stats["n"]
            else None
        ),
        "within_0_10_rate": (
            round(extract_stats["within_0_10"] / extract_stats["n"], 4)
            if extract_stats["n"]
            else None
        ),
    }
    bleed_entities = sum(
        1
        for _, row in text_df.iterrows()
        if domain == "house"
        and any(b in str(row["description_text"]).lower() for b in DOMAIN_BLEED_VEHICLE)
    )

    summary = {
        "domain": domain,
        "dataset_id": dataset_id,
        "seed": seed,
        "limit": limit,
        "text_rows": int(len(text_df)),
        "elapsed_sec": round(elapsed, 1),
        "llm_ok": meta.get("llm_ok"),
        "llm_fallback_template": meta.get("llm_fallback_template"),
        "generation_mode": meta.get("generation_mode"),
        "profile_hash": ctx["profile_hash"],
        "focus_aspects": focus,
        "planned_aspect_counts": meta.get("aspect_counts_among_text_rows"),
        "soft_aspect_mention_coverage": coverage,
        "text_tone_vs_stable_level": tone_rate,
        "extract_vs_stable_score": extract_rate,
        "house_vehicle_bleed_entity_count": bleed_entities if domain == "house" else None,
        "out_dir": str(out_dir),
    }

    rec_df = pd.DataFrame(records)
    rec_df.to_csv(out_dir / "per_aspect_records.csv", index=False)
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # compact printable
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domains", type=str, default="house,vehicle")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-workers", type=int, default=4)
    p.add_argument("--llm-model", type=str, default="qwen-plus")
    args = p.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    summaries = []
    for d in domains:
        if d == "house":
            pool = (
                HERE
                / "preprocess_runs"
                / "ds_cd4be4c1fa"
                / "core_cleaned_structured_pool.csv"
            )
            summaries.append(
                run_domain(
                    domain="house",
                    dataset_id="ds_cd4be4c1fa",
                    pool=pool,
                    profiles=_house_profiles(),
                    limit=args.limit,
                    seed=args.seed,
                    max_workers=args.max_workers,
                    llm_model=args.llm_model,
                )
            )
        elif d == "vehicle":
            pool = (
                HERE / "preprocess_runs" / "ukaudi" / "core_cleaned_structured_pool.csv"
            )
            summaries.append(
                run_domain(
                    domain="vehicle",
                    dataset_id="ukaudi",
                    pool=pool,
                    profiles=_vehicle_profiles(),
                    limit=args.limit,
                    seed=args.seed,
                    max_workers=args.max_workers,
                    llm_model=args.llm_model,
                )
            )
        else:
            raise SystemExit(f"Unknown domain: {d}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    latest = OUT_ROOT / "latest_summary.json"
    latest.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {latest}", flush=True)


if __name__ == "__main__":
    main()
