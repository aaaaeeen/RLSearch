"""
Semi-open attribute extraction from synthetic descriptions → sparse scores.

Candidate attribute table is fixed; each entity only receives scores for aspects
that are evidenced in its text (via recorded aspects + keyword evidence).
No forced fill for unmentioned attributes.

Also builds:
  - ukaudi_extracted_attributes.csv (long + pivoted enrichment helpers)
  - ukaudi_entity_pool_enriched.csv
  - attribute_catalog.json (value scores + top recommendations)

Usage:
  python extract_and_profile_attributes.py
  python extract_and_profile_attributes.py --top-k 3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# aspect label in text CSV → RL candidate attribute name (vehicle bank)
ASPECT_TO_ATTR = {
    "economy": "economy_score",
    "condition": "condition_score",
    "comfort": "comfort_score",
    "maintenance": "maintenance_score",
    "family_use": "family_score",
    "sportiness": "sportiness_score",
    "technology": "tech_score",
    "appearance": "appearance_score",
    "safety": "safety_score",
    "reliability": "reliability_score",
}


def aspect_to_attr(aspect: str) -> str:
    """Map aspect name to sparse matrix column; custom aspects → {name}_score."""
    key = str(aspect or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in ASPECT_TO_ATTR:
        return ASPECT_TO_ATTR[key]
    # aliases used in UI
    if key == "family":
        return ASPECT_TO_ATTR["family_use"]
    if key == "tech":
        return ASPECT_TO_ATTR["technology"]
    safe = re.sub(r"[^a-z0-9_]", "", key) or "custom"
    return f"{safe}_score"

ATTR_META = {
    "economy_score": {"label": "Economy", "direction": "higher_better", "interpretability": "high"},
    "condition_score": {"label": "Condition", "direction": "higher_better", "interpretability": "high"},
    "comfort_score": {"label": "Comfort", "direction": "higher_better", "interpretability": "high"},
    "maintenance_score": {"label": "Maintenance friendliness", "direction": "higher_better", "interpretability": "high"},
    "family_score": {"label": "Family suitability", "direction": "higher_better", "interpretability": "high"},
    "sportiness_score": {"label": "Sportiness", "direction": "higher_better", "interpretability": "medium"},
    "tech_score": {"label": "Technology", "direction": "higher_better", "interpretability": "medium"},
    "appearance_score": {"label": "Appearance", "direction": "higher_better", "interpretability": "medium"},
    "safety_score": {"label": "Safety feel", "direction": "higher_better", "interpretability": "high"},
    "reliability_score": {"label": "Reliability feel", "direction": "higher_better", "interpretability": "high"},
}

POSITIVE = [
    "comfortable", "quiet", "pleasant", "refined", "relaxed", "easy",
    "competitive", "plus", "light", "recent", "lower side", "engaging", "sportier",
    "keen", "fun", "tidy", "presentable", "neat", "clean", "modern", "up to date",
    "reassuring", "confidence", "dependable", "durable", "predictable", "practical",
    "suitable", "sensible", "friendly", "manageable", "straightforward", "eager",
    "clear plus", "peace of mind", "no-drama", "up to date",
]
NEGATIVE = [
    "premium side", "average rather", "older generation", "higher than many",
    "modest rather", "fragile", "fatiguing", "flashy", "not class-leading",
    "calm drivability", "average rather than",
]

# Per-aspect prior so sparse scores are not almost constant.
ASPECT_BASE = {
    "economy": 0.62,
    "condition": 0.60,
    "comfort": 0.68,
    "maintenance": 0.64,
    "family_use": 0.63,
    "sportiness": 0.58,
    "technology": 0.61,
    "appearance": 0.59,
    "safety": 0.66,
    "reliability": 0.65,
}

STRUCTURED_CORE = ["year", "price", "mileage", "tax"]
STRUCTURED_EXTRA = ["mpg", "engineSize"]
STRUCTURED_ALL = STRUCTURED_CORE + STRUCTURED_EXTRA


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", str(text).strip())
    return [p.strip() for p in parts if p.strip()]


def _aspect_evidence(text: str, aspect: str) -> str:
    sents = _split_sentences(text)
    keys = {
        "economy": ["economy", "fuel", "tax", "price", "running cost", "costs"],
        "condition": ["condition", "mileage", "year", "recent", "older", "age"],
        "comfort": ["cabin", "seat", "comfort", "quiet", "journey", "fatiguing"],
        "maintenance": ["maintenance", "upkeep", "service", "ownership", "hassle"],
        "family_use": ["family", "school", "household", "boot", "passenger"],
        "sportiness": ["sport", "steering", "dynamic", "accelerat", "power", "engine", "keen", "fun"],
        "technology": ["infotainment", "tech", "screen", "connectivity", "digital", "aid"],
        "appearance": ["exterior", "styling", "appearance", "present"],
        "safety": ["safety", "assistance", "visibility", "peace of mind", "confidence"],
        "reliability": ["durable", "dependable", "predictable", "no-drama", "reliable", "ownership"],
    }.get(aspect, [aspect])
    for s in sents:
        low = s.lower()
        if any(k in low for k in keys):
            return s
    return sents[1] if len(sents) > 1 else (sents[0] if sents else text[:180])


def _score_from_evidence(evidence: str, aspect: str, rng: np.random.Generator) -> tuple[float, float]:
    low = evidence.lower()
    pos = sum(1 for w in POSITIVE if w in low)
    neg = sum(1 for w in NEGATIVE if w in low)
    base = ASPECT_BASE.get(aspect, 0.60) + 0.06 * pos - 0.08 * neg
    # stronger diversity for ranking / variance profiling
    base += float(rng.normal(0, 0.09))
    score = float(np.clip(base, 0.20, 0.98))
    conf = float(
        np.clip(0.72 + 0.04 * pos - 0.05 * neg + abs(float(rng.normal(0, 0.03))), 0.58, 0.96)
    )
    return score, conf


def _score_for_aspect(
    evidence: str, aspect: str, seed: int, entity_id: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Prefer seed-stable synthetic score for custom aspects; vehicle bank keeps heuristic."""
    attr = aspect_to_attr(aspect)
    known = aspect in ASPECT_TO_ATTR or aspect in ("family", "tech")
    if not known:
        try:
            from structure.soft_aspects import stable_synthetic_score

            base = float(stable_synthetic_score(seed, entity_id, aspect))
            # Mild evidence nudge without breaking seed stability across runs.
            low = evidence.lower()
            pos = sum(1 for w in POSITIVE if w in low)
            neg = sum(1 for w in NEGATIVE if w in low)
            score = float(np.clip(base + 0.02 * pos - 0.02 * neg, 0.20, 0.98))
            conf = float(np.clip(0.70 + 0.03 * pos - 0.03 * neg, 0.55, 0.95))
            return round(score, 4), round(conf, 4)
        except Exception:
            pass
    return _score_from_evidence(evidence, aspect, rng)


def extract_long(text_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rows = []
    for _, row in text_df.iterrows():
        eid = int(row["entity_id"])
        text = str(row.get("description_text", ""))
        aspects = [a for a in str(row.get("aspects", "")).split("|") if a.strip()]
        # only extract mentioned aspects (semi-open; custom → {aspect}_score)
        for aspect in aspects:
            aspect = str(aspect).strip()
            if not aspect:
                continue
            attr = aspect_to_attr(aspect)
            evidence = _aspect_evidence(text, aspect)
            ent_rng = np.random.default_rng(seed + eid * 17 + hash(attr) % 10000)
            score, conf = _score_for_aspect(evidence, aspect, seed, eid, ent_rng)
            rows.append(
                {
                    "entity_id": eid,
                    "attribute": attr,
                    "aspect": aspect,
                    "score": round(score, 4),
                    "confidence": round(conf, 4),
                    "evidence_text": evidence,
                    "missing_reason": "",
                }
            )
    return pd.DataFrame(rows)


def long_to_wide(long_df: pd.DataFrame, entity_ids: list[int]) -> pd.DataFrame:
    base = pd.DataFrame({"entity_id": entity_ids})
    if long_df is None or long_df.empty:
        return base
    attrs = list(dict.fromkeys(long_df["attribute"].astype(str).tolist()))
    # Keep vehicle bank columns first for downstream compatibility, then customs.
    ordered = [a for a in ASPECT_TO_ATTR.values() if a in attrs]
    ordered += [a for a in attrs if a not in ordered]
    for attr in ordered:
        sub = long_df[long_df["attribute"] == attr][
            ["entity_id", "score", "confidence", "evidence_text"]
        ]
        sub = sub.rename(
            columns={
                "score": attr,
                "confidence": attr.replace("_score", "_confidence"),
                "evidence_text": attr.replace("_score", "_evidence"),
            }
        )
        base = base.merge(sub, on="entity_id", how="left")
    return base


def _norm_variance(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    v = float(np.var(values))
    # scores in [0,1]; var max for Bernoulli-like ~0.25
    return float(np.clip(v / 0.25, 0.0, 1.0))


def profile_text_attributes(long_df: pd.DataFrame, raw_df: pd.DataFrame, n_pool: int, n_text: int) -> list[dict]:
    profiles = []
    for attr, meta in ATTR_META.items():
        sub = long_df[long_df["attribute"] == attr]
        coverage_pool = len(sub) / n_pool if n_pool else 0.0
        coverage_text = len(sub) / n_text if n_text else 0.0
        avg_conf = float(sub["confidence"].mean()) if len(sub) else 0.0
        scores = sub["score"].to_numpy(dtype=float) if len(sub) else np.array([])
        var_n = _norm_variance(scores)

        # redundancy vs structured numeric cols on overlapping entities
        max_abs_corr = 0.0
        if len(sub) >= 30:
            merged = raw_df.merge(sub[["entity_id", "score"]], on="entity_id", how="inner")
            for c in STRUCTURED_ALL:
                if c not in merged.columns:
                    continue
                x = pd.to_numeric(merged[c], errors="coerce")
                y = merged["score"]
                m = x.notna() & y.notna()
                if m.sum() < 30:
                    continue
                corr = float(np.corrcoef(x[m], y[m])[0, 1])
                if np.isfinite(corr):
                    max_abs_corr = max(max_abs_corr, abs(corr))
        non_redundancy = float(np.clip(1.0 - max_abs_corr, 0.0, 1.0))

        # Soft coverage term so sparse-but-complementary text attrs can rank above
        # fully-covered structured extras that are highly redundant.
        coverage_term = 0.40 + 0.60 * coverage_text
        eligible = (
            coverage_text >= 0.15
            and avg_conf >= 0.68
            and var_n >= 0.04
            and non_redundancy >= 0.40
        )
        value = coverage_term * avg_conf * max(var_n, 1e-6) * non_redundancy

        profiles.append(
            {
                "name": attr,
                "label": meta["label"],
                "type": "numeric",
                "source": "extracted_from_description",
                "direction": meta["direction"],
                "interpretability": meta["interpretability"],
                "coverage_pool": round(coverage_pool, 4),
                "coverage_among_text": round(coverage_text, 4),
                "missing_rate_pool": round(1.0 - coverage_pool, 4),
                "average_confidence": round(avg_conf, 4),
                "variance_normalized": round(var_n, 4),
                "max_abs_corr_with_structured": round(max_abs_corr, 4),
                "non_redundancy": round(non_redundancy, 4),
                "attribute_value_score": round(float(value), 6),
                "eligible_for_rl": bool(eligible),
                "recommended_eligible": bool(eligible),
                "display_only": False,
                "filter_only": False,
                "n_entities_with_score": int(len(sub)),
            }
        )
    return profiles


def profile_structured_extras(raw_df: pd.DataFrame) -> list[dict]:
    out = []
    n = len(raw_df)
    higher = {"mpg": True, "engineSize": True, "year": True}
    lower = {"price": True, "mileage": True, "tax": True}
    for col in STRUCTURED_EXTRA:
        if col not in raw_df.columns:
            continue
        x = pd.to_numeric(raw_df[col], errors="coerce")
        m = x.notna()
        vals = x[m].to_numpy(dtype=float)
        # normalize to 0-1 for variance comparability
        if len(vals) >= 2 and vals.max() > vals.min():
            zn = (vals - vals.min()) / (vals.max() - vals.min())
            var_n = _norm_variance(zn)
        else:
            var_n = 0.0
        direction = "higher_better" if higher.get(col) else ("lower_better" if lower.get(col) else "higher_better")
        # redundancy vs other structured
        max_abs_corr = 0.0
        for other in STRUCTURED_ALL:
            if other == col or other not in raw_df.columns:
                continue
            y = pd.to_numeric(raw_df[other], errors="coerce")
            mm = m & y.notna()
            if mm.sum() < 30:
                continue
            corr = float(np.corrcoef(x[mm], y[mm])[0, 1])
            if np.isfinite(corr):
                max_abs_corr = max(max_abs_corr, abs(corr))
        non_red = float(np.clip(1.0 - max_abs_corr, 0.0, 1.0))
        value = 1.0 * 1.0 * max(var_n, 1e-6) * non_red
        out.append(
            {
                "name": col,
                "label": col,
                "type": "numeric",
                "source": "structured_original",
                "direction": direction,
                "interpretability": "high",
                "coverage_pool": round(float(m.mean()), 4),
                "coverage_among_text": 1.0,
                "missing_rate_pool": round(float(1.0 - m.mean()), 4),
                "average_confidence": 1.0,
                "variance_normalized": round(var_n, 4),
                "max_abs_corr_with_structured": round(max_abs_corr, 4),
                "non_redundancy": round(non_red, 4),
                "attribute_value_score": round(float(value), 6),
                "eligible_for_rl": True,
                "display_only": False,
                "filter_only": False,
                "n_entities_with_score": int(m.sum()),
            }
        )
    # also catalog core dims (fixed, not in supplement ranking the same way)
    for col in STRUCTURED_CORE:
        if col not in raw_df.columns:
            continue
        direction = "higher_better" if col == "year" else "lower_better"
        out.append(
            {
                "name": col,
                "label": col,
                "type": "numeric",
                "source": "structured_original",
                "direction": direction,
                "interpretability": "high",
                "coverage_pool": 1.0,
                "coverage_among_text": 1.0,
                "missing_rate_pool": 0.0,
                "average_confidence": 1.0,
                "variance_normalized": None,
                "max_abs_corr_with_structured": None,
                "non_redundancy": None,
                "attribute_value_score": None,
                "eligible_for_rl": True,
                "display_only": False,
                "filter_only": False,
                "core_fixed": True,
                "n_entities_with_score": n,
            }
        )
    out.append(
        {
            "name": "description_text",
            "label": "Seller / review style description",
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


def recommend_top(profiles: list[dict], top_k: int = 3) -> list[dict]:
    """Rank all supplement candidates by attribute_value_score (含金量)."""
    names = set(list(ASPECT_TO_ATTR.values()) + STRUCTURED_EXTRA)
    cands = [
        p for p in profiles
        if p.get("name") in names and p.get("attribute_value_score") is not None
    ]
    cands = sorted(cands, key=lambda p: p["attribute_value_score"], reverse=True)
    return cands[:top_k]


def run(prefix: str = "ukaudi", seed: int = 42, top_k: int = 3) -> dict:
    """
    Stage A oracle path: join text by entity_id (upper bound / attribute trainability).
    Official training enrichment should use build_enriched_from_gleam_matches.py instead.
    """
    raw_path = HERE / f"{prefix}_entity_pool_raw.csv"
    text_path = HERE / f"{prefix}_text_generated.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if not text_path.is_file():
        raise FileNotFoundError(text_path)

    raw = pd.read_csv(raw_path)
    text = pd.read_csv(text_path)
    n_pool = len(raw)
    n_text = len(text)

    long_df = extract_long(text, seed=seed)
    long_path = HERE / f"{prefix}_extracted_attributes_long.csv"
    long_df.to_csv(long_path, index=False)

    wide = long_to_wide(long_df, raw["entity_id"].astype(int).tolist())
    text_small = text[["entity_id", "description_text", "aspects", "prompt_version"]].copy()

    enriched = raw.merge(text_small, on="entity_id", how="left")
    enriched["missing_text"] = enriched["description_text"].isna()
    enriched["text_source"] = np.where(enriched["missing_text"], "unmatched", "oracle_entity_id_join")
    enriched = enriched.merge(wide, on="entity_id", how="left")

    wide_path = HERE / f"{prefix}_extracted_attributes.csv"
    wide.to_csv(wide_path, index=False)

    # Oracle only — do not overwrite the official matched enriched pool
    oracle_path = HERE / f"{prefix}_entity_pool_enriched_oracle.csv"
    enriched.to_csv(oracle_path, index=False)
    # Keep legacy filename as a copy for old scripts, but stamp it as oracle
    legacy_path = HERE / f"{prefix}_entity_pool_enriched.csv"
    enriched.to_csv(legacy_path, index=False)

    text_profiles = profile_text_attributes(long_df, raw, n_pool, n_text)
    struct_profiles = profile_structured_extras(raw)
    catalog_attrs = struct_profiles + text_profiles
    top = recommend_top(catalog_attrs, top_k=top_k)

    catalog = {
        "dataset_prefix": prefix,
        "pool_type": "enriched_oracle_entity_id_join",
        "text_join": "oracle_entity_id",
        "extraction_method": "semi_open_aspect_evidence_heuristic_v1",
        "seed": seed,
        "pool_rows": n_pool,
        "text_rows": n_text,
        "extracted_score_rows": int(len(long_df)),
        "candidate_text_attributes": list(ASPECT_TO_ATTR.values()),
        "core_fixed_attributes": STRUCTURED_CORE,
        "structured_extra_attributes": STRUCTURED_EXTRA,
        "eligibility_rules": {
            "text_coverage_among_text_min": 0.15,
            "average_confidence_min": 0.68,
            "variance_normalized_min": 0.04,
            "non_redundancy_min": 0.40,
            "supplement_select_max": top_k,
            "note": (
                "ORACLE catalog from entity_id join. Official training should use "
                "attribute_catalog.json produced by build_enriched_from_gleam_matches.py "
                "(pool_type=enriched_matched)."
            ),
        },
        "attributes": catalog_attrs,
        "recommended_top": [
            {
                "rank": i + 1,
                "name": p["name"],
                "source": p["source"],
                "attribute_value_score": p["attribute_value_score"],
                "coverage_pool": p.get("coverage_pool"),
                "coverage_among_text": p.get("coverage_among_text"),
                "average_confidence": p.get("average_confidence"),
                "variance_normalized": p.get("variance_normalized"),
                "non_redundancy": p.get("non_redundancy"),
                "eligible_for_rl": p.get("eligible_for_rl"),
                "direction": p.get("direction"),
            }
            for i, p in enumerate(top)
        ],
        "files": {
            "raw": raw_path.name,
            "text": text_path.name,
            "extracted_long": long_path.name,
            "extracted_wide": wide_path.name,
            "enriched_oracle": oracle_path.name,
            "enriched_legacy_alias": legacy_path.name,
        },
    }
    # Write oracle catalog under a distinct name; do not clobber matched catalog if present
    oracle_catalog_path = HERE / "attribute_catalog_oracle.json"
    oracle_catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    matched_catalog = HERE / "attribute_catalog.json"
    if not matched_catalog.is_file():
        matched_catalog.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {matched_catalog.name} (no matched catalog yet; using oracle temporarily)")
    else:
        print(f"Kept existing {matched_catalog.name}; wrote oracle catalog separately")

    print(f"Extracted long rows: {len(long_df)}")
    print(f"Wrote {long_path.name}, {wide_path.name}, {oracle_path.name}")
    print(f"Wrote {oracle_catalog_path.name}")
    print("Recommended top supplements (oracle):")
    for r in catalog["recommended_top"]:
        print(
            f"  #{r['rank']} {r['name']} ({r['source']}) value={r['attribute_value_score']} "
            f"cov_text={r.get('coverage_among_text')} conf={r.get('average_confidence')}"
        )
    return catalog


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="ukaudi")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()
    run(prefix=args.prefix, seed=args.seed, top_k=args.top_k)


if __name__ == "__main__":
    main()
