#!/usr/bin/env python3
"""
Build official enriched entity pool from GLEAM matched_pairs (Stage B).

Stage A entity_id join is NOT used here. Text is attached only via matching:

  structured (left) + matched_pairs_final + text_no_id_shuffled (right)
    → entity gets description/aspects from matched text_id
    → extract sparse text scores
    → {prefix}_entity_pool_enriched_matched.csv

Stage A oracle pool (entity_id join) remains available as
  {prefix}_entity_pool_enriched_oracle.csv for upper-bound comparison only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from extract_and_profile_attributes import (  # noqa: E402
    ASPECT_TO_ATTR,
    extract_long,
    long_to_wide,
    profile_structured_extras,
    profile_text_attributes,
    recommend_top,
    STRUCTURED_CORE,
    STRUCTURED_EXTRA,
)


def _load_right_texts(pilot_dir: Path, text_pool: Path | None) -> pd.DataFrame:
    right_path = pilot_dir / "text_no_id_shuffled.csv"
    if not right_path.is_file():
        raise FileNotFoundError(right_path)
    right = pd.read_csv(right_path)
    if "id" not in right.columns or "description_text" not in right.columns:
        raise ValueError(f"{right_path} must have id, description_text")

    # Older pilots omitted aspects; recover by exact description join to frozen text pool
    if "aspects" not in right.columns or right["aspects"].isna().all():
        if text_pool is None or not text_pool.is_file():
            raise FileNotFoundError(
                "Right texts lack aspects; pass --text-pool ukaudi_text_generated.csv "
                "to recover aspects by description (no entity_id join)."
            )
        pool = pd.read_csv(text_pool)
        need = ["description_text", "aspects"]
        if "prompt_version" in pool.columns:
            need.append("prompt_version")
        pool = pool[need].drop_duplicates("description_text")
        right = right.drop(columns=[c for c in ("aspects", "prompt_version") if c in right.columns], errors="ignore")
        right = right.merge(pool, on="description_text", how="left")
        n_miss = int(right["aspects"].isna().sum()) if "aspects" in right.columns else len(right)
        if n_miss:
            print(f"WARNING: {n_miss}/{len(right)} right texts could not recover aspects by description")
    if "prompt_version" not in right.columns:
        right["prompt_version"] = ""
    if "aspects" not in right.columns:
        right["aspects"] = ""
    return right


def _load_pairs(pilot_dir: Path, pairs_name: str) -> pd.DataFrame:
    # Allow absolute / relative path to adjusted matched_pairs_final from a matching_run
    candidate = Path(pairs_name)
    if candidate.is_file():
        path = candidate
    else:
        path = pilot_dir / pairs_name
    if not path.is_file():
        # fallback to top1 matched_pairs.csv
        alt = pilot_dir / "matched_pairs.csv"
        if Path(pairs_name).name != "matched_pairs.csv" and alt.is_file():
            print(f"WARNING: {path} missing; falling back to {alt.name}")
            path = alt
        else:
            raise FileNotFoundError(path)
    pairs = pd.read_csv(path)
    if "entity_id" not in pairs.columns:
        swg = pilot_dir / "structured_with_gold.csv"
        if "ltable_id" not in pairs.columns or not swg.is_file():
            raise ValueError("pairs need entity_id or ltable_id + structured_with_gold.csv")
        left = pd.read_csv(swg)
        id_map = {int(r.id): int(r.entity_id) for r in left.itertuples(index=False)}
        pairs = pairs.copy()
        pairs["entity_id"] = pairs["ltable_id"].map(lambda x: id_map.get(int(x)))
    if "text_id" not in pairs.columns:
        if "rtable_id" in pairs.columns:
            pairs = pairs.rename(columns={"rtable_id": "text_id"})
        else:
            raise ValueError("pairs need text_id or rtable_id")
    # one row per entity (already top1 in matched_pairs_final)
    pairs = pairs.dropna(subset=["entity_id", "text_id"]).copy()
    pairs["entity_id"] = pairs["entity_id"].astype(int)
    pairs["text_id"] = pairs["text_id"].astype(int)
    pairs = pairs.drop_duplicates("entity_id", keep="first")
    return pairs


def build_matched_enriched(
    pilot_dir: Path,
    raw_path: Path,
    text_pool: Path | None,
    pairs_name: str,
    prefix: str,
    seed: int,
    top_k: int,
    scope: str,
    *,
    out_tag: str | None = None,
    sync_canonical: bool = False,
    pool_type_meta: dict[str, Any] | None = None,
    deid_dir: Path | None = None,
    text_run_dir: Path | None = None,
    core4_config: Path | None = None,
) -> dict[str, Any]:
    pilot_dir = pilot_dir.resolve()
    pairs = _load_pairs(pilot_dir, pairs_name)
    schema_mode = deid_dir is not None
    if schema_mode:
        right = pd.read_csv(pilot_dir / "text_no_id_shuffled.csv")
        for c in ("aspects", "prompt_version"):
            if c not in right.columns:
                right[c] = ""
    else:
        right = _load_right_texts(pilot_dir, text_pool)
    raw = pd.read_csv(raw_path)
    raw["entity_id"] = raw["entity_id"].astype(int)

    right_idx = right.set_index("id", drop=False)
    attach_rows = []
    for r in pairs.itertuples(index=False):
        tid = int(r.text_id)
        if tid not in right_idx.index:
            continue
        t = right_idx.loc[tid]
        # if duplicate index, take first
        if isinstance(t, pd.DataFrame):
            t = t.iloc[0]
        attach_rows.append(
            {
                "entity_id": int(r.entity_id),
                "description_text": str(t["description_text"]),
                "aspects": str(t.get("aspects", "") or ""),
                "prompt_version": str(t.get("prompt_version", "") or ""),
                "matched_text_id": tid,
                "matching_confidence": getattr(r, "matching_confidence", getattr(r, "confidence", None)),
                "candidate_rank": getattr(r, "candidate_rank", None),
                "tfidf_score": getattr(r, "tfidf_score", None),
                "matching_reason": getattr(r, "matching_reason", getattr(r, "reason", "")),
                "match_strategy": getattr(r, "match_strategy", pairs_name),
                "text_source": "gleam_match",
                "anonymous_text_id": (
                    str(t["anonymous_text_id"]) if "anonymous_text_id" in t.index else None
                ),
            }
        )
    attach = pd.DataFrame(attach_rows)
    if attach.empty:
        raise SystemExit("No pairs could be joined to right texts")

    swg = pilot_dir / "structured_with_gold.csv"
    if scope == "pilot":
        if not swg.is_file():
            raise FileNotFoundError(swg)
        left_entities = pd.read_csv(swg)["entity_id"].astype(int).tolist()
        base = raw[raw["entity_id"].isin(left_entities)].copy()
        # preserve pilot left order
        order = {eid: i for i, eid in enumerate(left_entities)}
        base["_ord"] = base["entity_id"].map(order)
        base = base.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    elif scope == "full_raw":
        base = raw.copy()
    else:
        raise ValueError("scope must be pilot|full_raw")

    enriched = base.merge(attach, on="entity_id", how="left")
    enriched["missing_text"] = enriched["description_text"].isna()
    enriched["text_source"] = enriched["text_source"].fillna("unmatched")

    n_pool = len(enriched)
    n_text = int((~enriched["missing_text"]).sum())
    schema_info: dict[str, Any] = {}
    if schema_mode:
        import schema_enrich as se

        matrix = pd.read_csv(Path(deid_dir) / "text_attribute_matrix_no_id.csv")
        aspects = se.aspect_set(text_run_dir, list(matrix.columns))
        enriched = se.attach_scores(enriched, matrix, aspects)
        long_df = se.to_long(enriched, aspects)
        score_cols = [c for c in enriched.columns if any(c == f"{a['name']}{s}" for a in aspects for s in se.SCORE_SUFFIXES)]
        wide = enriched[["entity_id", *score_cols]].copy()
        c4 = json.loads(Path(core4_config).read_text(encoding="utf-8")) if core4_config else {}
        core, extras = se.structured_columns(enriched, list(c4.get("selected_core_attributes") or []))
        schema_cols = []
        try:
            from structure.soft_aspects import build_dataset_context

            prefix_id = str(prefix or "")
            ctx = build_dataset_context(prefix_id) if prefix_id else {}
            schema_cols = list((ctx or {}).get("columns") or [])
        except Exception:
            schema_cols = []
        filters = se.filter_only_columns(enriched, core, extras, schema_columns=schema_cols)
        text_profiles = se.profile_text_aspects(enriched, aspects, core + extras)
        struct_profiles = se.profile_structured(
            enriched, core, extras, dict(c4.get("preference_directions") or {})
        )
        filter_profiles = se.profile_filter_only(enriched, filters)
        catalog_attrs = struct_profiles + filter_profiles + text_profiles
        top = se.recommend(catalog_attrs, top_k)
        schema_info = {
            "extraction_method": "step3_scores_via_deid_matrix",
            "aspects": aspects,
            "aspect_source": aspects[0]["aspect_source"] if aspects else None,
            "core_fixed_attributes": core,
            "structured_extra_attributes": extras,
            "filter_only_attributes": filters,
            "candidate_text_attributes": [f"{a['name']}_score" for a in aspects],
            "score_source": str(Path(deid_dir) / "text_attribute_matrix_no_id.csv"),
        }
    else:
        # Extract scores only from matched texts (Stage B)
        text_df = enriched.loc[
            ~enriched["missing_text"],
            ["entity_id", "description_text", "aspects", "prompt_version"],
        ].copy()
        long_df = extract_long(text_df, seed=seed)
        wide = long_to_wide(long_df, enriched["entity_id"].astype(int).tolist())
        # drop previous score cols if re-run — do NOT drop matching_confidence
        drop_score_cols = []
        for c in enriched.columns:
            if c.endswith("_evidence"):
                drop_score_cols.append(c)
            elif c.endswith("_score") and c != "tfidf_score":
                drop_score_cols.append(c)
            elif c.endswith("_confidence") and c != "matching_confidence":
                drop_score_cols.append(c)
        enriched = enriched.drop(columns=drop_score_cols, errors="ignore")
        enriched = enriched.merge(wide, on="entity_id", how="left")

        text_profiles = profile_text_attributes(long_df, enriched, n_pool, n_text)
        struct_profiles = profile_structured_extras(enriched)
        catalog_attrs = struct_profiles + text_profiles
        top = recommend_top(catalog_attrs, top_k=top_k)

    tag = f"_{out_tag}" if out_tag else ""
    out_enriched = HERE / f"{prefix}_entity_pool_enriched_matched{tag}.csv"
    out_long = HERE / f"{prefix}_extracted_attributes_long_matched{tag}.csv"
    out_wide = HERE / f"{prefix}_extracted_attributes_matched{tag}.csv"
    out_catalog = HERE / (f"attribute_catalog{tag}.json" if out_tag else "attribute_catalog.json")
    out_meta = HERE / f"{prefix}_entity_pool_enriched_matched{tag}_meta.json"

    long_df.to_csv(out_long, index=False)
    wide.to_csv(out_wide, index=False)
    enriched.to_csv(out_enriched, index=False)

    # Match quality vs gold (pilot only)
    gold_eval: dict[str, Any] = {}
    gt_path = pilot_dir / "ground_truth.csv"
    if gt_path.is_file() and "ltable_id" in pairs.columns:
        gt = pd.read_csv(gt_path)
        gold_map = {
            int(r.ltable_id): int(r.rtable_id)
            for r in gt.itertuples(index=False)
        }
        correct = 0
        total = 0
        for r in pairs.itertuples(index=False):
            if not hasattr(r, "ltable_id"):
                break
            lid = int(r.ltable_id)
            if lid not in gold_map:
                continue
            total += 1
            if int(r.text_id) == gold_map[lid]:
                correct += 1
        gold_eval = {
            "matched_left_evaluated": total,
            "exact_gold_matches": correct,
            "top1_accuracy_vs_gold": (correct / total) if total else None,
        }

    catalog = {
        "dataset_prefix": prefix,
        "pool_type": "enriched_matched_closed_world_batch" if out_tag else "enriched_matched",
        "text_join": "gleam_matched_pairs",
        "extraction_method": "semi_open_aspect_evidence_heuristic_v1",
        "seed": seed,
        "pool_rows": n_pool,
        "text_rows": n_text,
        "matched_pair_rows": int(len(pairs)),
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
                "Official enrichment attaches text via GLEAM matched_pairs only. "
                "Stage A entity_id join is oracle/comparison, not the training default."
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
            "enriched_matched": out_enriched.name,
            "extracted_long_matched": out_long.name,
            "extracted_wide_matched": out_wide.name,
            "pilot_dir": str(pilot_dir),
            "pairs_file": pairs_name,
        },
        "match_eval_vs_gold": gold_eval,
    }
    if schema_info:
        catalog.update(schema_info)
    if pool_type_meta:
        catalog.update(pool_type_meta)
    out_catalog.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "phase": "B_enrich_from_gleam",
        "prefix": prefix,
        "scope": scope,
        "out_tag": out_tag,
        "pilot_dir": str(pilot_dir),
        "pairs_file": pairs_name,
        "match_strategy": (
            str(attach["match_strategy"].dropna().iloc[0])
            if attach["match_strategy"].notna().any()
            else None
        ),
        "raw_rows": int(len(raw)),
        "enriched_rows": n_pool,
        "matched_with_text": n_text,
        "unmatched_in_scope": int(enriched["missing_text"].sum()),
        "match_eval_vs_gold": gold_eval,
        "outputs": {
            "enriched_matched": out_enriched.name,
            "catalog": out_catalog.name,
            "meta": out_meta.name,
        },
        "note": (
            "Text/attributes attached only through GLEAM matching. "
            "Do not use entity_id join for the official enriched pool."
        ),
    }
    if schema_info:
        meta["extraction_method"] = schema_info["extraction_method"]
        meta["aspect_source"] = schema_info["aspect_source"]
        meta["text_score_attributes"] = schema_info["candidate_text_attributes"]
    if pool_type_meta:
        meta.update(pool_type_meta)
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if sync_canonical and out_tag:
        canon_enriched = HERE / f"{prefix}_entity_pool_enriched_matched.csv"
        canon_catalog = HERE / "attribute_catalog.json"
        canon_meta = HERE / f"{prefix}_entity_pool_enriched_matched_meta.json"
        canon_enriched.write_bytes(out_enriched.read_bytes())
        canon_catalog.write_bytes(out_catalog.read_bytes())
        canon_meta.write_bytes(out_meta.read_bytes())
        print(f"Synced canonical → {canon_enriched.name}, {canon_catalog.name}")

    print(f"Matched pairs: {len(pairs)}")
    print(f"Enriched scope={scope}: rows={n_pool}, with_text={n_text}, unmatched={meta['unmatched_in_scope']}")
    if gold_eval.get("top1_accuracy_vs_gold") is not None:
        print(
            f"vs gold Top1 Acc: {gold_eval['top1_accuracy_vs_gold']:.3f} "
            f"({gold_eval['exact_gold_matches']}/{gold_eval['matched_left_evaluated']})"
        )
    print(f"Wrote {out_enriched.name}")
    print(f"Wrote {out_catalog.name} (from matched pool)")
    print(f"Wrote {out_meta.name}")
    print("Recommended top supplements:")
    for r in catalog["recommended_top"]:
        print(
            f"  #{r['rank']} {r['name']} value={r['attribute_value_score']} "
            f"cov_text={r.get('coverage_among_text')} conf={r.get('average_confidence')}"
        )
    return meta


def ensure_oracle_renamed(prefix: str) -> None:
    """If legacy Stage A enriched exists, keep a clear oracle copy."""
    legacy = HERE / f"{prefix}_entity_pool_enriched.csv"
    oracle = HERE / f"{prefix}_entity_pool_enriched_oracle.csv"
    if legacy.is_file() and not oracle.is_file():
        # copy not move: avoid breaking old references mid-transition
        oracle.write_bytes(legacy.read_bytes())
        print(f"Copied Stage A oracle pool → {oracle.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build enriched pool from GLEAM matched_pairs")
    ap.add_argument(
        "--pilot",
        type=Path,
        default=HERE / "gleam_pilot" / "pilot_n100_s42",
        help="Pilot dir with matched_pairs_final + text_no_id_shuffled",
    )
    ap.add_argument("--pairs", type=str, default="matched_pairs_final.csv")
    ap.add_argument("--raw", type=Path, default=HERE / "ukaudi_entity_pool_raw.csv")
    ap.add_argument("--text-pool", type=Path, default=HERE / "ukaudi_text_generated_v4.csv")
    ap.add_argument("--prefix", type=str, default="ukaudi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument(
        "--scope",
        choices=["pilot", "full_raw"],
        default="pilot",
        help="pilot=only left entities in this pilot; full_raw=attach into entire raw pool",
    )
    ap.add_argument(
        "--out-tag",
        type=str,
        default=None,
        help="Versioned suffix, e.g. n1000_v4 → ukaudi_entity_pool_enriched_matched_n1000_v4.csv",
    )
    ap.add_argument(
        "--sync-canonical",
        action="store_true",
        help="Also overwrite ukaudi_entity_pool_enriched_matched.csv + attribute_catalog.json",
    )
    ap.add_argument(
        "--deid-dir",
        type=Path,
        default=None,
        help="Schema-driven mode: take Step 3 scores from this De-ID run's anonymous matrix",
    )
    ap.add_argument("--text-run-dir", type=Path, default=None, help="Text run (aspect_profiles.json)")
    ap.add_argument("--core4-config", type=Path, default=None, help="core4_config.json (core attrs + directions)")
    args = ap.parse_args()

    ensure_oracle_renamed(args.prefix)
    raw = args.raw if args.raw.is_absolute() else HERE / args.raw
    text_pool = args.text_pool if args.text_pool.is_absolute() else HERE / args.text_pool
    pilot = args.pilot if args.pilot.is_absolute() else HERE / args.pilot

    pool_meta = None
    if args.out_tag:
        pool_meta = {
            "pool_type": "closed_world_batch",
            "enhanced_pool_size": 1000 if "n1000" in args.out_tag else None,
            "text_pool": text_pool.name if text_pool.is_file() else None,
            "matching_strategy": "left_matching_top1_conf_then_rank",
            "second_pass": False,
            "full_right_status": "stress_test_only",
        }

    build_matched_enriched(
        pilot_dir=pilot,
        raw_path=raw,
        text_pool=text_pool if text_pool.is_file() else None,
        pairs_name=args.pairs,
        prefix=args.prefix,
        seed=args.seed,
        top_k=args.top_k,
        scope=args.scope,
        out_tag=args.out_tag,
        sync_canonical=args.sync_canonical,
        pool_type_meta=pool_meta,
        deid_dir=args.deid_dir,
        text_run_dir=args.text_run_dir,
        core4_config=args.core4_config,
    )


if __name__ == "__main__":
    main()
