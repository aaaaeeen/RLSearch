"""
Prepare UK Audi N=1000 closed-world / batch-level Stage B task.

Protocol:
  1. Sample enhanced_pool_size entities from FULL structured pool (seed)
  2. Right = v4 texts for those entities that have descriptions (~70%)
  3. Strip entity_id from right, shuffle
  4. Hidden gold only for matchable lefts
  5. Field-aware (A3) top-k neighbors within this closed right set

Usage:
  python prepare_uk_audi_closed_batch.py --n 1000 --seed 42 --topk 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_field_aware_candidates import (
    _gold_at_k,
    _norm_fuel,
    _norm_model,
    _norm_trans,
    _tfidf_sims,
    extract_right_clues,
    field_score,
)
from prepare_uk_audi_pilot import (
    STRUCT_COLS,
    verbalize_structured_row,
    write_topk_file,
)

HERE = Path(__file__).resolve().parent
RAW_POOL = HERE / "ukaudi_entity_pool_raw.csv"
TEXT_POOL = HERE / "ukaudi_text_generated_v4.csv"
OUT_ROOT = HERE / "gleam_closed"


def build_field_aware_topk(
    left_df: pd.DataFrame,
    left_blocking: list[str],
    right_strings: list[str],
    gold_by_left: dict[int, int],
    k: int,
) -> tuple[list[list[tuple[int, float]]], dict[str, Any]]:
    clues = [extract_right_clues(t) for t in right_strings]
    by_model_year: dict[tuple[str, int], list[int]] = {}
    by_model_fuel_trans: dict[tuple[str, str, str], list[int]] = {}
    for j, c in enumerate(clues):
        if not c["model"]:
            continue
        for y in c["years"] or ([c["year"]] if c["year"] else []):
            by_model_year.setdefault((c["model"], int(y)), []).append(j)
        if c["fuel"] and c["transmission"]:
            by_model_fuel_trans.setdefault(
                (c["model"], c["fuel"], c["transmission"]), []
            ).append(j)

    sims = _tfidf_sims(left_blocking, right_strings)
    left_rows = left_df.to_dict(orient="records")
    neighbor_rows: list[list[tuple[int, float]]] = []
    ranked_ids: list[list[int]] = []
    union_sizes: list[int] = []

    for i, lr in enumerate(left_rows):
        model = _norm_model(lr.get("model"))
        year = int(lr["year"]) if pd.notna(lr.get("year")) else None
        fuel = _norm_fuel(str(lr.get("fuelType") or ""))
        trans = _norm_trans(str(lr.get("transmission") or ""))
        cand: set[int] = set()
        if model and year is not None:
            for dy in (-1, 0, 1):
                cand.update(by_model_year.get((model, year + dy), []))
        if model and fuel and trans:
            cand.update(by_model_fuel_trans.get((model, fuel, trans), []))
        order = np.argsort(-sims[i], kind="mergesort")[:50]
        cand.update(int(j) for j in order)
        union_sizes.append(len(cand))
        if not cand:
            scored = [(float(sims[i, j]), int(j)) for j in order[:k]]
        else:
            scored = []
            for j in cand:
                s = field_score(lr, clues[j], float(sims[i, j]))
                scored.append((s, int(j)))
            scored.sort(key=lambda x: (-x[0], x[1]))
            scored = scored[:k]
        ranked_ids.append([j for _, j in scored])
        neighbor_rows.append([(j, float(s)) for s, j in scored])

    # gold@k only among matchable lefts present in gold_by_left
    metrics = _gold_at_k(ranked_ids, gold_by_left, [1, 5, 10, 20, min(50, k)])
    metrics["avg_union_size"] = float(np.mean(union_sizes)) if union_sizes else 0.0
    metrics["n_left_all"] = len(left_rows)
    metrics["n_right"] = len(right_strings)
    metrics["n_matchable"] = len(gold_by_left)
    return neighbor_rows, metrics


def prepare(
    *,
    n: int = 1000,
    seed: int = 42,
    topk: int = 20,
    text_pool: Path | None = None,
    raw_pool: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    raw_path = raw_pool or RAW_POOL
    text_path = text_pool or TEXT_POOL
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if not text_path.is_file():
        raise FileNotFoundError(text_path)

    raw = pd.read_csv(raw_path)
    text = pd.read_csv(text_path)
    text = text[text["has_text_description"] == True].copy()  # noqa: E712
    raw["entity_id"] = raw["entity_id"].astype(int)
    text["entity_id"] = text["entity_id"].astype(int)
    raw = raw.drop_duplicates("entity_id")
    text = text.drop_duplicates("entity_id")

    all_ids = sorted(raw["entity_id"].tolist())
    if n > len(all_ids):
        raise ValueError(f"n={n} > raw pool size={len(all_ids)}")

    rng = np.random.default_rng(seed)
    sampled = sorted(rng.choice(all_ids, size=n, replace=False).tolist())

    struct = (
        raw.set_index("entity_id").loc[sampled].reset_index()
    )
    text_ids = set(text["entity_id"].tolist())
    matchable_eids = [eid for eid in sampled if eid in text_ids]
    unmatchable_eids = [eid for eid in sampled if eid not in text_ids]

    left = struct[["entity_id"] + [c for c in STRUCT_COLS if c in struct.columns]].copy()
    left.insert(0, "id", range(n))
    left_for_match = left.drop(columns=["entity_id"])

    gold_text = (
        text[text["entity_id"].isin(matchable_eids)]
        .set_index("entity_id")
        .loc[matchable_eids]
        .reset_index()
    )
    n_right = len(gold_text)
    gold = gold_text[["entity_id", "description_text", "aspects", "prompt_version"]].copy()
    gold.insert(0, "id", range(n_right))

    shuffle_order = rng.permutation(n_right)
    shuffled = gold.iloc[shuffle_order].reset_index(drop=True)
    right = pd.DataFrame(
        {
            "id": range(n_right),
            "description_text": shuffled["description_text"].astype(str).tolist(),
            "aspects": shuffled["aspects"].astype(str).tolist(),
            "prompt_version": shuffled["prompt_version"].astype(str).tolist(),
        }
    )

    entity_to_left = {int(e): int(i) for i, e in enumerate(left["entity_id"].tolist())}
    entity_to_right = {
        int(e): int(i) for i, e in enumerate(shuffled["entity_id"].tolist())
    }
    gt_rows = [
        {
            "ltable_id": entity_to_left[eid],
            "rtable_id": entity_to_right[eid],
            "label": 1,
            "entity_id": eid,
        }
        for eid in matchable_eids
    ]
    ground_truth = pd.DataFrame(gt_rows)
    gold_by_left = {int(r["ltable_id"]): int(r["rtable_id"]) for r in gt_rows}
    matchable_left_ids = sorted(gold_by_left.keys())

    left_blocking = [
        verbalize_structured_row(r, for_blocking=True)
        for _, r in left_for_match.iterrows()
    ]
    left_matching = [
        verbalize_structured_row(r, for_blocking=False)
        for _, r in left_for_match.iterrows()
    ]
    right_strings = right["description_text"].tolist()

    k = min(topk, n_right)
    neighbor_rows, cand_metrics = build_field_aware_topk(
        left_for_match, left_blocking, right_strings, gold_by_left, k
    )

    out_dir = out_dir or OUT_ROOT / f"ukaudi_n{n}_s{seed}_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    left.to_csv(out_dir / "structured_with_gold.csv", index=False)
    left_for_match.to_csv(out_dir / "structured.csv", index=False)
    gold.to_csv(out_dir / "gold_text.csv", index=False)
    right.to_csv(out_dir / "text_no_id_shuffled.csv", index=False)
    right["description_text"].to_csv(out_dir / "right.txt", index=False, header=False)
    (out_dir / "left_blocking.txt").write_text(
        "\n".join(left_blocking) + "\n", encoding="utf-8"
    )
    (out_dir / "left_matching.txt").write_text(
        "\n".join(left_matching) + "\n", encoding="utf-8"
    )
    ground_truth.to_csv(out_dir / "ground_truth.csv", index=False)
    write_topk_file(out_dir / "topk_neighbors.txt", neighbor_rows, k)
    (out_dir / "matchable_left_ids.json").write_text(
        json.dumps(matchable_left_ids, indent=2), encoding="utf-8"
    )

    g20 = cand_metrics.get("gold_at_20_rate")
    g50 = cand_metrics.get("gold_at_50_rate") or cand_metrics.get(
        f"gold_at_{min(50, k)}_rate"
    )
    gate_pass = g20 is not None and g20 >= 0.80

    run_meta = {
        "pool_type": "closed_world_batch",
        "enhanced_pool_size": n,
        "seed": seed,
        "text_pool": text_path.name,
        "raw_pool": raw_path.name,
        "left_count": n,
        "right_count": n_right,
        "matchable_left_count": len(matchable_eids),
        "unmatchable_left_count": len(unmatchable_eids),
        "candidate_generation": "A3_field_aware_rerank",
        "neighbor_k": k,
        "matching_defaults": {
            "left_matching": True,
            "one_to_one_rule": "top1_conf_then_rank",
            "second_pass": False,
        },
        "full_right_status": "stress_test_only",
        "candidate_gate": {
            "gold_at_20_rate": g20,
            "gold_at_50_rate": g50,
            "threshold_gold_at_20": 0.80,
            "passed": gate_pass,
        },
        "candidate_metrics": cand_metrics,
        "sampled_entity_ids": sampled,
        "matchable_entity_ids": matchable_eids,
        "files": {
            "structured": "structured.csv",
            "structured_with_gold": "structured_with_gold.csv",
            "gold_text": "gold_text.csv",
            "text_no_id_shuffled": "text_no_id_shuffled.csv",
            "right_txt": "right.txt",
            "left_blocking_txt": "left_blocking.txt",
            "left_matching_txt": "left_matching.txt",
            "ground_truth": "ground_truth.csv",
            "topk_neighbors": "topk_neighbors.txt",
            "matchable_left_ids": "matchable_left_ids.json",
        },
        "protocol": (
            "Sample N from full structured pool; right = v4 texts for sampled "
            "entities that have descriptions; strip ids; shuffle; A3 field-aware "
            "topk within closed right set. Hidden gold for matchable lefts only."
        ),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # alias for tools that look for meta.json
    (out_dir / "meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"wrote {out_dir}")
    print(
        f"left={n} right={n_right} matchable={len(matchable_eids)} "
        f"unmatchable={len(unmatchable_eids)}"
    )
    print(
        f"candidate gold@20={g20} gold@50={g50} gate_pass={gate_pass} k={k}"
    )
    return out_dir


def rebuild_topk(out_dir: Path, topk: int) -> dict[str, Any]:
    """Rebuild field-aware neighbors at a new k (candidate gate rescue)."""
    out_dir = out_dir.resolve()
    left_for_match = pd.read_csv(out_dir / "structured.csv")
    right = pd.read_csv(out_dir / "text_no_id_shuffled.csv")
    gt = pd.read_csv(out_dir / "ground_truth.csv")
    left_blocking = (out_dir / "left_blocking.txt").read_text(encoding="utf-8").splitlines()
    gold_by_left = {
        int(r.ltable_id): int(r.rtable_id) for r in gt.itertuples(index=False)
    }
    k = min(topk, len(right))
    neighbor_rows, cand_metrics = build_field_aware_topk(
        left_for_match,
        left_blocking,
        right["description_text"].astype(str).tolist(),
        gold_by_left,
        k,
    )
    write_topk_file(out_dir / "topk_neighbors.txt", neighbor_rows, k)
    meta_path = out_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    g20 = cand_metrics.get("gold_at_20_rate")
    g50 = cand_metrics.get("gold_at_50_rate") or cand_metrics.get(
        f"gold_at_{min(50, k)}_rate"
    )
    meta["neighbor_k"] = k
    meta["candidate_metrics"] = cand_metrics
    meta["candidate_gate"] = {
        "gold_at_20_rate": g20,
        "gold_at_50_rate": g50,
        "threshold_gold_at_20": 0.80,
        "passed": bool(g20 is not None and g20 >= 0.80),
        "rescued_with_k": k,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"rebuilt topk={k} gold@20={g20} gold@50={g50} pass={meta['candidate_gate']['passed']}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare N=1000 closed-world batch matching task")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--text-pool", type=Path, default=TEXT_POOL)
    ap.add_argument("--raw", type=Path, default=RAW_POOL)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--rebuild-topk-only",
        type=Path,
        default=None,
        help="Only rebuild topk_neighbors in an existing task dir",
    )
    args = ap.parse_args()
    if args.rebuild_topk_only:
        rebuild_topk(args.rebuild_topk_only, args.topk)
        return
    prepare(
        n=args.n,
        seed=args.seed,
        topk=args.topk,
        text_pool=args.text_pool,
        raw_pool=args.raw,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
