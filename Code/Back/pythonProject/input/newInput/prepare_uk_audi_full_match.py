"""
Prepare sampled-left / full-right Stage B match folders for UK Audi.

Protocol (demo-scale enhanced pool):
  - Right = FULL de-identified text pool (~7428), shuffled
  - Left  = sample of eligible structured entities (entities that have text)
  - Blocking = model+year soft-filter, then TF-IDF top-k (default k=50)
  - Hidden gold kept for offline eval only

Modes:
  dryrun: left_sample=100 → gleam_full/ukaudi_dryrun100_s{seed}_k{k}/
  sample: left_sample=N   → gleam_full/ukaudi_sample{N}_s{seed}_k{k}/

Usage:
  python prepare_uk_audi_full_match.py --mode dryrun --seed 42 --topk 50
  python prepare_uk_audi_full_match.py --mode sample --left-sample 300 --seed 42 --topk 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_uk_audi_pilot import (
    STRUCT_COLS,
    RAW_POOL,
    TEXT_POOL,
    build_topk_neighbors_constrained,
    verbalize_structured_row,
    write_topk_file,
)

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE / "gleam_full"

# Full-right needs larger k than closed pilot; model+year filter raises gold@k.
DEFAULT_TOPK = 50


def prepare_sampled_left_full_right(
    *,
    left_sample: int,
    seed: int,
    topk: int = DEFAULT_TOPK,
    out_name: str | None = None,
    text_pool: Path | None = None,
) -> Path:
    text_src = Path(text_pool) if text_pool is not None else TEXT_POOL
    if not text_src.is_absolute():
        text_src = HERE / text_src
    if not RAW_POOL.exists():
        raise FileNotFoundError(RAW_POOL)
    if not text_src.exists():
        raise FileNotFoundError(text_src)
    if left_sample <= 0:
        raise ValueError("left_sample must be > 0")
    if topk <= 0:
        raise ValueError("topk must be > 0")

    raw = pd.read_csv(RAW_POOL)
    text = pd.read_csv(text_src)
    text = text[text["has_text_description"] == True].copy()  # noqa: E712
    text["entity_id"] = text["entity_id"].astype(int)
    raw["entity_id"] = raw["entity_id"].astype(int)

    # Eligible = entities that have text (gold alignable for eval)
    eligible = sorted(set(text["entity_id"]) & set(raw["entity_id"]))
    if left_sample > len(eligible):
        raise ValueError(
            f"left_sample={left_sample} > eligible text entities={len(eligible)}"
        )

    rng = np.random.default_rng(seed)
    sampled_left = sorted(rng.choice(eligible, size=left_sample, replace=False).tolist())

    # ---- Right: FULL text pool, shuffled (no entity_id leakage) ----
    text_full = (
        text.drop_duplicates("entity_id")
        .set_index("entity_id")
        .loc[eligible]
        .reset_index()
    )
    shuffle_order = rng.permutation(len(text_full))
    shuffled = text_full.iloc[shuffle_order].reset_index(drop=True)
    right = pd.DataFrame(
        {
            "id": range(len(shuffled)),
            "description_text": shuffled["description_text"].astype(str).tolist(),
            "aspects": shuffled["aspects"].astype(str).tolist(),
            "prompt_version": shuffled["prompt_version"].astype(str).tolist(),
        }
    )
    entity_to_right = {
        int(e): int(i) for i, e in enumerate(shuffled["entity_id"].tolist())
    }

    # ---- Left: sampled structured rows ----
    struct = (
        raw[raw["entity_id"].isin(sampled_left)]
        .drop_duplicates("entity_id")
        .set_index("entity_id")
        .loc[sampled_left]
        .reset_index()
    )
    gold_text = (
        text[text["entity_id"].isin(sampled_left)]
        .drop_duplicates("entity_id")
        .set_index("entity_id")
        .loc[sampled_left]
        .reset_index()
    )

    left = struct[["entity_id"] + STRUCT_COLS].copy()
    left.insert(0, "id", range(left_sample))
    left_for_match = left.drop(columns=["entity_id"])

    gold = gold_text[["entity_id", "description_text", "aspects", "prompt_version"]].copy()
    gold.insert(0, "id", range(left_sample))

    entity_to_left = {int(e): int(i) for i, e in enumerate(left["entity_id"].tolist())}
    gt_rows = [
        {
            "ltable_id": entity_to_left[eid],
            "rtable_id": entity_to_right[eid],
            "label": 1,
            "entity_id": eid,
        }
        for eid in sampled_left
    ]
    ground_truth = pd.DataFrame(gt_rows)

    left_blocking = [
        verbalize_structured_row(r, for_blocking=True)
        for _, r in left_for_match.iterrows()
    ]
    left_matching = [
        verbalize_structured_row(r, for_blocking=False)
        for _, r in left_for_match.iterrows()
    ]
    right_strings = right["description_text"].tolist()
    left_models = left_for_match["model"].astype(str).tolist()
    left_years = [
        int(y) for y in pd.to_numeric(left_for_match["year"], errors="coerce").fillna(0)
    ]
    n_nodes, k, neighbor_rows, blocking_meta = build_topk_neighbors_constrained(
        left_blocking,
        right_strings,
        left_models,
        left_years,
        k=topk,
        require_model=True,
        year_tol=0,
    )

    if out_name is None:
        out_name = f"ukaudi_sample{left_sample}_s{seed}_k{k}"
    out_dir = OUT_ROOT / out_name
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

    top1 = top5 = gold_in_topk = 0
    for lid, pairs in enumerate(neighbor_rows):
        gold_r = int(
            ground_truth.loc[ground_truth["ltable_id"] == lid, "rtable_id"].iloc[0]
        )
        neigh = [p[0] for p in pairs]
        if gold_r in neigh[:1]:
            top1 += 1
        if gold_r in neigh[:5]:
            top5 += 1
        if gold_r in neigh:
            gold_in_topk += 1

    meta = {
        "phase": "B_full_demo",
        "scope": "sampled_left_full_right",
        "left_sample": left_sample,
        "seed": seed,
        "blocking_k": k,
        "eligible_text_entities": len(eligible),
        "pool_rows": int(len(raw)),
        "text_pool_rows": int(len(text_full)),
        "right_rows": int(len(right)),
        "sampled_entity_ids": sampled_left,
        "defaults": {
            "left_matching": True,
            "one_to_one_rule": "top1_conf_then_rank",
            "second_pass": False,
            "blocking_k": k,
        },
        "blocking_recall": {
            "gold_in_topk": gold_in_topk,
            "gold_in_top1": top1,
            "gold_in_top5": top5,
            "n": left_sample,
            "k": k,
        },
        "blocking_meta": blocking_meta,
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
        },
        "protocol": (
            "Sampled-left / full-right Stage B: left entities sampled from eligible "
            "text-bearing structured rows; right is the full de-identified text pool; "
            f"blocking = model+year filter then TF-IDF top-{k}; GLEAM-style LLM matching; "
            "hidden gold for eval only. Demo-scale enhanced pool — not full-left LLM matching."
        ),
        "text_source": str(text_src.name),
        "raw_source": str(RAW_POOL.name),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(
        description="Prepare sampled-left / full-right Stage B match folder"
    )
    p.add_argument(
        "--mode",
        choices=["dryrun", "sample"],
        default="dryrun",
        help="dryrun=100 left; sample=use --left-sample",
    )
    p.add_argument("--left-sample", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    p.add_argument(
        "--text-pool",
        type=str,
        default=None,
        help="Override text pool CSV (default: ukaudi_text_generated.csv)",
    )
    p.add_argument(
        "--out-suffix",
        type=str,
        default="",
        help="Append to out folder name, e.g. _v4",
    )
    args = p.parse_args()

    if args.mode == "dryrun":
        n = 100
        out_name = f"ukaudi_dryrun100_s{args.seed}_k{args.topk}"
    else:
        n = int(args.left_sample)
        out_name = f"ukaudi_sample{n}_s{args.seed}_k{args.topk}"
    if args.out_suffix:
        out_name = f"{out_name}{args.out_suffix}"

    text_pool = Path(args.text_pool) if args.text_pool else None
    out = prepare_sampled_left_full_right(
        left_sample=n,
        seed=args.seed,
        topk=args.topk,
        out_name=out_name,
        text_pool=text_pool,
    )
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    print(f"wrote {out}")
    print(json.dumps(meta["blocking_recall"], indent=2))
    print(json.dumps(meta["defaults"], indent=2))


if __name__ == "__main__":
    main()
