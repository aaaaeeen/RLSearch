"""
Export A3 field-aware rerank top-k as GLEAM topk_neighbors.txt.

Copies left/right/gt from a prepared dryrun pilot and replaces neighbors
with multi-block union → field_score rerank (same A3 as audit_field_aware_candidates).

Usage:
  python export_a3_topk_neighbors.py \\
    --pilot gleam_full/ukaudi_dryrun100_s42_k50_v4 \\
    --out gleam_full/ukaudi_dryrun100_s42_a3k20_v4 \\
    --k 20
"""
from __future__ import annotations

import argparse
import json
import shutil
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
from prepare_uk_audi_pilot import write_topk_file

HERE = Path(__file__).resolve().parent
COPY_FILES = [
    "structured.csv",
    "structured_with_gold.csv",
    "ground_truth.csv",
    "right.txt",
    "left_blocking.txt",
    "left_matching.txt",
    "text_no_id_shuffled.csv",
    "gold_text.csv",
]


def _build_a3_ranked(
    pilot: Path, k: int
) -> tuple[list[list[tuple[int, float]]], dict[str, Any]]:
    left = pd.read_csv(pilot / "structured.csv")
    right = pd.read_csv(pilot / "text_no_id_shuffled.csv")
    gt = pd.read_csv(pilot / "ground_truth.csv")
    left_block = (pilot / "left_blocking.txt").read_text(encoding="utf-8").splitlines()
    right_str = right["description_text"].astype(str).tolist()
    n_left = len(left)
    gold = {int(r.ltable_id): int(r.rtable_id) for r in gt.itertuples(index=False)}

    clues = [extract_right_clues(t) for t in right_str]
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

    sims = _tfidf_sims(left_block, right_str)
    left_rows = left.to_dict(orient="records")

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

    metrics = _gold_at_k(ranked_ids, gold, [10, 20, min(50, k)])
    metrics["avg_union_size"] = float(np.mean(union_sizes)) if union_sizes else 0.0
    metrics["n_left"] = n_left
    metrics["n_right"] = len(right_str)
    return neighbor_rows, metrics


def export_a3_pilot(*, src: Path, out: Path, k: int) -> dict[str, Any]:
    src = src.resolve()
    out = out.resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    out.mkdir(parents=True, exist_ok=True)

    for name in COPY_FILES:
        p = src / name
        if p.is_file():
            shutil.copy2(p, out / name)

    print(f"building A3 top-{k} from {src} …")
    neighbor_rows, metrics = _build_a3_ranked(src, k)
    write_topk_file(out / "topk_neighbors.txt", neighbor_rows, k)

    src_meta = {}
    src_meta_path = src / "meta.json"
    if src_meta_path.is_file():
        src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))

    meta = {
        "source_pilot": str(src.name),
        "candidate_generation": "A3_field_aware_rerank",
        "neighbor_k": k,
        "text_source": src_meta.get("text_source", "ukaudi_text_generated_v4.csv"),
        "defaults": {
            "left_matching": True,
            "one_to_one_rule": "top1_conf_then_rank",
            "second_pass": False,
            "blocking_k": k,
        },
        "a3_gold_at_k": {
            f"gold_at_{kk}": metrics.get(f"gold_at_{kk}")
            for kk in (10, 20, 50)
            if metrics.get(f"gold_at_{kk}") is not None
        },
        "a3_gold_at_k_rate": {
            f"gold_at_{kk}_rate": metrics.get(f"gold_at_{kk}_rate")
            for kk in (10, 20, 50)
            if metrics.get(f"gold_at_{kk}_rate") is not None
        },
        "avg_union_size": metrics.get("avg_union_size"),
        "n_left": metrics.get("n_left"),
        "n_right": metrics.get("n_right"),
        "files": {
            "topk_neighbors": "topk_neighbors.txt",
            "left_matching_txt": "left_matching.txt",
            "left_blocking_txt": "left_blocking.txt",
        },
        "note": (
            "Neighbors are A3 multi-block union → field_score rerank. "
            "Source pilot A1 topk_neighbors.txt was not overwritten."
        ),
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out}")
    print(json.dumps(meta["a3_gold_at_k_rate"], indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Export A3 top-k neighbors for LLM matching")
    ap.add_argument(
        "--pilot",
        type=Path,
        default=HERE / "gleam_full" / "ukaudi_dryrun100_s42_k50_v4",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "gleam_full" / "ukaudi_dryrun100_s42_a3k20_v4",
    )
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    export_a3_pilot(src=args.pilot, out=args.out, k=int(args.k))


if __name__ == "__main__":
    main()
