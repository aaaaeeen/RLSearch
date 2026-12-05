"""
Step 5 closed-world batch preparation, schema-driven (any dataset).

Consumes the Step 4 De-ID batch as-is (no re-sampling):
  structured_left.csv, right_text_no_id_shuffled.csv, gold_mapping_hidden.csv
and the dataset Matching Profile (matching_profile.json).

Blocking methods:
  gleam_graph   official GLEAM GenRWBlockerNgramSqt (run in WSL; this script writes
                gleam_input/ and `--finalize` scores the neighbors it returns)
  tfidf         TF-IDF cosine over the profile verbalization (no WSL)
  a3_vehicle    A3 field-aware vehicle baseline (needs model/year/fuelType/transmission)

Writes the same pilot layout the GLEAM matcher / refine / Step 6 already read.
Hidden gold is used only for candidate recall metrics, never for candidates.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

import matching_profile as mp  # noqa: E402

VEHICLE_COLS = ("model", "year", "fuelType", "transmission")
KS = (1, 5, 10, 20, 50)


def _one_line(s: Any) -> str:
    return re.sub(r"[\r\n]+", " ", str(s or "")).strip()


def load_batch(deid_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    left = pd.read_csv(deid_dir / "structured_left.csv")
    right = pd.read_csv(deid_dir / "right_text_no_id_shuffled.csv")
    gold_raw = pd.read_csv(deid_dir / "gold_mapping_hidden.csv")
    if "generated_text" in right.columns and "description_text" not in right.columns:
        right = right.rename(columns={"generated_text": "description_text"})
    anon_to_rid = {str(a): i for i, a in enumerate(right["anonymous_text_id"].astype(str))}
    eid_to_anon = dict(zip(gold_raw["entity_id"].astype(int), gold_raw["anonymous_text_id"].astype(str)))
    gold: dict[int, int] = {}
    for i, eid in enumerate(left["entity_id"].astype(int).tolist()):
        anon = eid_to_anon.get(int(eid))
        if anon is not None and anon in anon_to_rid:
            gold[i] = anon_to_rid[anon]
    return left, right, gold


def candidate_metrics(neighbor_ids: list[list[int]], gold: dict[int, int], k: int) -> dict[str, Any]:
    ranks = []
    for lid, rid in gold.items():
        row = neighbor_ids[lid][:k] if lid < len(neighbor_ids) else []
        ranks.append(row.index(rid) + 1 if rid in row else None)
    n = len(gold)
    out: dict[str, Any] = {"n_matchable": n, "candidate_k": k}
    for kk in KS:
        if kk > k:
            continue
        hit = sum(1 for r in ranks if r is not None and r <= kk)
        out[f"gold_at_{kk}"] = hit
        out[f"gold_at_{kk}_rate"] = round(hit / n, 4) if n else None
    out["mrr"] = round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 4) if n else None
    found = [r for r in ranks if r]
    out["median_rank_among_hits"] = float(np.median(found)) if found else None
    out["miss_at_k"] = n - len(found)
    return out


def _parse_topk(path: Path) -> tuple[list[list[tuple[int, float]]], int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    n, k = (int(x) for x in lines[0].split()[:2])
    rows = []
    for line in lines[1 : n + 1]:
        rows.append(
            [(int(a), float(b)) for a, b in re.findall(r"\((\d+),\s*([-+eE0-9.]+)\)", line)][:k]
        )
    return rows, k


def _tfidf_topk(left_strings: list[str], right_strings: list[str], k: int):
    from prepare_uk_audi_pilot import build_topk_neighbors

    _, k, rows = build_topk_neighbors(left_strings, right_strings, k=k)
    return rows, k


def _a3_topk(left_df: pd.DataFrame, left_blocking: list[str], right_strings: list[str], gold, k: int):
    from prepare_uk_audi_closed_batch import build_field_aware_topk

    missing = [c for c in VEHICLE_COLS if c not in left_df.columns]
    if missing:
        raise ValueError(f"a3_vehicle baseline needs vehicle columns; missing {missing}")
    rows, _ = build_field_aware_topk(left_df, left_blocking, right_strings, gold, k)
    return rows, k


def prepare(
    *,
    deid_dir: Path,
    profile_path: Path,
    out_dir: Path,
    topk: int,
    blocking: str,
    walk_len: int = 5,
    context_path: Path | None = None,
) -> dict:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    ctx = json.loads(context_path.read_text(encoding="utf-8")) if context_path and context_path.is_file() else {}
    cols_meta = mp._context_columns(ctx)
    left_raw, right_raw, gold = load_batch(deid_dir)
    fields = [f["name"] for f in profile["fields"] if f["name"] in left_raw.columns]
    if not fields:
        raise ValueError("matching profile fields are absent from structured_left.csv")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_left, n_right = len(left_raw), len(right_raw)

    # Left: readable values (confirmed labels) — the matcher and refine read these.
    left = pd.DataFrame({"id": range(n_left)})
    for c in fields:
        left[c] = [mp.display_value(v, cols_meta.get(c)) for v in left_raw[c].tolist()]
    swg = left.copy()
    swg.insert(1, "entity_id", left_raw["entity_id"].astype(int).values)
    left.to_csv(out_dir / "structured.csv", index=False)
    swg.to_csv(out_dir / "structured_with_gold.csv", index=False)

    right_texts = [_one_line(t) for t in right_raw["description_text"].tolist()]
    right = pd.DataFrame(
        {
            "id": range(n_right),
            "description_text": right_texts,
            "anonymous_text_id": right_raw["anonymous_text_id"].astype(str).tolist(),
        }
    )
    right.to_csv(out_dir / "text_no_id_shuffled.csv", index=False)
    (out_dir / "right.txt").write_text("\n".join(right_texts) + "\n", encoding="utf-8")

    gt = pd.DataFrame(
        [
            {
                "ltable_id": lid,
                "rtable_id": rid,
                "label": 1,
                "entity_id": int(left_raw["entity_id"].iloc[lid]),
            }
            for lid, rid in sorted(gold.items())
        ],
        columns=["ltable_id", "rtable_id", "label", "entity_id"],
    )
    gt.to_csv(out_dir / "ground_truth.csv", index=False)
    (out_dir / "matchable_left_ids.json").write_text(json.dumps(sorted(gold)), encoding="utf-8")

    left_matching = [mp.verbalize_row(r, profile, ctx) for _, r in left_raw.iterrows()]
    left_blocking = [mp.ascii_fold(s) for s in left_matching]
    (out_dir / "left_matching.txt").write_text("\n".join(left_matching) + "\n", encoding="utf-8")
    (out_dir / "left_blocking.txt").write_text("\n".join(left_blocking) + "\n", encoding="utf-8")
    (out_dir / "matching_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    k = max(1, min(int(topk), n_right))
    weights = mp.blocking_weights({"fields": [f for f in profile["fields"] if f["name"] in fields]})
    blocking_cfg: dict[str, Any] = {
        "method": blocking,
        "candidate_k": k,
        "profile_hash": profile.get("profile_hash"),
    }
    if blocking == "gleam_graph":
        gdir = out_dir / "gleam_input"
        gdir.mkdir(exist_ok=True)
        gl = pd.DataFrame({"id": range(n_left)})
        for c in fields:
            gl[c] = [mp.ascii_fold(v) if v is not None else "" for v in left[c].tolist()]
        gl.to_csv(gdir / "left.csv", index=False)
        (gdir / "right.txt").write_text(
            "\n".join(mp.ascii_fold(t) or "empty" for t in right_texts) + "\n", encoding="utf-8"
        )
        (gdir / "blocking_weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
        blocking_cfg.update(
            {
                "implementation": "GLEAM GenRWBlockerNgramSqt (official, unmodified)",
                "walk_len": int(walk_len),
                "left_weights": weights,
                "right_weights": None,
                "text_normalization": "ASCII fold with CJK→pinyin on both sides (GLEAM tokenizer drops non-ASCII)",
                "status": "pending_wsl",
            }
        )
        neighbor_rows = None
    elif blocking == "tfidf":
        neighbor_rows, k = _tfidf_topk(left_blocking, [mp.ascii_fold(t) for t in right_texts], k)
        blocking_cfg.update({"implementation": "TF-IDF cosine (1-2 gram) over profile verbalization"})
    elif blocking == "a3_vehicle":
        from prepare_uk_audi_pilot import verbalize_structured_row

        vb = [verbalize_structured_row(r, for_blocking=True) for _, r in left_raw.iterrows()]
        neighbor_rows, k = _a3_topk(left_raw, vb, right_texts, gold, k)
        blocking_cfg.update({"implementation": "A3 field-aware rerank (vehicle baseline)"})
    else:
        raise ValueError(f"unknown blocking method: {blocking}")

    meta = {
        "pool_type": "closed_world_batch",
        "matcher": "schema_driven",
        "source_deid_dir": str(deid_dir),
        "enhanced_pool_size": n_left,
        "left_count": n_left,
        "right_count": n_right,
        "matchable_left_count": len(gold),
        "unmatchable_left_count": n_left - len(gold),
        "neighbor_k": k,
        "blocking": blocking_cfg,
        "matching_profile_hash": profile.get("profile_hash"),
        "matching_fields": fields,
        "matching_defaults": {
            "left_matching": True,
            "one_to_one_rule": "top1_conf_then_rank",
            "second_pass": False,
        },
        "files": {
            "structured": "structured.csv",
            "structured_with_gold": "structured_with_gold.csv",
            "text_no_id_shuffled": "text_no_id_shuffled.csv",
            "right_txt": "right.txt",
            "left_blocking_txt": "left_blocking.txt",
            "left_matching_txt": "left_matching.txt",
            "ground_truth": "ground_truth.csv",
            "topk_neighbors": "topk_neighbors.txt",
            "matchable_left_ids": "matchable_left_ids.json",
            "matching_profile": "matching_profile.json",
        },
        "protocol": (
            "Step 4 batch reused as-is (same left rows, same shuffled anonymous texts). "
            "Hidden gold only scores candidate recall."
        ),
    }
    _write_meta(out_dir, meta)
    if neighbor_rows is not None:
        finalize(out_dir, neighbor_rows=neighbor_rows, k=k)
    return meta


def _write_meta(out_dir: Path, meta: dict) -> None:
    for name in ("run_meta.json", "meta.json"):
        (out_dir / name).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def finalize(out_dir: Path, *, neighbor_rows=None, k: int | None = None) -> dict:
    """Write topk_neighbors.txt (if given) and score candidate recall against hidden gold."""
    from prepare_uk_audi_pilot import write_topk_file

    meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    if neighbor_rows is None:
        k = int(meta["neighbor_k"])
        src = out_dir / "gleam_input" / f"top{k}_neighbors.txt"
        if not src.is_file():
            raise FileNotFoundError(f"GLEAM graph blocking output missing: {src}")
        neighbor_rows, k = _parse_topk(src)
    write_topk_file(out_dir / "topk_neighbors.txt", neighbor_rows, k)
    gt = pd.read_csv(out_dir / "ground_truth.csv")
    gold = {int(r.ltable_id): int(r.rtable_id) for r in gt.itertuples(index=False)}
    ids = [[j for j, _ in row] for row in neighbor_rows]
    metrics = candidate_metrics(ids, gold, k)
    metrics["avg_candidate_size"] = float(np.mean([len(r) for r in ids])) if ids else 0.0
    g20 = metrics.get("gold_at_20_rate")
    meta["candidate_metrics"] = metrics
    meta["candidate_gate"] = {
        "gold_at_20_rate": g20,
        "gold_at_k_rate": metrics.get(f"gold_at_{min(k, 50)}_rate"),
        "threshold_gold_at_20": 0.80,
        "passed": bool(g20 is not None and g20 >= 0.80),
        "note": "evaluation only; hidden gold never selects candidates",
    }
    meta["blocking"]["status"] = "completed"
    _write_meta(out_dir, meta)
    print(json.dumps({"candidate_metrics": metrics}, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Schema-driven closed-world batch preparation")
    ap.add_argument("--deid-dir", type=Path)
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--context", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--blocking", choices=["gleam_graph", "tfidf", "a3_vehicle"], default="gleam_graph")
    ap.add_argument("--walk-len", type=int, default=5)
    ap.add_argument("--finalize", action="store_true", help="Score GLEAM graph output in out-dir")
    args = ap.parse_args()
    if args.finalize:
        finalize(args.out_dir)
        return
    meta = prepare(
        deid_dir=args.deid_dir,
        profile_path=args.profile,
        out_dir=args.out_dir,
        topk=args.topk,
        blocking=args.blocking,
        walk_len=args.walk_len,
        context_path=args.context,
    )
    print(
        f"wrote {args.out_dir} left={meta['left_count']} right={meta['right_count']} "
        f"matchable={meta['matchable_left_count']} blocking={args.blocking}"
    )


if __name__ == "__main__":
    main()
