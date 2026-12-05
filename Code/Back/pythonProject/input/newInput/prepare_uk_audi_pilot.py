"""
Prepare UK Audi GLEAM Phase-B pilot from the frozen full text pool.

Protocol (B1+):
  eligible = entity_ids that appear in the text pool (default: v4)
  sample N by seed from eligible
  left  = structured rows (match input has no entity_id)
  right = descriptions with entity_id removed, then shuffled
  gold  = hidden entity_id map for evaluation only

Main text pool (full-right): ukaudi_text_generated_v4.csv
  - field-conditioned vehicle descriptions (hard = banded structured fields;
    soft = field-constrained evaluative aspects). Not pure user reviews.
  - v3 (ukaudi_text_generated.csv) kept as ablation only.

Usage:
  python prepare_uk_audi_pilot.py --n 50 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_POOL = HERE / "ukaudi_entity_pool_raw.csv"
TEXT_POOL = HERE / "ukaudi_text_generated_v4.csv"
OUT_ROOT = HERE / "gleam_pilot"

STRUCT_COLS = [
    "year",
    "price",
    "mileage",
    "tax",
    "mpg",
    "engineSize",
    "model",
    "transmission",
    "fuelType",
]


def verbalize_structured_row(row: pd.Series, *, for_blocking: bool = True) -> str:
    """
    Field-faithful textualization of a structured vehicle row.
    Used for blocking / LLM human-readable summary — does not invent fields.
    """
    model = str(row.get("model", "Audi")).strip() or "Audi"
    year = row.get("year")
    year_s = str(int(year)) if pd.notna(year) else ""
    fuel = str(row.get("fuelType", "")).strip().lower()
    trans = str(row.get("transmission", "")).strip().lower()
    engine = pd.to_numeric(row.get("engineSize"), errors="coerce")
    miles = pd.to_numeric(row.get("mileage"), errors="coerce")
    price = pd.to_numeric(row.get("price"), errors="coerce")
    tax = pd.to_numeric(row.get("tax"), errors="coerce")
    mpg = pd.to_numeric(row.get("mpg"), errors="coerce")

    parts = [f"Audi {model}"]
    if year_s:
        parts.append(year_s)
    if fuel:
        parts.append(fuel)
    if trans:
        parts.append(trans)
    if pd.notna(engine):
        eng = f"{float(engine):.1f}".rstrip("0").rstrip(".")
        parts.append(f"{eng}L")
    if pd.notna(miles):
        # Coarse ~10k band to align with right-side listing clues
        approx = int(round(float(miles) / 10000.0) * 10000)
        parts.append(f"mileage around {approx // 1000}k")
    if pd.notna(price):
        approx_p = int(round(float(price) / 2000.0) * 2000)
        parts.append(f"price around £{approx_p}")
    if for_blocking:
        # Blocking: include tax/mpg tokens for recall
        if pd.notna(tax):
            parts.append(f"tax {int(tax)}")
        if pd.notna(mpg):
            parts.append(f"mpg {float(mpg):.0f}")
    else:
        # Matching summary: same core fields; tax/mpg as soft magnitude only
        if pd.notna(tax) or pd.notna(mpg):
            tax_r = float(tax) if pd.notna(tax) else None
            mpg_r = float(mpg) if pd.notna(mpg) else None
            # Heuristic magnitude without claiming unique identity
            if mpg_r is not None and mpg_r >= 55 and (tax_r is None or tax_r <= 30):
                parts.append("low running-cost level")
            elif (mpg_r is not None and mpg_r <= 40) or (
                tax_r is not None and tax_r >= 145
            ):
                parts.append("high running-cost level")
            else:
                parts.append("moderate running-cost level")
    return ", ".join(parts)


def build_topk_neighbors(
    left_strings: list[str],
    right_strings: list[str],
    k: int | None = None,
) -> tuple[int, int, list[list[tuple[int, float]]]]:
    """TF-IDF cosine top-k neighbors; for small N default k=N (full candidate set)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    n_left = len(left_strings)
    n_right = len(right_strings)
    if k is None:
        k = n_right
    k = min(k, n_right)

    vect = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    mat = vect.fit_transform(left_strings + right_strings)
    left_mat = mat[:n_left]
    right_mat = mat[n_left:]
    sims = cosine_similarity(left_mat, right_mat)

    rows: list[list[tuple[int, float]]] = []
    for i in range(n_left):
        scores = sims[i]
        # stable sort: score desc, then id asc
        order = np.argsort(-scores, kind="mergesort")[:k]
        pairs = [(int(j), float(scores[j])) for j in order]
        # pad if needed (should not for k<=n_right)
        while len(pairs) < k:
            pairs.append((0, 0.0))
        rows.append(pairs[:k])
    return n_left, k, rows


def _index_right_model_year(
    right_strings: list[str],
    known_models: list[str],
) -> tuple[list[str | None], list[set[int]]]:
    """Lightweight mention index for schema-constrained blocking (adaptation only)."""
    import re

    year_pat = re.compile(r"\b(20\d{2})\b")
    models_sorted = sorted(
        {str(m).strip() for m in known_models if str(m).strip()},
        key=len,
        reverse=True,
    )
    model_in: list[str | None] = []
    year_in: list[set[int]] = []
    for t in right_strings:
        tl = t.lower()
        found: str | None = None
        for m in models_sorted:
            if m.lower() in tl:
                found = m.lower()
                break
        model_in.append(found)
        year_in.append({int(y) for y in year_pat.findall(t)})
    return model_in, year_in


def build_topk_neighbors_constrained(
    left_strings: list[str],
    right_strings: list[str],
    left_models: list[str],
    left_years: list[int],
    k: int | None = None,
    *,
    require_model: bool = True,
    year_tol: int = 0,
) -> tuple[int, int, list[list[tuple[int, float]]], dict]:
    """
    Full-right Stage B blocking adaptation:
      1) soft-filter right texts by model mention + year (±tol)
      2) TF-IDF rank within the filter; fallback to global TF-IDF if empty

    Does not change GLEAM core — only candidate generation for the matching runner.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    n_left = len(left_strings)
    n_right = len(right_strings)
    if k is None:
        k = n_right
    k = min(k, n_right)
    if len(left_models) != n_left or len(left_years) != n_left:
        raise ValueError("left_models/left_years must align with left_strings")

    model_in, year_in = _index_right_model_year(right_strings, left_models)
    vect = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    mat = vect.fit_transform(left_strings + right_strings)
    sims = cosine_similarity(mat[:n_left], mat[n_left:])

    rows: list[list[tuple[int, float]]] = []
    filter_sizes: list[int] = []
    fallback_count = 0
    for i in range(n_left):
        model = str(left_models[i]).strip().lower()
        year = int(left_years[i])
        mask: list[int] = []
        for j in range(n_right):
            if require_model and model_in[j] != model:
                continue
            ys = year_in[j]
            if not ys or not any(abs(y - year) <= year_tol for y in ys):
                continue
            mask.append(j)
        filter_sizes.append(len(mask))
        if not mask:
            fallback_count += 1
            order = np.argsort(-sims[i], kind="mergesort")[:k]
            pairs = [(int(j), float(sims[i, j])) for j in order]
        else:
            sub = np.asarray(mask, dtype=int)
            scores = sims[i, sub]
            ord_local = np.argsort(-scores, kind="mergesort")[:k]
            chosen = sub[ord_local]
            pairs = [(int(j), float(sims[i, j])) for j in chosen]
        while len(pairs) < k:
            pairs.append((0, 0.0))
        rows.append(pairs[:k])

    meta = {
        "blocking_mode": "model_year_then_tfidf",
        "require_model": require_model,
        "year_tol": year_tol,
        "avg_filter_size": float(np.mean(filter_sizes)) if filter_sizes else 0.0,
        "fallback_to_global_count": int(fallback_count),
        "n_left": n_left,
        "k": k,
    }
    return n_left, k, rows, meta


def write_topk_file(path: Path, rows: list[list[tuple[int, float]]], k: int) -> None:
    n = len(rows)
    lines = [f"{n} {k}"]
    for pairs in rows:
        parts = [f"({nid}, {score})" for nid, score in pairs]
        lines.append(" ".join(parts))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare(n: int, seed: int, topk: int | None = None) -> Path:
    if not RAW_POOL.exists():
        raise FileNotFoundError(RAW_POOL)
    if not TEXT_POOL.exists():
        raise FileNotFoundError(TEXT_POOL)

    raw = pd.read_csv(RAW_POOL)
    text = pd.read_csv(TEXT_POOL)
    text = text[text["has_text_description"] == True].copy()  # noqa: E712
    text["entity_id"] = text["entity_id"].astype(int)
    raw["entity_id"] = raw["entity_id"].astype(int)

    eligible = sorted(set(text["entity_id"]) & set(raw["entity_id"]))
    if n > len(eligible):
        raise ValueError(f"n={n} > eligible text entities={len(eligible)}")

    rng = np.random.default_rng(seed)
    sampled = sorted(rng.choice(eligible, size=n, replace=False).tolist())

    # Align structured + gold text on the same entity order (pre-shuffle)
    struct = (
        raw[raw["entity_id"].isin(sampled)]
        .drop_duplicates("entity_id")
        .set_index("entity_id")
        .loc[sampled]
        .reset_index()
    )
    gold_text = (
        text[text["entity_id"].isin(sampled)]
        .drop_duplicates("entity_id")
        .set_index("entity_id")
        .loc[sampled]
        .reset_index()
    )

    # Left table for GLEAM: contiguous id 0..n-1, no entity_id leakage
    left = struct[["entity_id"] + STRUCT_COLS].copy()
    left.insert(0, "id", range(n))
    left_for_match = left.drop(columns=["entity_id"])

    # Gold text keeps entity_id; shuffle copy loses it
    gold = gold_text[["entity_id", "description_text", "aspects", "prompt_version"]].copy()
    gold.insert(0, "id", range(n))  # same order as left before shuffle

    shuffle_order = rng.permutation(n)
    shuffled = gold.iloc[shuffle_order].reset_index(drop=True)
    # right id = position after shuffle; keep aspects/prompt but NEVER entity_id
    right = pd.DataFrame(
        {
            "id": range(n),
            "description_text": shuffled["description_text"].astype(str).tolist(),
            "aspects": shuffled["aspects"].astype(str).tolist(),
            "prompt_version": shuffled["prompt_version"].astype(str).tolist(),
        }
    )
    # map: left_id -> right_id via entity_id
    entity_to_right = {
        int(e): int(i)
        for i, e in enumerate(shuffled["entity_id"].tolist())
    }
    entity_to_left = {int(e): int(i) for i, e in enumerate(left["entity_id"].tolist())}

    gt_rows = []
    for eid in sampled:
        gt_rows.append(
            {
                "ltable_id": entity_to_left[eid],
                "rtable_id": entity_to_right[eid],
                "label": 1,
                "entity_id": eid,
            }
        )
    ground_truth = pd.DataFrame(gt_rows)

    # Neighbor scores from TF-IDF (left_blocking only; left_matching is for LLM summary)
    left_blocking = [verbalize_structured_row(r, for_blocking=True) for _, r in left_for_match.iterrows()]
    left_matching = [verbalize_structured_row(r, for_blocking=False) for _, r in left_for_match.iterrows()]
    right_strings = right["description_text"].tolist()
    n_nodes, k, neighbor_rows = build_topk_neighbors(left_blocking, right_strings, k=topk)

    out_dir = OUT_ROOT / f"pilot_n{n}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    left.to_csv(out_dir / "structured_with_gold.csv", index=False)
    left_for_match.to_csv(out_dir / "structured.csv", index=False)
    gold.to_csv(out_dir / "gold_text.csv", index=False)
    right.to_csv(out_dir / "text_no_id_shuffled.csv", index=False)
    # GLEAM process_sample_files for csv drops column named 'id'; also write .txt for right
    right["description_text"].to_csv(out_dir / "right.txt", index=False, header=False)
    (out_dir / "left_blocking.txt").write_text("\n".join(left_blocking) + "\n", encoding="utf-8")
    (out_dir / "left_matching.txt").write_text("\n".join(left_matching) + "\n", encoding="utf-8")
    ground_truth.to_csv(out_dir / "ground_truth.csv", index=False)
    write_topk_file(out_dir / "topk_neighbors.txt", neighbor_rows, k)

    # How often is gold in top-1 / top-5 / top-k?
    top1 = top5 = 0
    for lid, pairs in enumerate(neighbor_rows):
        gold_r = int(ground_truth.loc[ground_truth["ltable_id"] == lid, "rtable_id"].iloc[0])
        neigh = [p[0] for p in pairs]
        if gold_r in neigh[:1]:
            top1 += 1
        if gold_r in neigh[:5]:
            top5 += 1
    gold_in_topk = sum(
        int(ground_truth.loc[ground_truth["ltable_id"] == lid, "rtable_id"].iloc[0])
        in [p[0] for p in pairs]
        for lid, pairs in enumerate(neighbor_rows)
    )

    meta = {
        "phase": "B1",
        "n": n,
        "seed": seed,
        "eligible_text_entities": len(eligible),
        "pool_rows": int(len(raw)),
        "text_pool_rows": int(len(text)),
        "sampled_entity_ids": sampled,
        "topk": k,
        "blocking_recall": {
            "gold_in_topk": gold_in_topk,
            "gold_in_top1": top1,
            "gold_in_top5": top5,
            "n": n,
        },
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
        "left_representation": (
            "structured.csv keeps raw fields; left_blocking.txt / left_matching.txt "
            "are field-faithful verbalizations for TF-IDF / LLM summary only."
        ),
        "protocol": (
            "Sample N from full generated text pool (eligible only); "
            "strip entity_id from text; shuffle; TF-IDF top-k on left verbalization; "
            "GLEAM-style matching; evaluate with hidden gold entity_id."
        ),
        "adaptation_note": (
            "Task adaptation of input textual representation only; "
            "does not modify GLEAM core algorithms."
        ),
        "text_source": str(TEXT_POOL.name),
        "raw_source": str(RAW_POOL.name),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--topk",
        type=int,
        default=None,
        help="Neighbor list size (default: N, full N↔N candidates)",
    )
    args = p.parse_args()
    out = prepare(args.n, args.seed, topk=args.topk)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    print(f"wrote {out}")
    print(json.dumps(meta["blocking_recall"], indent=2))


if __name__ == "__main__":
    main()
