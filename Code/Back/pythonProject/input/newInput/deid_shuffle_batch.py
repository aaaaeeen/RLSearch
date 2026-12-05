"""
Step 4: closed-world batch de-ID & shuffle + remap text-side sparse matrix to anonymous_text_id.

Matching payload only gets anonymous_text_id + generated_text.
Text attributes are preserved as internal metadata (text_attribute_matrix_no_id.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _resolve_pool(dataset_id: str = "ukaudi") -> Path:
    cand = HERE / "preprocess_runs" / dataset_id / "core_cleaned_structured_pool.csv"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"core-cleaned structured pool not found for {dataset_id}")


_PREVIEW_PREFERRED = ("model", "name", "title", "year", "city", "address")
_PREVIEW_SKIP = {"entity_id", "source_row", "text_id"}


def _preview_columns(df: pd.DataFrame, n: int = 2) -> list[str]:
    usable = [c for c in df.columns if c not in _PREVIEW_SKIP and not str(c).startswith("_")]
    picked = [c for c in _PREVIEW_PREFERRED if c in usable][:n]
    for c in usable:
        if len(picked) >= n:
            break
        if c not in picked:
            picked.append(c)
    return picked


def _preview_cell(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)[:40]


def _load_text_pool(text_path: Path) -> pd.DataFrame:
    text = pd.read_csv(text_path)
    if "description_text" in text.columns and "generated_text" not in text.columns:
        text = text.rename(columns={"description_text": "generated_text"})
    if "has_text_description" in text.columns:
        text = text[text["has_text_description"] == True].copy()
    return text


def sample_and_join(
    *,
    batch_size: int,
    seed: int,
    text_pool: Path | None = None,
    dataset_id: str = "ukaudi",
    preview_rows: int = 12,
) -> dict:
    """Sample N from core-cleaned pool and join generated texts by entity_id (no write)."""
    if batch_size > 1500:
        raise ValueError("batch_size max is 1500")
    if batch_size < 50:
        raise ValueError("batch_size min is 50")

    struct_path = _resolve_pool(dataset_id)
    if text_pool is None:
        raise ValueError("text_pool is required (pass the selected text run's text_pool.csv)")
    text_path = text_pool
    if not Path(text_path).is_file():
        raise FileNotFoundError(f"text pool not found: {text_path}")

    struct = pd.read_csv(struct_path)
    text = _load_text_pool(Path(text_path))
    text_count = int(len(text))

    rng = np.random.default_rng(seed)
    n = min(batch_size, len(struct))
    idx = rng.choice(len(struct), size=n, replace=False)
    left = struct.iloc[idx].copy().reset_index(drop=True)

    text_by_eid = text.set_index("entity_id")
    preview_cols = _preview_columns(left)
    rows = []
    missing_text = 0
    join_preview = []
    for _, row in left.iterrows():
        eid = int(row["entity_id"])
        has = eid in text_by_eid.index
        text_id = None
        if has:
            trow = text_by_eid.loc[eid]
            if isinstance(trow, pd.DataFrame):
                trow = trow.iloc[0]
            text_id = str(trow.get("text_id") or f"TXT_{eid:06d}")
            rows.append(
                {
                    "entity_id": eid,
                    "generated_text": str(
                        trow.get("generated_text") or trow.get("description_text") or ""
                    ),
                    "old_text_id": text_id,
                }
            )
        else:
            missing_text += 1
        if len(join_preview) < preview_rows:
            join_preview.append(
                {
                    "entity_id": eid,
                    **{c: _preview_cell(row.get(c)) for c in preview_cols},
                    "has_generated_text": bool(has),
                    "text_id": text_id or "-",
                }
            )

    coverage = None
    # prefer generation coverage from text pool size vs structured pool if available
    if len(struct) > 0:
        coverage = round(text_count / float(len(struct)), 4)

    return {
        "source_structured_pool": struct_path.name,
        "source_text_pool": Path(text_path).name,
        "batch_size": int(batch_size),
        "seed": int(seed),
        "structured_pool_size": int(len(struct)),
        "text_run_text_count": text_count,
        "sampled_structured_count": int(len(left)),
        "matched_text_count": int(len(rows)),
        "missing_text_count": int(missing_text),
        "text_run_coverage_estimate": coverage,
        "join_preview": join_preview,
        "join_preview_columns": preview_cols,
        "left": left,
        "paired_rows": rows,
        "text_path": Path(text_path),
        "struct_path": struct_path,
    }


def run(
    *,
    batch_size: int = 1000,
    seed: int = 42,
    text_pool: Path | None = None,
    matrix_path: Path | None = None,
    out_dir: Path | None = None,
    dataset_id: str = "ukaudi",
    score_attrs: list[str] | None = None,
) -> dict:
    built = sample_and_join(
        batch_size=batch_size,
        seed=seed,
        text_pool=text_pool,
        dataset_id=dataset_id,
        preview_rows=0,
    )
    left = built["left"]
    paired = pd.DataFrame(built["paired_rows"])
    if paired.empty:
        paired = pd.DataFrame(columns=["entity_id", "generated_text", "old_text_id"])
    missing_text = built["missing_text_count"]
    struct_path = built["struct_path"]
    text_path = built["text_path"]
    if matrix_path is None:
        raise ValueError("matrix_path is required (the text run's sparse attribute matrix)")
    out_dir = out_dir or (HERE / "preprocess_runs" / dataset_id / f"deid_n{batch_size}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Replay the same RNG draws used in sample_and_join so shuffle order stays stable.
    rng = np.random.default_rng(seed)
    n_sample = min(batch_size, int(built["structured_pool_size"]))
    rng.choice(int(built["structured_pool_size"]), size=n_sample, replace=False)

    # anonymous ids then shuffle
    paired = paired.reset_index(drop=True)
    paired["anonymous_text_id"] = [f"ANON_{i:06d}" for i in range(1, len(paired) + 1)]
    order = rng.permutation(len(paired)) if len(paired) else np.array([], dtype=int)
    if len(paired):
        right = paired.iloc[order][["anonymous_text_id", "generated_text"]].reset_index(drop=True)
    else:
        right = pd.DataFrame(columns=["anonymous_text_id", "generated_text"])

    gold = paired[["entity_id", "anonymous_text_id"]].copy()

    # left structured only for entities that made it (or all sampled left)
    left_out = left.copy()
    left_out.to_csv(out_dir / "structured_left.csv", index=False)
    right.to_csv(out_dir / "right_text_no_id_shuffled.csv", index=False)
    gold.to_csv(out_dir / "gold_mapping_hidden.csv", index=False)

    # remap sparse matrix
    matrix_no_id = None
    attrs_preserved = False
    if matrix_path.is_file():
        mat = pd.read_csv(matrix_path)
        # map entity_id -> anonymous_text_id via gold
        eid_to_anon = dict(zip(gold["entity_id"].astype(int), gold["anonymous_text_id"]))
        mat = mat[mat["entity_id"].astype(int).isin(eid_to_anon)].copy()
        mat["anonymous_text_id"] = mat["entity_id"].astype(int).map(eid_to_anon)
        drop_cols = [c for c in ("entity_id", "text_id") if c in mat.columns]
        matrix_no_id = mat.drop(columns=drop_cols)
        # put anonymous_text_id first
        cols = ["anonymous_text_id"] + [c for c in matrix_no_id.columns if c != "anonymous_text_id"]
        matrix_no_id = matrix_no_id[cols]
        matrix_no_id.to_csv(out_dir / "text_attribute_matrix_no_id.csv", index=False)
        attrs_preserved = True
    else:
        (out_dir / "text_attribute_matrix_no_id.csv").write_text(
            "anonymous_text_id\n", encoding="utf-8"
        )

    # preview samples
    preview = {
        "before_after": [],
        "attribute_metadata": [],
    }
    sample_n = min(3, len(paired))
    meta_mat = pd.read_csv(matrix_path) if matrix_path.is_file() and sample_n else None
    score_cols = (
        [c for c in (score_attrs or []) if c in meta_mat.columns][:4]
        if meta_mat is not None
        else []
    )
    for i in range(sample_n):
        r = paired.iloc[i]
        preview["before_after"].append(
            {
                "before": {
                    "entity_id": int(r["entity_id"]),
                    "text_id": r["old_text_id"],
                    "description": r["generated_text"][:220],
                },
                "after": {
                    "anonymous_text_id": r["anonymous_text_id"],
                    "entity_id": "removed from matching payload",
                    "description": r["generated_text"][:220],
                    "order": "shuffled",
                },
            }
        )
        attr_row = {}
        if meta_mat is not None:
            hit = meta_mat[meta_mat["entity_id"].astype(int) == int(r["entity_id"])]
            if len(hit):
                hr = hit.iloc[0].to_dict()
                for k in score_cols:
                    attr_row[k] = None if pd.isna(hr[k]) else hr[k]
        preview["attribute_metadata"].append(
            {
                "before": {"entity_id": int(r["entity_id"]), "text_id": r["old_text_id"], **attr_row},
                "after": {
                    "anonymous_text_id": r["anonymous_text_id"],
                    "entity_id": "hidden",
                    **attr_row,
                },
            }
        )

    meta = {
        "batch_size": batch_size,
        "seed": seed,
        "left_count": int(len(left_out)),
        "right_text_count": int(len(right)),
        "anonymous_text_count": int(len(right)),
        "ids_stripped": True,
        "right_order_shuffled": True,
        "missing_text_count": int(missing_text),
        "right_text_with_extracted_attributes": int(len(matrix_no_id)) if matrix_no_id is not None else 0,
        "text_attributes_preserved_as_metadata": attrs_preserved,
        "text_attributes_used_for_matching": False,
        "source_structured_pool": struct_path.name,
        "source_text_pool": text_path.name,
        "out_dir": str(out_dir.relative_to(HERE)).replace("\\", "/"),
        "attribute_metadata_columns": score_cols,
        "preview": preview,
    }
    (out_dir / "deid_shuffle_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # mirror meta at run root for API discovery
    (HERE / "preprocess_runs" / dataset_id / "deid_shuffle_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote closed-world batch to {out_dir}")
    print(
        f"left={meta['left_count']} right={meta['right_text_count']} "
        f"missing_text={meta['missing_text_count']}"
    )
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text-pool", type=Path, default=None)
    p.add_argument("--matrix", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--dataset-id", type=str, default="ukaudi")
    p.add_argument(
        "--score-attrs",
        type=str,
        default="",
        help="Comma list of this text run's soft score columns for attribute metadata preview",
    )
    args = p.parse_args()
    run(
        batch_size=args.n,
        seed=args.seed,
        text_pool=args.text_pool,
        matrix_path=args.matrix,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        score_attrs=[s for s in args.score_attrs.split(",") if s.strip()],
    )


if __name__ == "__main__":
    main()
