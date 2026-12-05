"""
Step 3 Stage 2: extract text-side sparse attribute matrix from generated text pool.

Does NOT fill NA / prior-fallback. Writes:
  text_attribute_matrix_sparse.csv
  text_attribute_extraction_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from extract_and_profile_attributes import (
    ASPECT_TO_ATTR,
    aspect_to_attr,
    extract_long,
    long_to_wide,
)

HERE = Path(__file__).resolve().parent


def _attrs_from_text_df(text_df: pd.DataFrame, long_df: pd.DataFrame) -> list[str]:
    """Union of vehicle bank attrs seen + custom attrs from aspects column / long extract."""
    seen: list[str] = []
    if long_df is not None and not long_df.empty and "attribute" in long_df.columns:
        for a in long_df["attribute"].astype(str).tolist():
            if a and a not in seen:
                seen.append(a)
    if "aspects" in text_df.columns:
        for raw in text_df["aspects"].fillna("").astype(str):
            for part in raw.split("|"):
                part = part.strip()
                if not part:
                    continue
                attr = aspect_to_attr(part)
                if attr not in seen:
                    seen.append(attr)
    # Prefer stable vehicle order first
    ordered = [a for a in ASPECT_TO_ATTR.values() if a in seen]
    ordered += [a for a in seen if a not in ordered]
    return ordered or list(ASPECT_TO_ATTR.values())


def build_sparse_matrix(text_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    text_df = text_df[text_df.get("has_text_description", True) == True].copy() if "has_text_description" in text_df.columns else text_df.copy()
    if "description_text" not in text_df.columns and "generated_text" in text_df.columns:
        text_df = text_df.rename(columns={"generated_text": "description_text"})
    long_df = extract_long(text_df, seed=seed)
    eids = text_df["entity_id"].astype(int).tolist()
    wide = long_to_wide(long_df, eids)
    attr_list = _attrs_from_text_df(text_df, long_df)

    # text_id for downstream de-ID
    if "text_id" in text_df.columns:
        tid = text_df.set_index("entity_id")["text_id"]
        wide["text_id"] = wide["entity_id"].map(tid)
    else:
        wide["text_id"] = wide["entity_id"].map(lambda x: f"TXT_{int(x):06d}")

    # observed flags
    for attr in attr_list:
        conf_c = attr.replace("_score", "_confidence")
        obs_c = attr.replace("_score", "_observed")
        evid_c = attr.replace("_score", "_evidence")
        if attr not in wide.columns:
            wide[attr] = pd.NA
        if conf_c not in wide.columns:
            wide[conf_c] = pd.NA
        if evid_c not in wide.columns:
            wide[evid_c] = pd.NA
        wide[obs_c] = wide[attr].notna()

    # column order
    cols = ["entity_id", "text_id"]
    for attr in attr_list:
        cols.extend(
            [
                attr,
                attr.replace("_score", "_confidence"),
                attr.replace("_score", "_observed"),
                attr.replace("_score", "_evidence"),
            ]
        )
    wide = wide[[c for c in cols if c in wide.columns]]

    n_text = len(wide)
    attributes = {}
    for attr in attr_list:
        s = pd.to_numeric(wide[attr], errors="coerce")
        conf = pd.to_numeric(wide[attr.replace("_score", "_confidence")], errors="coerce")
        obs = int(s.notna().sum())
        attributes[attr] = {
            "coverage": round(obs / n_text, 4) if n_text else 0.0,
            "avg_confidence": round(float(conf.dropna().mean()), 4) if obs else None,
            "observed_count": obs,
        }

    report = {
        "text_count": n_text,
        "attributes": attributes,
        "fill_policy": "sparse_na_no_prior_fallback",
        "note": "NA means aspect not mentioned or not confidently extracted; not filled in Prepare Data.",
        "executor": "heuristic_extract",
        "reason_source": "heuristic",
    }
    return wide, report


def run(
    text_csv: Path,
    out_dir: Path,
    seed: int = 42,
    matrix_name: str = "text_attribute_matrix_sparse.csv",
    report_name: str = "text_attribute_extraction_report.json",
) -> dict:
    from quality_reports import (
        build_generation_verification_report,
        enrich_extraction_report,
        write_json,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    text_df = pd.read_csv(text_csv)
    wide, report = build_sparse_matrix(text_df, seed=seed)
    matrix_path = out_dir / matrix_name
    report_path = out_dir / report_name
    wide.to_csv(matrix_path, index=False)

    gen_meta = {}
    gm = out_dir / "generation_meta.json"
    if gm.is_file():
        try:
            gen_meta = json.loads(gm.read_text(encoding="utf-8"))
        except Exception:
            gen_meta = {}

    report = enrich_extraction_report(
        report,
        matrix_path,
        text_pool_csv=Path(text_csv),
        generation_meta=gen_meta,
    )
    if gen_meta.get("text_run_id"):
        report["text_run_id"] = gen_meta.get("text_run_id")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generation verification from existing pool (no regenerator)
    try:
        vreport = build_generation_verification_report(
            Path(text_csv),
            generation_meta=gen_meta,
            text_run_id=gen_meta.get("text_run_id"),
        )
        write_json(out_dir / "generation_verification_report.json", vreport)
    except Exception as e:
        print(f"generation_verification_report skipped: {e}")

    # convenience copies at NEWINPUT root for downstream discovery
    if out_dir.resolve() != HERE.resolve():
        wide.to_csv(HERE / matrix_name, index=False)
        (HERE / report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Wrote {matrix_path} ({len(wide)} rows)")
    print(f"Wrote {report_path}")
    return {"matrix": str(matrix_path), "report": str(report_path), "text_count": len(wide)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=Path, default=HERE / "ukaudi_text_generated_v4.csv")
    p.add_argument("--out-dir", type=Path, default=HERE / "preprocess_runs" / "ukaudi")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(args.text, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
