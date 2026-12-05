"""
Build brand-scoped RAW entity pool from public CSV (no skyline, no sampling).

Pipeline:
  raw CSV → clean 6 numeric dims → {prefix}_entity_pool_raw.csv

Skyline happens later in export_algorithm_input.py on the selected-attribute subspace.

Usage:
  python build_entity_pool.py --source audi.csv --brand audi
  → ukaudi_entity_pool_raw.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

NUMERIC_ATTRS = ["year", "price", "mileage", "tax", "mpg", "engineSize"]
KEEP_META = ["model", "transmission", "fuelType"]

BRAND_PREFIX = {
    "audi": "ukaudi",
    "bmw": "ukbmw",
}


def build_pool(source: Path, brand: str, out_path: Path | None = None) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"Missing source CSV: {source}")

    brand = brand.strip().lower()
    prefix = BRAND_PREFIX.get(brand, f"uk{brand}")

    df = pd.read_csv(source)
    df.columns = [c.strip() for c in df.columns]
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    missing = [c for c in NUMERIC_ATTRS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    before = len(df)
    for c in NUMERIC_ATTRS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=NUMERIC_ATTRS).copy()
    df = df[
        (df["price"] > 0)
        & (df["mileage"] >= 0)
        & (df["year"] >= 1990)
        & (df["year"] <= 2030)
        & (df["mpg"] > 0)
        & (df["engineSize"] > 0)
    ].copy()
    cleaned = len(df)

    df = df.reset_index(drop=False).rename(columns={"index": "source_row"})
    df.insert(0, "entity_id", range(1, len(df) + 1))

    cols = ["entity_id", "source_row"] + NUMERIC_ATTRS
    for m in KEEP_META:
        if m in df.columns and m not in cols:
            cols.append(m)
    for c in df.columns:
        if c not in cols:
            cols.append(c)
    df = df[cols]

    if out_path is None:
        out_path = HERE / f"{prefix}_entity_pool_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"[{brand}/{prefix}] {source.name}: {before} raw → {cleaned} cleaned (no skyline) → {out_path.name}")
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build raw entity pool (no skyline)")
    p.add_argument("--source", type=str, default="audi.csv")
    p.add_argument("--brand", type=str, default="audi", help="audi|bmw → ukaudi_/ukbmw_ prefix")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    source = Path(args.source)
    if not source.is_absolute():
        source = HERE / source
    out = Path(args.out) if args.out else None
    if out is not None and not out.is_absolute():
        out = HERE / out
    build_pool(source, brand=args.brand, out_path=out)


if __name__ == "__main__":
    main()
