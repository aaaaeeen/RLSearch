"""
Run the official GLEAM GenRWBlockerNgramSqt on <pilot>/gleam_input (WSL, gleam env).

Inputs written by prepare_closed_batch_schema.py:
  gleam_input/left.csv, gleam_input/right.txt, gleam_input/blocking_weights.json
Output: gleam_input/top{k}_neighbors.txt (GLEAM's own format).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--walk-len", type=int, default=5)
    args = ap.parse_args()

    gleam_root = Path(os.environ.get("GLEAM_ROOT", Path.home() / "code" / "GLEAM"))
    sys.path.insert(0, str(gleam_root))
    from deep_blocker import GenRWBlockerNgramSqt  # type: ignore

    folder = args.folder.resolve()
    weights = json.loads((folder / "blocking_weights.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    db = GenRWBlockerNgramSqt(k=args.k, walk_len=args.walk_len, folder_root=folder)
    db.block_datasets(
        folder / "left.csv",
        folder / "right.txt",
        left_weights=weights,
        right_weights=None,
        homo=False,
        problematic_attributes=None,
    )
    out = folder / f"top{args.k}_neighbors.txt"
    if not out.is_file():
        raise SystemExit(f"GLEAM did not write {out}")
    (folder / "graph_run.json").write_text(
        json.dumps(
            {"k": args.k, "walk_len": args.walk_len, "elapsed_sec": round(time.perf_counter() - t0, 2)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"graph blocking done: {out}")


if __name__ == "__main__":
    main()
