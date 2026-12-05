"""
Schema-configurable one-to-one disambiguation for near-duplicate candidates.

Triggered only when the matcher returns multiple positive candidates for the
same left (structured) record. Does NOT modify GLEAM core algorithms.

Transferability note:
  The mechanism is domain-agnostic; the comparable attribute list is configured
  per domain (vehicle demo defaults below). If attributes are unavailable,
  callers should fall back to the original matcher ranking.

Eval hygiene:
  This module does not read gold_text.csv / ground_truth for decisions.
  Gold is only used by separate eval helpers if the caller passes them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI, OpenAIError

HERE = Path(__file__).resolve().parent

# Vehicle demo attribute schema (configurable; not hard-wired into the algorithm)
DEFAULT_DISAMBIG_ATTRS = [
    "model",
    "year",
    "fuelType",
    "transmission",
    "engineSize",
    "mileage",
    "price",
]

SECOND_PASS_SYSTEM = """
You resolve near-duplicate entity candidates into a single match.
You are given ONE structured record and several TEXT candidates that a prior
matcher already labeled as possible matches. Pick at most ONE candidate that
refers to the same real-world entity / listing as the structured record.

Rules:
- Prefer fine-grained agreement on the provided comparable attributes.
- Same model/year alone is NOT enough if other candidates fit equally well.
- If evidence is insufficient to choose reliably, set selected_candidate_id to null
  and uncertain=true (do not guess).
- Return confidence in [0,1]; use >=0.75 only when evidence clearly separates
  the chosen candidate from the others.
- Return ONLY one JSON object (no markdown).
""".strip()

SECOND_PASS_USER = """
Structured record:
{anchor}

Comparable attributes for this domain: {attrs}

Candidates previously labeled positive:{candidates}

Return ONLY JSON:
{{
  "selected_candidate_id": <int or null>,
  "confidence": <float 0-1>,
  "uncertain": <boolean>,
  "reason": "<brief>",
  "key_evidence": ["<attr>", ...]
}}
"""


def _client_kwargs(api_key: str, base_url: str | None) -> dict:
    kw: dict[str, Any] = {"api_key": api_key, "timeout": 90.0}
    if base_url:
        kw["base_url"] = base_url
    return kw


def load_api_settings() -> tuple[str, str | None, str]:
    api_key = (
        os.environ.get("GLEAM_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    base_url = os.environ.get("GLEAM_BASE_URL") or None
    if os.environ.get("GLEAM_USE_OPENAI", "").lower() in {"1", "true", "yes"}:
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = None
    model = os.environ.get("GLEAM_MODEL", "qwen-plus")
    if not api_key:
        raise SystemExit("Set GLEAM_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY")
    return api_key, base_url, model


def load_left_matching(pilot_dir: Path) -> list[str]:
    path = pilot_dir / "left_matching.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").splitlines()
    return []


def load_right_texts(pilot_dir: Path) -> list[str]:
    right_txt = pilot_dir / "right.txt"
    if right_txt.is_file():
        return right_txt.read_text(encoding="utf-8").splitlines()
    shuffled = pilot_dir / "text_no_id_shuffled.csv"
    if shuffled.is_file():
        return pd.read_csv(shuffled)["description_text"].astype(str).tolist()
    raise FileNotFoundError(f"no right texts under {pilot_dir}")


def build_anchor_dict(
    structured_row: pd.Series,
    verbalization: str | None,
) -> dict[str, Any]:
    skip = {"id"}

    def _jsonable(v: Any) -> Any:
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(v, "item") and not isinstance(v, (bytes, str)):
            try:
                return v.item()
            except (ValueError, AttributeError):
                pass
        if isinstance(v, (bool, int, float, str)):
            return v
        return str(v)

    anchor = {
        str(c): _jsonable(structured_row[c])
        for c in structured_row.index
        if c not in skip
    }
    if verbalization:
        anchor["structured_verbalization"] = verbalization
    return anchor


def find_multi_match_groups(pairs: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """left_id -> positive pairs for that left, only if count >= 2."""
    pos = pairs[pairs["predicted"] == 1].copy()
    groups: dict[int, pd.DataFrame] = {}
    for lid, grp in pos.groupby("ltable_id"):
        if len(grp) >= 2:
            groups[int(lid)] = grp
    return groups


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def call_second_pass(
    client: OpenAI,
    model: str,
    anchor: dict[str, Any],
    candidates: list[dict[str, Any]],
    disambiguation_attrs: list[str],
    max_retries: int = 3,
) -> dict[str, Any]:
    """
    candidates: list of {candidate_id (1-based local), rtable_id, text, confidence, rank}
    """
    cand_block = []
    for c in candidates:
        cand_block.append(
            f"\n[{c['candidate_id']}] rtable_id={c['rtable_id']}"
            f" prior_confidence={c.get('confidence')}"
            f" neighbor_rank={c.get('candidate_rank')}\n{c['text']}"
        )
    user = SECOND_PASS_USER.format(
        anchor=json.dumps(anchor, indent=2, ensure_ascii=False, default=str),
        attrs=", ".join(disambiguation_attrs),
        candidates="".join(cand_block),
    )
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SECOND_PASS_SYSTEM},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
                max_tokens=800,
            )
            raw = (resp.choices[0].message.content or "").strip()
            parsed = _extract_json_object(raw) or {}
            sel = parsed.get("selected_candidate_id")
            if sel is not None:
                try:
                    sel = int(sel)
                except (TypeError, ValueError):
                    sel = None
            # map local 1-based id -> rtable_id
            rid = None
            if sel is not None:
                for c in candidates:
                    if int(c["candidate_id"]) == sel:
                        rid = int(c["rtable_id"])
                        break
            uncertain = bool(parsed.get("uncertain", sel is None))
            if rid is None:
                uncertain = True
            conf = parsed.get("confidence")
            try:
                conf_f = float(conf) if conf is not None else 0.0
            except (TypeError, ValueError):
                conf_f = 0.0
            return {
                "selected_rtable_id": rid,
                "selected_candidate_id": sel,
                "confidence": conf_f,
                "uncertain": uncertain,
                "reason": parsed.get("reason", ""),
                "key_evidence": parsed.get("key_evidence") or [],
                "raw_response": raw,
                "ok": True,
            }
        except (OpenAIError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(2**attempt)
    return {
        "selected_rtable_id": None,
        "selected_candidate_id": None,
        "confidence": 0.0,
        "uncertain": True,
        "reason": f"second_pass_failed: {last_err}",
        "key_evidence": [],
        "raw_response": "",
        "ok": False,
    }


def apply_second_pass_to_pairs(
    pairs: pd.DataFrame,
    decisions: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    """
    For multi-match lefts with a confident selection: keep only that positive.
    For uncertain: drop all positives for that left (no forced guess).
    Lefts not in decisions are unchanged.
    """
    out = pairs.copy()
    drop_idx: list[int] = []
    for lid, dec in decisions.items():
        mask = (out["ltable_id"] == lid) & (out["predicted"] == 1)
        idxs = out.index[mask].tolist()
        if not idxs:
            continue
        rid = dec.get("selected_rtable_id")
        uncertain = bool(dec.get("uncertain", True))
        if uncertain or rid is None:
            drop_idx.extend(idxs)
            continue
        for i in idxs:
            if int(out.at[i, "rtable_id"]) != int(rid):
                drop_idx.append(i)
            else:
                # refresh confidence / reason from second pass
                if dec.get("confidence") is not None:
                    out.at[i, "confidence"] = float(dec["confidence"])
                reason = dec.get("reason") or ""
                if reason:
                    out.at[i, "reason"] = f"[second_pass] {reason}"
    if drop_idx:
        # mark dropped as predicted=0 rather than deleting, so pair table stays complete
        for i in drop_idx:
            out.at[i, "predicted"] = 0
    out["second_pass_applied"] = out["ltable_id"].isin(decisions.keys())
    return out


def run_second_pass_on_pilot(
    pilot_dir: Path,
    *,
    pairs_csv: str = "pair_level_debug.csv",
    disambiguation_attrs: list[str] | None = None,
    max_workers_unused: int = 1,
) -> dict[str, Any]:
    """
    Offline LLM second-pass on an existing pilot's pair_level_debug.csv.
    Writes pair_level_debug_second_pass.csv + second_pass_decisions.json.
    """
    _ = max_workers_unused  # reserved for future parallelization
    pilot_dir = pilot_dir.resolve()
    attrs = disambiguation_attrs or list(DEFAULT_DISAMBIG_ATTRS)
    pairs_path = pilot_dir / pairs_csv
    if not pairs_path.is_file():
        raise FileNotFoundError(pairs_path)

    pairs = pd.read_csv(pairs_path)
    left_df = pd.read_csv(pilot_dir / "structured.csv")
    matching = load_left_matching(pilot_dir)
    right_texts = load_right_texts(pilot_dir)

    groups = find_multi_match_groups(pairs)
    api_key, base_url, model = load_api_settings()
    client = OpenAI(**_client_kwargs(api_key, base_url))

    decisions: dict[int, dict[str, Any]] = {}
    for lid, grp in sorted(groups.items()):
        # structured row
        if "id" in left_df.columns:
            hit = left_df[left_df["id"].astype(int) == lid]
            row = hit.iloc[0] if len(hit) else left_df.iloc[lid]
        else:
            row = left_df.iloc[lid]
        verbal = matching[lid] if lid < len(matching) else None
        anchor = build_anchor_dict(row, verbal)

        cands = []
        for local_i, r in enumerate(grp.itertuples(index=False), start=1):
            rid = int(r.rtable_id)
            text = right_texts[rid] if 0 <= rid < len(right_texts) else ""
            cands.append(
                {
                    "candidate_id": local_i,
                    "rtable_id": rid,
                    "text": text,
                    "confidence": getattr(r, "confidence", None),
                    "candidate_rank": getattr(r, "candidate_rank", None),
                }
            )
        print(f"second_pass left_id={lid} n_pos={len(cands)}")
        dec = call_second_pass(client, model, anchor, cands, attrs)
        decisions[lid] = dec
        print(
            f"  -> rid={dec.get('selected_rtable_id')} "
            f"uncertain={dec.get('uncertain')} conf={dec.get('confidence')}"
        )

    updated = apply_second_pass_to_pairs(pairs, decisions)
    out_pairs = pilot_dir / "pair_level_debug_second_pass.csv"
    updated.to_csv(out_pairs, index=False)
    dec_path = pilot_dir / "second_pass_decisions.json"
    dec_path.write_text(
        json.dumps(
            {
                str(k): v
                for k, v in decisions.items()
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    meta = {
        "module": "schema_configurable_one_to_one_disambiguation",
        "pilot_dir": str(pilot_dir),
        "multi_match_left_count": len(groups),
        "decisions": len(decisions),
        "uncertain_count": sum(1 for d in decisions.values() if d.get("uncertain")),
        "selected_count": sum(
            1 for d in decisions.values() if d.get("selected_rtable_id") is not None
        ),
        "disambiguation_attrs": attrs,
        "files": {
            "pair_level_debug_second_pass": out_pairs.name,
            "second_pass_decisions": dec_path.name,
        },
        "note": (
            "Task-adaptation post-process only; does not modify GLEAM core. "
            "Attribute schema is configurable per domain."
        ),
    }
    meta_path = pilot_dir / "second_pass_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", out_pairs)
    print("WROTE", dec_path)
    print("WROTE", meta_path)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Schema-configurable one-to-one disambiguation (multi-match second pass)"
    )
    ap.add_argument("--pilot-dir", type=Path, required=True)
    ap.add_argument("--pairs", type=str, default="pair_level_debug.csv")
    ap.add_argument(
        "--attrs",
        type=str,
        default=",".join(DEFAULT_DISAMBIG_ATTRS),
        help="Comma-separated comparable attributes for this domain",
    )
    args = ap.parse_args()
    attrs = [a.strip() for a in args.attrs.split(",") if a.strip()]
    run_second_pass_on_pilot(args.pilot_dir, pairs_csv=args.pairs, disambiguation_attrs=attrs)


if __name__ == "__main__":
    main()
