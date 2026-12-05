"""
Step 5 P1.5 + P1.5b: risk diagnosis and lightweight adjusted-score reranking.

- Does NOT use hidden gold for selection.
- Does NOT call LLM or human review.
- Reuses field extractors from match_postprocess_constraints.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from match_postprocess_constraints import (
    extract_right_fields,
    load_left_structured,
    load_right_texts,
    _left_row_dict,
    _norm_fuel,
    _norm_trans,
)

HERE = Path(__file__).resolve().parent

MARGIN_LOW = 0.05
MARGIN_HIGH = 0.15
ADJ_LOW_CONF = 0.65
SCORE_NEAR = 0.02
MILEAGE_CONFLICT_DIFF = 15000
PRICE_CONFLICT_DIFF = 4000

SELECTION_RAW = "raw_top1"
SELECTION_ADJUSTED = "adjusted_score_reranking"


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def detect_field_conflicts(left: dict[str, Any], right_fields: dict[str, Any]) -> list[str]:
    conflicts: list[str] = []
    ly = left.get("year")
    ry = right_fields.get("year")
    if ly is not None and ry is not None and not (isinstance(ly, float) and pd.isna(ly)):
        try:
            if abs(int(ly) - int(ry)) > 1:
                conflicts.append("year_conflict")
        except (TypeError, ValueError):
            pass

    lf = _norm_fuel(left.get("fuelType"))
    rf = _norm_fuel(right_fields.get("fuelType"))
    if lf and rf and lf != rf:
        conflicts.append("fuel_conflict")

    lt = _norm_trans(left.get("transmission"))
    rt = _norm_trans(right_fields.get("transmission"))
    if lt and rt and lt != rt:
        conflicts.append("transmission_conflict")

    lm = pd.to_numeric(left.get("mileage"), errors="coerce")
    rm = right_fields.get("mileage_mid")
    if pd.notna(lm) and rm is not None:
        if abs(float(lm) - float(rm)) > MILEAGE_CONFLICT_DIFF:
            conflicts.append("mileage_band_conflict")

    lp = pd.to_numeric(left.get("price"), errors="coerce")
    rp = right_fields.get("price_mid")
    if pd.notna(lp) and rp is not None:
        if abs(float(lp) - float(rp)) > PRICE_CONFLICT_DIFF:
            conflicts.append("price_band_conflict")

    return conflicts


def hard_clue_count(right_fields: dict[str, Any]) -> int:
    keys = ("model", "year", "fuelType", "transmission", "mileage_mid", "price_mid", "engineSize")
    return sum(1 for k in keys if right_fields.get(k) is not None)


def conflict_penalty(conflicts: list[str]) -> float:
    pen = 0.0
    for c in conflicts:
        if c == "year_conflict":
            pen += 0.25
        elif c == "fuel_conflict":
            pen += 0.20
        elif c == "transmission_conflict":
            pen += 0.15
        elif c == "mileage_band_conflict":
            pen += 0.15
        elif c == "price_band_conflict":
            pen += 0.10
    return pen


def evidence_penalty(n_hard: int) -> float:
    if n_hard <= 1:
        return 0.10
    if n_hard == 2:
        return 0.05
    return 0.0


def margin_bonus(margin: float | None) -> float:
    if margin is None:
        return 0.0
    if margin >= MARGIN_HIGH:
        return 0.05
    if margin < MARGIN_LOW:
        return -0.10
    return 0.0


def compute_adjusted_score(
    raw_score: float,
    margin: float | None,
    conflicts: list[str],
    n_hard: int,
) -> float:
    adj = (
        float(raw_score)
        + margin_bonus(margin)
        - conflict_penalty(conflicts)
        - evidence_penalty(n_hard)
    )
    return _clip01(adj)


def _load_candidate_pairs(pilot_dir: Path, matching_run_dir: Path | None) -> pd.DataFrame:
    """Prefer raw multi-candidate pairs; fall back to final."""
    for base in [matching_run_dir, pilot_dir]:
        if base is None:
            continue
        for name in ("matched_pairs_raw.csv", "matched_pairs_scored.csv", "matched_pairs.csv"):
            p = Path(base) / name
            if p.is_file():
                df = pd.read_csv(p)
                if len(df) and "ltable_id" in df.columns and "rtable_id" in df.columns:
                    return df
    for base in [matching_run_dir, pilot_dir]:
        if base is None:
            continue
        p = Path(base) / "matched_pairs_final.csv"
        if p.is_file():
            df = pd.read_csv(p)
            if "ltable_id" not in df.columns and "left_row_id" in df.columns:
                df = df.rename(columns={"left_row_id": "ltable_id", "right_row_id": "rtable_id"})
            return df
    raise FileNotFoundError("no matched_pairs_* found for refinement")


def _ensure_confidence(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "confidence" not in out.columns:
        for c in ("raw_score", "score", "llm_confidence", "matching_confidence"):
            if c in out.columns:
                out["confidence"] = pd.to_numeric(out[c], errors="coerce")
                break
        else:
            out["confidence"] = 0.5
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.5)
    if "predicted" not in out.columns:
        out["predicted"] = 1
    # keep positives when available
    if out["predicted"].nunique() > 1:
        pos = out[out["predicted"].astype(int) == 1]
        if len(pos):
            out = pos.copy()
    return out


def _profile_evidence_penalty(n_agree: int, n_checkable: int) -> float:
    """Same scale as evidence_penalty, counted over profile fields the text supports."""
    need = min(3, max(1, n_checkable))
    if n_agree >= need:
        return 0.0
    if n_agree >= need - 1:
        return 0.05
    return 0.10


def annotate_candidates(
    pairs: pd.DataFrame,
    left_df: pd.DataFrame,
    right_texts: list[str],
    profile: dict | None = None,
) -> pd.DataFrame:
    """Add diagnosis fields for every candidate row. No gold.

    With a matching profile, conflicts / evidence follow the profile's field rules;
    otherwise the vehicle baseline rules apply.
    """
    if profile is not None:
        from matching_profile import ascii_fold, evaluate_pair

        n_checkable = sum(
            1 for f in profile.get("fields") or [] if (f.get("conflict") or {}).get("type") != "none"
        )
        folded_cache: dict[int, str] = {}
    rows = []
    # per-left top1/top2 from raw confidence
    margins: dict[int, tuple[float, float | None, float | None]] = {}
    for lid, grp in pairs.groupby("ltable_id", sort=False):
        scores = sorted(
            [float(x) for x in grp["confidence"].tolist()],
            reverse=True,
        )
        top1 = scores[0] if scores else None
        top2 = scores[1] if len(scores) > 1 else None
        margin = (top1 - top2) if (top1 is not None and top2 is not None) else None
        margins[int(lid)] = (top1 if top1 is not None else 0.0, top2, margin)

    for r in pairs.itertuples(index=False):
        lid = int(r.ltable_id)
        rid = int(r.rtable_id)
        raw = float(r.confidence)
        top1_s, top2_s, margin = margins[lid]
        left = _left_row_dict(left_df, lid)
        try:
            text = str(right_texts[rid])
        except Exception:
            text = ""
        if profile is not None:
            if rid not in folded_cache:
                folded_cache[rid] = ascii_fold(text)
            conflicts, agrees, pen = evaluate_pair(profile, left, folded=folded_cache[rid])
            n_hard = len(agrees)
            ev_pen = _profile_evidence_penalty(n_hard, n_checkable)
            adj = _clip01(raw + margin_bonus(margin) - pen - ev_pen)
            weak_evidence = ev_pen >= 0.10
        else:
            fields = extract_right_fields(text)
            conflicts = detect_field_conflicts(left, fields)
            n_hard = hard_clue_count(fields)
            adj = compute_adjusted_score(raw, margin, conflicts, n_hard)
            weak_evidence = n_hard <= 1
        flags: list[str] = []
        if margin is not None and margin < MARGIN_LOW:
            flags.append("low_margin")
        if conflicts:
            flags.append("field_conflict")
        if weak_evidence:
            flags.append("insufficient_evidence")
        if adj < ADJ_LOW_CONF:
            flags.append("low_adjusted_confidence")
        rows.append(
            {
                "ltable_id": lid,
                "rtable_id": rid,
                "raw_score": round(raw, 4),
                "raw_confidence": round(raw, 4),
                "top1_score": round(top1_s, 4) if top1_s is not None else None,
                "top2_score": round(top2_s, 4) if top2_s is not None else None,
                "margin": None if margin is None else round(margin, 4),
                "field_conflicts": "|".join(conflicts),
                "field_conflict_count": len(conflicts),
                "hard_clue_count": n_hard,
                "evidence_sufficiency": n_hard,
                "adjusted_score": round(adj, 4),
                "adjusted_confidence": round(adj, 4),
                "risk_flags": "|".join(flags),
                "candidate_rank": getattr(r, "candidate_rank", None),
                "reason_source": "profile_rules" if profile is not None else "heuristic",
            }
        )
    return pd.DataFrame(rows)


def select_raw_top1(annotated: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for lid, grp in annotated.groupby("ltable_id", sort=False):
        best = grp.sort_values(
            ["raw_score", "adjusted_score"], ascending=[False, False]
        ).iloc[0]
        chosen.append(best)
    return pd.DataFrame(chosen)


def select_adjusted_top1(annotated: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for lid, grp in annotated.groupby("ltable_id", sort=False):
        best = grp.sort_values(
            ["adjusted_score", "margin", "field_conflict_count", "raw_score"],
            ascending=[False, False, True, False],
        ).iloc[0]
        chosen.append(best)
    return pd.DataFrame(chosen)


def resolve_one_to_one(selected: pd.DataFrame) -> pd.DataFrame:
    """
    If multiple lefts claim the same rtable_id, keep the best by
    adjusted_score → margin → fewer conflicts. Losers get unresolved / conflict flags.
    """
    if selected.empty:
        return selected.copy()
    out = selected.copy().reset_index(drop=True)
    out["one_to_one_winner"] = True
    out["unresolved_conflict"] = False
    keep_idx: set[int] = set()
    drop_idx: set[int] = set()

    for rid, grp in out.groupby("rtable_id", sort=False):
        if len(grp) <= 1:
            keep_idx.update(grp.index.tolist())
            continue
        ranked = grp.sort_values(
            ["adjusted_score", "margin", "field_conflict_count", "raw_score"],
            ascending=[False, False, True, False],
        )
        winner = ranked.iloc[0]
        rest = ranked.iloc[1:]
        # close race → unresolved on all, keep none as high-confidence
        if len(rest):
            w_score = float(winner["adjusted_score"])
            r_score = float(rest.iloc[0]["adjusted_score"])
            w_margin = float(winner["margin"]) if pd.notna(winner["margin"]) else 0.0
            r_margin = float(rest.iloc[0]["margin"]) if pd.notna(rest.iloc[0]["margin"]) else 0.0
            close = abs(w_score - r_score) <= SCORE_NEAR and abs(w_margin - r_margin) <= SCORE_NEAR
            if close and int(winner["field_conflict_count"]) == int(rest.iloc[0]["field_conflict_count"]):
                for i in ranked.index:
                    out.at[i, "unresolved_conflict"] = True
                    out.at[i, "one_to_one_winner"] = False
                    flags = str(out.at[i, "risk_flags"] or "")
                    extra = ["one_to_one_conflict", "unresolved_conflict"]
                    for f in extra:
                        if f not in flags.split("|"):
                            flags = (flags + "|" + f).strip("|")
                    out.at[i, "risk_flags"] = flags
                    out.at[i, "adjusted_confidence"] = min(
                        float(out.at[i, "adjusted_confidence"]), 0.55
                    )
                # keep winner still as selected but flagged
                keep_idx.add(int(ranked.index[0]))
                drop_idx.update(int(i) for i in ranked.index[1:])
                continue

        keep_idx.add(int(ranked.index[0]))
        for i in ranked.index[1:]:
            drop_idx.add(int(i))
            out.at[i, "one_to_one_winner"] = False
            flags = str(out.at[i, "risk_flags"] or "")
            if "one_to_one_conflict" not in flags.split("|"):
                flags = (flags + "|one_to_one_conflict").strip("|")
            out.at[i, "risk_flags"] = flags

    # winners only in final selection
    winners = out.loc[sorted(keep_idx)].copy()
    # annotate losers' flags already stored; return winners for final pairs
    winners["selection_note"] = winners.apply(
        lambda r: "unresolved_conflict" if r.get("unresolved_conflict") else "selected",
        axis=1,
    )
    return winners


def _load_gold_rtable(pilot_dir: Path | None, matching_run_dir: Path | None) -> dict[int, int] | None:
    for base in [matching_run_dir, pilot_dir]:
        if base is None:
            continue
        p = Path(base) / "ground_truth.csv"
        if p.is_file():
            gdf = pd.read_csv(p)
            if "ltable_id" in gdf.columns and "rtable_id" in gdf.columns:
                return {
                    int(r.ltable_id): int(r.rtable_id)
                    for r in gdf.itertuples(index=False)
                    if pd.notna(r.ltable_id) and pd.notna(r.rtable_id)
                }
    return None


def _read_id_list(path: Path) -> list[int] | None:
    if not path.is_file():
        return None
    try:
        return [int(x) for x in json.loads(path.read_text(encoding="utf-8"))]
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def _gold_outcome(
    pilot: Path, mrd: Path, adj_sel: pd.DataFrame, gold, comparison: dict, annotated: pd.DataFrame
) -> dict:
    """Three denominators: accepted matches, and every entity sent to the matcher."""
    limit = 0
    meta_path = mrd / "matching_run_meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        limit = int(meta.get("llm_left_limit") or (meta.get("params") or {}).get("llm_left_limit") or 0)
    requested = _read_id_list(pilot / "llm_left_ids.json") if limit > 0 else None
    if not requested:
        requested = _read_id_list(pilot / "matchable_left_ids.json")
    adj_map = {
        int(r.ltable_id): int(r.rtable_id) for r in adj_sel.itertuples(index=False)
    } if len(adj_sel) else {}
    if gold is not None and requested:
        scope = [i for i in requested if i in gold]
    elif gold is not None and len(annotated):
        scope = sorted(int(x) for x in annotated["ltable_id"].unique() if int(x) in gold)
    else:
        scope = requested or []
    accepted = sum(1 for i in scope if i in adj_map) if scope else int(len(adj_sel))
    correct = (
        sum(1 for i in scope if adj_map.get(i) == gold.get(i)) if gold is not None and scope else None
    )
    n_eval = len(scope) if scope else int(comparison.get("left_entity_count") or 0)
    out = {
        "evaluated_count": n_eval,
        "accepted_count": accepted,
    }
    if correct is not None and n_eval:
        out["correct_count"] = correct
        out["match_coverage"] = round(accepted / n_eval, 4)
        out["accuracy_among_accepted"] = round(correct / accepted, 4) if accepted else None
        out["correct_match_rate"] = round(correct / n_eval, 4)
    return out


def _accuracy(selected: pd.DataFrame, gold: dict[int, int] | None) -> float | None:
    if gold is None or selected.empty:
        return None
    correct = 0
    total = 0
    for r in selected.itertuples(index=False):
        lid = int(r.ltable_id)
        if lid not in gold:
            continue
        total += 1
        if int(r.rtable_id) == int(gold[lid]):
            correct += 1
    return round(correct / total, 4) if total else None


def _multi_match_count(pairs: pd.DataFrame) -> int:
    if pairs.empty or "rtable_id" not in pairs.columns:
        return 0
    vc = pairs["rtable_id"].value_counts()
    return int((vc > 1).sum())


def _map_entity_anon(
    selected: pd.DataFrame,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame | None,
    gold_entity: dict[int, str] | None,
) -> pd.DataFrame:
    out = selected.copy()
    # entity_id from ground_truth-style map preferred via left id→entity if present
    if "entity_id" not in out.columns:
        if "entity_id" in left_df.columns:
            if "id" in left_df.columns:
                m = dict(zip(left_df["id"].astype(int), left_df["entity_id"].astype(int)))
                out["entity_id"] = out["ltable_id"].map(m)
            else:
                out["entity_id"] = out["ltable_id"].map(
                    lambda i: int(left_df.iloc[int(i)]["entity_id"])
                    if 0 <= int(i) < len(left_df)
                    else None
                )
        else:
            # try ground_truth entity map passed separately later
            out["entity_id"] = out["ltable_id"]

    if "anonymous_text_id" not in out.columns:
        if right_df is not None and "anonymous_text_id" in right_df.columns:
            out["anonymous_text_id"] = out["rtable_id"].map(
                lambda i: str(right_df.iloc[int(i)]["anonymous_text_id"])
                if 0 <= int(i) < len(right_df)
                else f"ANON_{int(i)+1:06d}"
            )
        else:
            out["anonymous_text_id"] = out["rtable_id"].map(
                lambda i: f"ANON_{int(i)+1:06d}"
            )
    return out


def build_comparison_report(
    *,
    matching_run_id: str,
    selection_mode: str,
    raw_sel: pd.DataFrame,
    adj_sel: pd.DataFrame,
    gold: dict[int, int] | None,
    annotated: pd.DataFrame,
) -> dict:
    raw_acc = _accuracy(raw_sel, gold)
    adj_acc = _accuracy(adj_sel, gold)
    raw_map = {int(r.ltable_id): int(r.rtable_id) for r in raw_sel.itertuples(index=False)}
    adj_map = {int(r.ltable_id): int(r.rtable_id) for r in adj_sel.itertuples(index=False)}
    changed = 0
    improved = 0
    regressed = 0
    for lid, adj_r in adj_map.items():
        raw_r = raw_map.get(lid)
        if raw_r is None or raw_r == adj_r:
            continue
        changed += 1
        if gold is not None and lid in gold:
            g = gold[lid]
            if adj_r == g and raw_r != g:
                improved += 1
            elif adj_r != g and raw_r == g:
                regressed += 1

    # multi-match before = raw selection collisions; after = adjusted winners
    multi_before = _multi_match_count(raw_sel)
    multi_after = _multi_match_count(adj_sel)

    n_left = int(annotated["ltable_id"].nunique()) if len(annotated) else 0
    raw_cov = round(len(raw_sel) / n_left, 4) if n_left else None
    adj_cov = round(len(adj_sel) / n_left, 4) if n_left else None

    return {
        "matching_run_id": matching_run_id,
        "selection_mode": selection_mode,
        "reason_source": "heuristic",
        "raw_acc": raw_acc,
        "adjusted_acc": adj_acc,
        "raw_coverage": raw_cov,
        "adjusted_coverage": adj_cov,
        "changed_pairs": changed,
        "improved_cases": improved,
        "regressed_cases": regressed,
        "multi_match_before": multi_before,
        "multi_match_after": multi_after,
        "candidate_rows_annotated": int(len(annotated)),
        "raw_selected_count": int(len(raw_sel)),
        "adjusted_selected_count": int(len(adj_sel)),
        # LLM-annotated unique lefts (may be < batch_size when some lefts are unmatchable)
        "left_entity_count": n_left,
        "has_gold": gold is not None,
        "note": (
            "hidden gold used only for evaluation metrics; not used in selection. "
            "Adjusted selection enforces one-to-one; coverage may drop while accuracy among matched rises."
            if gold is not None
            else "No gold available; accuracy comparison omitted."
        ),
    }


def refine_matching_run(
    matching_run_dir: Path,
    *,
    pilot_dir: Path | None = None,
    matching_run_id: str | None = None,
    selection_mode: str = SELECTION_ADJUSTED,
) -> dict:
    """
    P1.5 diagnosis + optional P1.5b selection.
    Writes artifacts into matching_run_dir.
    """
    mrd = Path(matching_run_dir)
    mrd.mkdir(parents=True, exist_ok=True)
    run_id = matching_run_id or mrd.name
    pilot = Path(pilot_dir) if pilot_dir else None
    if pilot is None:
        # try meta
        meta_p = mrd / "matching_run_meta.json"
        if not meta_p.is_file():
            meta_p = mrd / "meta.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            rel = meta.get("pilot_dir") or (meta.get("params") or {}).get("pilot_dir")
            if rel:
                cand = HERE / str(rel)
                if cand.is_dir():
                    pilot = cand
        if pilot is None and (mrd / "structured.csv").is_file():
            pilot = mrd

    if pilot is None:
        return {"ok": False, "error": "pilot_dir missing for score refinement"}

    pairs = _ensure_confidence(_load_candidate_pairs(pilot, mrd))
    left_df = load_left_structured(pilot)
    right_texts = load_right_texts(pilot)
    right_df = None
    for name in ("text_no_id_shuffled.csv", "right_text_no_id_shuffled.csv"):
        rp = pilot / name
        if rp.is_file():
            right_df = pd.read_csv(rp)
            break

    profile = None
    prof_path = pilot / "matching_profile.json"
    if prof_path.is_file():
        profile = json.loads(prof_path.read_text(encoding="utf-8"))
    annotated = annotate_candidates(pairs, left_df, right_texts, profile)
    raw_sel = select_raw_top1(annotated)
    adj_pre = select_adjusted_top1(annotated)
    adj_sel = resolve_one_to_one(adj_pre)

    gold = _load_gold_rtable(pilot, mrd)

    # evaluation-only high_confidence_wrong flags on final selection rows
    def _add_eval_flags(sel: pd.DataFrame) -> pd.DataFrame:
        out = sel.copy()
        if gold is None:
            return out
        flags_list = []
        for r in out.itertuples(index=False):
            flags = [f for f in str(getattr(r, "risk_flags", "") or "").split("|") if f]
            lid = int(r.ltable_id)
            rid = int(r.rtable_id)
            raw_c = float(r.raw_confidence)
            if lid in gold and rid != gold[lid] and raw_c >= 0.85:
                if "high_confidence_wrong" not in flags:
                    flags.append("high_confidence_wrong")
            flags_list.append("|".join(flags))
        out["risk_flags"] = flags_list
        return out

    raw_sel = _add_eval_flags(raw_sel)
    adj_sel = _add_eval_flags(adj_sel)

    comparison = build_comparison_report(
        matching_run_id=run_id,
        selection_mode=selection_mode,
        raw_sel=raw_sel,
        adj_sel=adj_sel,
        gold=gold,
        annotated=annotated,
    )

    # entity_id from ground_truth if available
    gt_entity = {}
    gtp = pilot / "ground_truth.csv"
    if gtp.is_file():
        gtdf = pd.read_csv(gtp)
        if "ltable_id" in gtdf.columns and "entity_id" in gtdf.columns:
            gt_entity = {
                int(r.ltable_id): int(r.entity_id)
                for r in gtdf.itertuples(index=False)
                if pd.notna(r.ltable_id) and pd.notna(r.entity_id)
            }

    final_src = adj_sel if selection_mode == SELECTION_ADJUSTED else raw_sel
    final_src = _map_entity_anon(final_src, left_df, right_df, None)
    if gt_entity:
        final_src["entity_id"] = final_src["ltable_id"].map(
            lambda i: gt_entity.get(int(i), i)
        )

    raw_snap = _map_entity_anon(raw_sel, left_df, right_df, None)
    if gt_entity:
        raw_snap["entity_id"] = raw_snap["ltable_id"].map(
            lambda i: gt_entity.get(int(i), i)
        )

    def _finalize_cols(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
        out = df.copy()
        out["confidence"] = out["adjusted_confidence"] if strategy == SELECTION_ADJUSTED else out["raw_confidence"]
        out["decision"] = out["adjusted_confidence"].apply(
            lambda c: "accepted"
            if float(c) >= ADJ_LOW_CONF
            else "risky"
        )
        out["match_strategy"] = (
            "adjusted_score_rerank_o2o"
            if strategy == SELECTION_ADJUSTED
            else "raw_top1"
        )
        out["reason"] = out.apply(
            lambda r: (
                f"raw={r.raw_confidence:.2f}, adjusted={r.adjusted_confidence:.2f}, "
                f"margin={r.margin if pd.notna(r.margin) else 'n/a'}, "
                f"conflicts={r.field_conflicts or 'none'}, "
                f"flags={r.risk_flags or 'none'}"
            ),
            axis=1,
        )
        out["predicted"] = 1
        cols = [
            "entity_id",
            "anonymous_text_id",
            "ltable_id",
            "rtable_id",
            "raw_confidence",
            "adjusted_confidence",
            "confidence",
            "top1_score",
            "top2_score",
            "margin",
            "field_conflicts",
            "hard_clue_count",
            "evidence_sufficiency",
            "risk_flags",
            "decision",
            "reason",
            "reason_source",
            "match_strategy",
            "predicted",
        ]
        return out[[c for c in cols if c in out.columns]]

    final_out = _finalize_cols(final_src, selection_mode)
    raw_out = _finalize_cols(raw_snap, SELECTION_RAW)

    final_out.to_csv(mrd / "matched_pairs_final.csv", index=False)
    raw_out.to_csv(mrd / "matched_pairs_raw_selection.csv", index=False)
    annotated.to_csv(mrd / "candidate_scores_annotated.csv", index=False)
    # Risky matches = any risk flag
    risky = final_out[
        final_out["risk_flags"].fillna("").astype(str).str.len() > 0
    ].copy()
    risky.to_csv(mrd / "risky_matches.csv", index=False)
    # backward-compat alias
    risky.to_csv(mrd / "low_confidence_pairs.csv", index=False)

    comparison.update(_gold_outcome(pilot, mrd, adj_sel, gold, comparison, annotated))
    comparison["risky_count"] = int(len(risky))
    comparison["unmatched_count"] = int(
        max(0, (comparison.get("evaluated_count") or comparison.get("left_entity_count") or 0) - len(final_out))
    )
    comparison["conflict_rules"] = "matching_profile" if profile is not None else "vehicle_baseline"
    write_json(mrd / "matching_comparison_report.json", comparison)

    # confidence distribution on adjusted (final) confidence
    buckets_def = [
        ("0.9-1.0", 0.9, 1.01),
        ("0.8-0.9", 0.8, 0.9),
        ("0.7-0.8", 0.7, 0.8),
        ("0.6-0.7", 0.6, 0.7),
        ("0.5-0.6", 0.5, 0.6),
        ("<0.5", -0.01, 0.5),
    ]
    conf = pd.to_numeric(final_out["adjusted_confidence"], errors="coerce")
    buckets = []
    for label, lo, hi in buckets_def:
        mask = conf.notna() & (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        acc = None
        if gold is not None and cnt:
            sub = final_out.loc[mask]
            correct = 0
            total = 0
            for r in sub.itertuples(index=False):
                lid = int(r.ltable_id)
                if lid not in gold:
                    continue
                total += 1
                if int(r.rtable_id) == gold[lid]:
                    correct += 1
            acc = round(correct / total, 4) if total else None
        buckets.append({"range": label, "count": cnt, "accuracy": acc})

    write_json(
        mrd / "confidence_distribution.json",
        {
            "matching_run_id": run_id,
            "reason_source": "heuristic",
            "selection_mode": selection_mode,
            "confidence_field": "adjusted_confidence",
            "confidence_thresholds": {
                "high": 0.85,
                "medium": ADJ_LOW_CONF,
                "low": ADJ_LOW_CONF,
            },
            "buckets": buckets,
            "has_gold": gold is not None,
        },
    )

    # wrong examples from final selection
    wrong = {"matching_run_id": run_id, "examples": [], "note": None}
    if gold is None:
        wrong["note"] = "No hidden gold available; wrong_examples not computed."
    else:
        examples = []
        for r in final_out.itertuples(index=False):
            lid = int(r.ltable_id)
            if lid not in gold:
                continue
            if int(r.rtable_id) == gold[lid]:
                continue
            examples.append(
                {
                    "entity_id": int(r.entity_id) if pd.notna(r.entity_id) else lid,
                    "ltable_id": lid,
                    "predicted_anonymous_text_id": str(r.anonymous_text_id),
                    "predicted_rtable_id": int(r.rtable_id),
                    "gold_rtable_id": int(gold[lid]),
                    "gold_anonymous_text_id": (
                        str(right_df.iloc[int(gold[lid])]["anonymous_text_id"])
                        if right_df is not None
                        and "anonymous_text_id" in right_df.columns
                        and 0 <= int(gold[lid]) < len(right_df)
                        else f"ANON_{int(gold[lid])+1:06d}"
                    ),
                    "raw_confidence": float(r.raw_confidence),
                    "adjusted_confidence": float(r.adjusted_confidence),
                    "risk_flags": str(r.risk_flags or ""),
                    "error_type": "mismatch",
                    "reason": str(r.reason),
                    "reason_source": "heuristic",
                }
            )
            if len(examples) >= 50:
                break
        wrong["examples"] = examples
    write_json(mrd / "wrong_examples.json", wrong)

    # update meta snippet
    meta_path = mrd / "matching_run_meta.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta.update(
        {
            "matching_run_id": run_id,
            "selection_mode": selection_mode,
            "reason_source": "heuristic",
            "conflict_rules": "matching_profile" if profile is not None else "vehicle_baseline",
            "matching_profile_hash": (profile or {}).get("profile_hash"),
            "comparison": {
                "raw_acc": comparison.get("raw_acc"),
                "adjusted_acc": comparison.get("adjusted_acc"),
                "changed_pairs": comparison.get("changed_pairs"),
                "improved_cases": comparison.get("improved_cases"),
                "regressed_cases": comparison.get("regressed_cases"),
            },
            "artifacts": [
                "matched_pairs_final.csv",
                "matched_pairs_raw_selection.csv",
                "candidate_scores_annotated.csv",
                "matching_comparison_report.json",
                "risky_matches.csv",
                "confidence_distribution.json",
                "wrong_examples.json",
            ],
        }
    )
    write_json(meta_path, meta)

    return {
        "ok": True,
        "selection_mode": selection_mode,
        "comparison": comparison,
        "final_count": int(len(final_out)),
        "risky_count": int(len(risky)),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--matching-run", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, default=None)
    ap.add_argument(
        "--selection-mode",
        choices=[SELECTION_RAW, SELECTION_ADJUSTED],
        default=SELECTION_ADJUSTED,
    )
    args = ap.parse_args()
    res = refine_matching_run(
        args.matching_run,
        pilot_dir=args.pilot,
        selection_mode=args.selection_mode,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
