"""
Build matching_report.json/md from a finished GLEAM pilot run.

Usage:
  python build_matching_report.py --pilot gleam_full/ukaudi_dryrun100_s42_a3k20_v4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

GATE = {
    "acc_all_ge": 0.60,
    "among_matched_ge": 0.70,
    "coverage_ge": 0.80,
}


def _parse_topk(path: Path) -> dict[int, list[int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {}
    n, k = map(int, lines[0].split())
    out: dict[int, list[int]] = {}
    for i, line in enumerate(lines[1 : n + 1]):
        ids = []
        for part in line.strip().split(") ("):
            part = part.strip("() ")
            if not part:
                continue
            nid = int(part.split(",")[0].strip())
            ids.append(nid)
        out[i] = ids[:k]
    return out


def build_report(pilot: Path) -> dict:
    pilot = pilot.resolve()
    eval_path = pilot / "eval_report.json"
    if not eval_path.is_file():
        raise FileNotFoundError(f"missing {eval_path}; run LLM matching first")

    eval_rep = json.loads(eval_path.read_text(encoding="utf-8"))
    meta = {}
    if (pilot / "meta.json").is_file():
        meta = json.loads((pilot / "meta.json").read_text(encoding="utf-8"))

    top1 = eval_rep.get("top1_constrained_metrics") or {}
    multi = eval_rep.get("multi_match") or {}
    conf = eval_rep.get("confidence_stats") or {}
    gpsr = eval_rep.get("gold_positive_selection") or {}
    raw = eval_rep.get("raw_pair_metrics") or {}

    acc_all = top1.get("top1_accuracy")
    among = top1.get("top1_accuracy_among_matched")
    coverage = top1.get("coverage")

    gate_pass = False
    if acc_all is not None and among is not None and coverage is not None:
        gate_pass = (
            (acc_all >= GATE["acc_all_ge"] or among >= GATE["among_matched_ge"])
            and coverage >= GATE["coverage_ge"]
        )

    # wrong cases: top1 != gold, gold already in topk neighbors
    neighbors = _parse_topk(pilot / "topk_neighbors.txt")
    gt = pd.read_csv(pilot / "ground_truth.csv")
    gold = {int(r.ltable_id): int(r.rtable_id) for r in gt.itertuples(index=False)}
    matched = pd.read_csv(pilot / "matched_pairs.csv") if (pilot / "matched_pairs.csv").is_file() else None
    left_match = (pilot / "left_matching.txt").read_text(encoding="utf-8").splitlines()
    right = pd.read_csv(pilot / "text_no_id_shuffled.csv")

    pred: dict[int, dict] = {}
    if matched is not None and len(matched):
        for r in matched.itertuples(index=False):
            lid = int(r.ltable_id)
            pred[lid] = {
                "rtable_id": int(r.rtable_id),
                "confidence": float(getattr(r, "confidence", float("nan"))),
            }

    wrong = []
    gold_in_topk_misses = []
    for lid, grid in gold.items():
        cands = neighbors.get(lid, [])
        gold_in = grid in cands
        picked = pred.get(lid)
        if picked is None:
            if gold_in:
                gold_in_topk_misses.append({"ltable_id": lid, "gold": grid, "reason": "no_top1"})
            continue
        if picked["rtable_id"] == grid:
            continue
        if not gold_in:
            continue
        # gold in topk but wrong pick
        left_snip = left_match[lid][:180] if lid < len(left_match) else ""
        gold_snip = str(right.iloc[grid]["description_text"])[:180] if grid < len(right) else ""
        pick_snip = (
            str(right.iloc[picked["rtable_id"]]["description_text"])[:180]
            if picked["rtable_id"] < len(right)
            else ""
        )
        wrong.append(
            {
                "ltable_id": lid,
                "gold_rtable_id": grid,
                "picked_rtable_id": picked["rtable_id"],
                "picked_confidence": picked["confidence"],
                "gold_rank_in_topk": cands.index(grid) + 1,
                "left_matching_snip": left_snip,
                "gold_text_snip": gold_snip,
                "picked_text_snip": pick_snip,
            }
        )

    wrong = wrong[:15]
    gold_in_topk_misses = gold_in_topk_misses[:10]

    report = {
        "pilot": str(pilot),
        "candidate_generation": meta.get("candidate_generation", "unknown"),
        "neighbor_k": meta.get("neighbor_k"),
        "text_source": meta.get("text_source"),
        "config": eval_rep.get("config")
        or {
            "left_matching": True,
            "one_to_one_rule": "top1_conf_then_rank",
            "second_pass": False,
        },
        "metrics": {
            "acc_all": acc_all,
            "acc_among_matched": among,
            "coverage": coverage,
            "precision": top1.get("precision"),
            "recall": top1.get("recall"),
            "f1": top1.get("f1"),
            "multi_match_count": multi.get("multi_match_count"),
            "max_matches_per_left": multi.get("max_matches_per_left"),
            "lefts_with_zero_match": multi.get("lefts_with_zero_match"),
            "avg_confidence": conf.get("avg_confidence") or conf.get("mean"),
            "confidence_stats": conf,
            "gold_positive_selection_rate": gpsr.get("gold_positive_selection_rate"),
            "gold_positive_left_count": gpsr.get("gold_positive_left_count"),
            "gold_positive_selected_correct": gpsr.get("gold_positive_selected_correct"),
            "raw_pair_metrics": raw,
        },
        "a3_gold_at_k_rate": meta.get("a3_gold_at_k_rate"),
        "gate": {
            **GATE,
            "passed": gate_pass,
            "recommendation": (
                "PASS → consider dryrun300_s42_v4_fullright"
                if gate_pass
                else "FAIL → tune prompt / near-dup / assignment; do not scale"
            ),
        },
        "wrong_cases_gold_in_topk": wrong,
        "no_top1_but_gold_in_topk": gold_in_topk_misses,
        "n_wrong_cases_listed": len(wrong),
        "source_eval_report": "eval_report.json",
    }
    return report


def write_md(report: dict, path: Path) -> None:
    m = report["metrics"]
    g = report["gate"]
    lines = [
        "# Matching report (v4 full-right LLM)",
        "",
        f"- Pilot: `{report['pilot']}`",
        f"- Candidate generation: **{report.get('candidate_generation')}** (k={report.get('neighbor_k')})",
        f"- Text source: `{report.get('text_source')}`",
        "",
        "## Metrics",
        "",
        f"| metric | value |",
        f"|--------|-------|",
        f"| Acc all | {m.get('acc_all')} |",
        f"| Acc among matched | {m.get('acc_among_matched')} |",
        f"| coverage | {m.get('coverage')} |",
        f"| precision / recall / F1 | {m.get('precision')} / {m.get('recall')} / {m.get('f1')} |",
        f"| multi_match_count | {m.get('multi_match_count')} |",
        f"| lefts_with_zero_match | {m.get('lefts_with_zero_match')} |",
        f"| avg_confidence | {m.get('avg_confidence')} |",
        f"| gold_positive_selection_rate | {m.get('gold_positive_selection_rate')} |",
        f"| GPSR n (eligible / correct) | {m.get('gold_positive_left_count')} / {m.get('gold_positive_selected_correct')} |",
        "",
        "## Gate",
        "",
        f"- Thresholds: Acc all ≥ {g['acc_all_ge']} **or** among-matched ≥ {g['among_matched_ge']}, "
        f"and coverage ≥ {g['coverage_ge']}",
        f"- Passed: **{g['passed']}**",
        f"- Recommendation: {g['recommendation']}",
        "",
        "## Wrong cases (gold in top-k, top1 wrong)",
        "",
    ]
    wrong = report.get("wrong_cases_gold_in_topk") or []
    if not wrong:
        lines.append("_None listed._")
    else:
        for i, w in enumerate(wrong, 1):
            lines.append(
                f"### {i}. left={w['ltable_id']} gold={w['gold_rtable_id']} "
                f"(rank {w['gold_rank_in_topk']}) → picked={w['picked_rtable_id']} "
                f"conf={w['picked_confidence']}"
            )
            lines.append(f"- left: {w['left_matching_snip']}")
            lines.append(f"- gold: {w['gold_text_snip']}")
            lines.append(f"- picked: {w['picked_text_snip']}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pilot",
        type=Path,
        default=HERE / "gleam_full" / "ukaudi_dryrun100_s42_a3k20_v4",
    )
    args = ap.parse_args()
    pilot = args.pilot
    report = build_report(pilot)
    (pilot / "matching_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_md(report, pilot / "matching_report.md")
    print(json.dumps({"gate": report["gate"], "metrics": {
        k: report["metrics"][k]
        for k in (
            "acc_all",
            "acc_among_matched",
            "coverage",
            "gold_positive_selection_rate",
            "multi_match_count",
        )
    }}, indent=2))
    print(f"wrote {pilot / 'matching_report.json'}")
    print(f"wrote {pilot / 'matching_report.md'}")


if __name__ == "__main__":
    main()
