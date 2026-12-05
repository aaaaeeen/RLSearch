"""
Rule-based interpretability payloads for interactive inference.

Pair explanations, preference portraits, candidate-question ranking,
and final-result credibility — no invented shrinkage percentages.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ea_shared import format_attr_labels

# Raw (org) preference direction: True = higher better for the user
HIGHER_BETTER = {
    "year": True,
    "price": False,
    "mileage": False,
    "tax": False,
    "mpg": True,
    "enginesize": True,
    "economy_score": True,
    "condition_score": True,
    "comfort_score": True,
    "maintenance_score": True,
    "family_score": True,
    "sportiness_score": True,
    "tech_score": True,
    "appearance_score": True,
    "safety_score": True,
    "reliability_score": True,
}


def _direction_map(higher_better: dict | None) -> dict[str, bool]:
    out: dict[str, bool] = {}
    if not isinstance(higher_better, dict):
        return out
    for key, raw in higher_better.items():
        name = str(key).strip()
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("lower_better", "lower_is_better", "false", "0"):
                flag = False
            else:
                flag = low in ("higher_better", "higher_is_better", "true", "1")
        else:
            flag = bool(raw)
        out[name] = flag
        out[name.lower()] = flag
    return out


def _is_higher_better(attr: str, higher_better: dict | None = None) -> bool:
    mapped = _direction_map(higher_better)
    name = str(attr).strip()
    if name in mapped:
        return mapped[name]
    if name.lower() in mapped:
        return mapped[name.lower()]
    return HIGHER_BETTER.get(name.lower(), True)


def _fmt_val(v: float, attr: str) -> str:
    a = str(attr).lower()
    if a in ("year", "price", "mileage", "tax") and abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    if a.endswith("_score") or a in ("mpg", "enginesize"):
        return f"{v:.3g}"
    return f"{v:.4g}"


def _rel_gap(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / scale


def build_pair_explanation(
    coord_a: list | np.ndarray,
    coord_b: list | np.ndarray,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
    top_k: int = 3,
    higher_better: dict | None = None,
) -> dict:
    """Structured tradeoff card for the current comparison pair."""
    a = np.asarray(coord_a, dtype=float).ravel()
    b = np.asarray(coord_b, dtype=float).ravel()
    labels = attr_labels or format_attr_labels(attr_names)
    dim = min(len(a), len(b), len(attr_names), len(labels))
    gaps = []
    for i in range(dim):
        gaps.append((_rel_gap(float(a[i]), float(b[i])), i))
    gaps.sort(reverse=True)
    picked = gaps[: max(1, min(top_k, dim))]

    tradeoff_dims = [labels[i] for _, i in picked]
    car_a_adv = []
    car_b_adv = []
    for _, i in picked:
        name = attr_names[i]
        lab = labels[i]
        va, vb = float(a[i]), float(b[i])
        higher = _is_higher_better(name, higher_better)
        a_better = (va > vb) if higher else (va < vb)
        if abs(va - vb) < 1e-12:
            continue
        if a_better:
            car_a_adv.append(f"{lab} better ({_fmt_val(va, name)} vs {_fmt_val(vb, name)})")
        else:
            car_b_adv.append(f"{lab} better ({_fmt_val(vb, name)} vs {_fmt_val(va, name)})")

    dims_phrase = ", ".join(tradeoff_dims) if tradeoff_dims else "several attributes"
    why = (
        f"Both candidates can still be optimal inside the current preference range; "
        f"your choice helps the system learn what you value more (this round mainly: {dims_phrase})."
    )
    return {
        "tradeoff_dims": tradeoff_dims,
        "car_a_advantages": car_a_adv or ["Attributes are close; differences are small"],
        "car_b_advantages": car_b_adv or ["Attributes are close; differences are small"],
        "why_this_pair": why,
    }


def _labeled_value_lines(
    coord: list | np.ndarray,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
    prefix: str = "",
) -> list[str]:
    values = np.asarray(coord, dtype=float).ravel()
    labels = attr_labels or format_attr_labels(attr_names)
    dim = min(len(values), len(attr_names), len(labels))
    head = f"{prefix}: " if prefix else ""
    return [
        f"- {head}{labels[i]} = {_fmt_val(float(values[i]), attr_names[i])}"
        for i in range(dim)
    ]


def format_pair_llm_prompt(
    coord_a: list | np.ndarray,
    coord_b: list | np.ndarray,
    attr_names: list[str],
    attr_labels: list[str] | None,
    pair_explanation: dict | None = None,
) -> str:
    """Ground the streaming pair description in labeled org values.

    Raw numpy dumps caused inverted comparisons (e.g. 'lower Price (189 vs 60)')
    and false equalities ('Both have Toward=1' when values are 1 vs 10).
    """
    a = np.asarray(coord_a, dtype=float).ravel()
    b = np.asarray(coord_b, dtype=float).ravel()
    labels = attr_labels or format_attr_labels(attr_names)
    dim = min(len(a), len(b), len(attr_names), len(labels))
    lines = []
    for i in range(dim):
        name = attr_names[i]
        lab = labels[i]
        va = _fmt_val(float(a[i]), name)
        vb = _fmt_val(float(b[i]), name)
        lines.append(f"- {lab}: Entity 1 = {va}, Entity 2 = {vb}")
    expl = pair_explanation or {}
    a_adv = expl.get("car_a_advantages") or expl.get("entity_a_advantages") or []
    b_adv = expl.get("car_b_advantages") or expl.get("entity_b_advantages") or []
    a_txt = "; ".join(str(x) for x in a_adv) or "none"
    b_txt = "; ".join(str(x) for x in b_adv) or "none"
    focus = ", ".join(expl.get("tradeoff_dims") or []) or "the listed attributes"
    value_block = "\n".join(lines) if lines else "- (no attributes)"
    return (
        "Two entities are compared. Use ONLY the labeled values below.\n"
        f"Values:\n{value_block}\n"
        f"Ground-truth advantages (do not invert):\n"
        f"- Entity 1: {a_txt}\n"
        f"- Entity 2: {b_txt}\n"
        f"Write at most 50 words on {focus}. "
        "Quote these exact numbers. "
        "Never say a larger number is lower. "
        "Never say two attributes are equal unless the two numbers are identical. "
        "Do not invent extra facts."
    )


def format_entity_llm_prompt(
    coord,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
    *,
    stop_reason: str | None = None,
    win_reason: str | None = None,
) -> str:
    """Ground the final-recommendation description in labeled org values."""
    value_block = "\n".join(_labeled_value_lines(coord, attr_names, attr_labels)) or "- (no attributes)"
    stop = (stop_reason or "").strip() or "not provided"
    win = (win_reason or "").strip() or "not provided"
    return (
        "Describe the recommended entity using ONLY the labeled values below.\n"
        f"Values:\n{value_block}\n"
        f"Stop reason: {stop}\n"
        f"Win reason: {win}\n"
        "Write at most 50 words, tying the description to the win reason. "
        "Quote these exact numbers. Do not invent extra facts or invert comparisons."
    )


def build_preference_portrait(
    upper_coord: list | np.ndarray,
    lower_coord: list | np.ndarray,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
) -> dict:
    """
    Partition dims by utility-range span (uncertainty) and center mass (importance hint).
    Larger span → more uncertain; larger center weight → more valued so far.
    """
    up = np.asarray(upper_coord, dtype=float).ravel()
    lo = np.asarray(lower_coord, dtype=float).ravel()
    labels = attr_labels or format_attr_labels(attr_names)
    dim = min(len(up), len(lo), len(attr_names), len(labels))
    if dim == 0:
        return {
            "valued": [],
            "uncertain": [],
            "less_influential": [],
            "next_focus": "The next question will prioritize pairs that separate remaining uncertain dimensions.",
            "summary": "Not enough information yet to characterize preferences.",
        }

    span = np.abs(up[:dim] - lo[:dim])
    center = (up[:dim] + lo[:dim]) / 2.0
    # Normalize for ranking
    span_n = span / (float(span.max()) + 1e-12)
    center_n = center / (float(np.sum(center)) + 1e-12)

    scored = []
    for i in range(dim):
        scored.append({
            "index": i,
            "name": attr_names[i],
            "label": labels[i],
            "span": float(span_n[i]),
            "center": float(center_n[i]),
        })

    by_center = sorted(scored, key=lambda x: x["center"], reverse=True)
    by_span = sorted(scored, key=lambda x: x["span"], reverse=True)

    valued = [x["label"] for x in by_center[: min(2, dim)]]
    uncertain = [x["label"] for x in by_span[: min(2, dim)]]
    # Less influential: low center and not already in valued
    less = [
        x["label"]
        for x in sorted(scored, key=lambda x: x["center"])
        if x["label"] not in valued
    ][: min(2, dim)]

    next_dims = list(dict.fromkeys(uncertain + valued))[:2]
    next_focus = (
        f"Therefore the next question will prioritize candidates that help separate preferences on {' / '.join(next_dims)}."
        if next_dims
        else "The next question will prioritize pairs that separate remaining uncertain dimensions."
    )
    summary = (
        f"you may value more: {(', '.join(valued) if valued else 'unclear')}; "
        f"higher uncertainty: {(', '.join(uncertain) if uncertain else 'low')}; "
        f"less influential: {(', '.join(less) if less else 'low')}."
    )
    return {
        "valued": valued,
        "uncertain": uncertain,
        "less_influential": less,
        "next_focus": next_focus,
        "summary": summary,
        "num_rounds_hint": None,
    }


def _pair_diff_summary(p1, p2, attr_names: list[str], attr_labels: list[str], top_k: int = 2) -> str:
    a = np.asarray(p1.coord, dtype=float).ravel()
    b = np.asarray(p2.coord, dtype=float).ravel()
    dim = min(len(a), len(b), len(attr_names), len(attr_labels))
    gaps = [(_rel_gap(float(a[i]), float(b[i])), i) for i in range(dim)]
    gaps.sort(reverse=True)
    parts = [attr_labels[i] for _, i in gaps[:top_k]]
    return " / ".join(parts) if parts else "multiple dims"


def q_values_from_brain(brain, state) -> np.ndarray:
    """Return Q-values for each action index (length = action_space_size)."""
    import torch
    device = brain.Q_eval.device
    obs = torch.FloatTensor(state).to(device)
    with torch.no_grad():
        out = brain.Q_eval.forward(obs)
    n = int(getattr(brain, "action_space_size", out.numel()))
    vec = out.detach().cpu().numpy().ravel()
    return vec[:n]


def build_candidate_questions(
    h_cand: list,
    q_values: np.ndarray,
    chosen_action: int,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
    pset_org=None,
    top_k: int = 3,
) -> dict:
    """Top-K candidate pairs by Q, with why_rank1 vs #2."""
    labels = attr_labels or format_attr_labels(attr_names)
    n = min(len(h_cand), len(q_values))
    order = sorted(range(n), key=lambda i: float(q_values[i]), reverse=True)
    items = []
    for rank, idx in enumerate(order[:top_k], start=1):
        h = h_cand[idx]
        p1, p2 = h.p1, h.p2
        if pset_org is not None:
            try:
                p1 = pset_org.points[h.p1.id]
                p2 = pset_org.points[h.p2.id]
            except Exception:
                pass
        items.append({
            "rank": rank,
            "action_index": idx,
            "selected": idx == chosen_action,
            "car_ids": [int(p1.id), int(p2.id)],
            "q_value": round(float(q_values[idx]), 4),
            "diff_summary": _pair_diff_summary(p1, p2, attr_names, labels),
            "label": f"Entity {p1.id} vs Entity {p2.id}",
        })

    why = "Top1 is selected because it has the highest Q-value."
    if len(items) >= 2:
        d1, d2 = items[0]["diff_summary"], items[1]["diff_summary"]
        why = (
            f"Top1 is selected for its higher Q-value "
            f"({items[0]['q_value']:.3f} > {items[1]['q_value']:.3f}) "
            f"and a clearer trade-off on {d1}"
            + (f"; relative to Top2 ({d2}) it better matches the current learning goal." if d1 != d2 else ".")
        )
    # Ensure selected flag reflects actual chosen even if not top by Q after override
    for it in items:
        it["selected"] = it["action_index"] == chosen_action
    if not any(it["selected"] for it in items) and 0 <= chosen_action < n:
        # Chosen not in top-k — prepend/replace last
        h = h_cand[chosen_action]
        p1, p2 = h.p1, h.p2
        if pset_org is not None:
            try:
                p1 = pset_org.points[h.p1.id]
                p2 = pset_org.points[h.p2.id]
            except Exception:
                pass
        items = items[: max(0, top_k - 1)]
        items.insert(0, {
            "rank": 1,
            "action_index": chosen_action,
            "selected": True,
            "car_ids": [int(p1.id), int(p2.id)],
            "q_value": round(float(q_values[chosen_action]), 4),
            "diff_summary": _pair_diff_summary(p1, p2, attr_names, labels),
            "label": f"Entity {p1.id} vs Entity {p2.id}",
        })
        for i, it in enumerate(items, start=1):
            it["rank"] = i

    return {
        "candidates": items,
        "why_rank1": why,
        "chosen_action": int(chosen_action),
    }


def build_final_credibility(
    *,
    result_point,
    competitors: list,
    attr_names: list[str],
    attr_labels: list[str] | None = None,
    epsilon: float,
    num_questions: int,
    candidate_pool_n: int,
    stop_reason_code: str,
    upper_coord,
    lower_coord,
    pset_org=None,
    higher_better: dict | None = None,
) -> dict:
    labels = attr_labels or format_attr_labels(attr_names)
    stop_map = {
        "epsilon_met": (
            f"The recommendation already satisfies the regret threshold ε = {epsilon}. "
            "No other candidate can significantly outperform it inside the remaining feasible preference range."
        ),
        "lemma6_terminal": (
            f"By the Lemma-6 termination condition, the preference polyhedron is small enough (ε = {epsilon}) "
            "to return an ε-approximate optimal result."
        ),
        "no_candidates": "No distinguishable candidate pairs remain; the system stops and returns the best entity under the preference center.",
        "all_pairs_asked": "All candidate pairs in this session were already asked; the system stops and returns the best entity under the preference center.",
        "max_questions": f"The interaction limit was reached; the system returns an approximate optimum under the preference center (ε = {epsilon}).",
        "unknown": f"Interaction ended (ε = {epsilon}).",
    }
    stop_reason = stop_map.get(stop_reason_code, stop_map["unknown"])

    def _car_payload(pt):
        org = pt
        if pset_org is not None:
            try:
                org = pset_org.points[pt.id]
            except Exception:
                org = pt
        return {
            "id": int(pt.id),
            "coord": [float(x) for x in np.asarray(org.coord, dtype=float).ravel().tolist()],
        }

    rec = _car_payload(result_point)
    comps = [_car_payload(c) for c in competitors if int(c.id) != int(result_point.id)][:2]

    win_bits = []
    if comps:
        expl = build_pair_explanation(
            rec["coord"],
            comps[0]["coord"],
            attr_names,
            labels,
            top_k=3,
            higher_better=higher_better,
        )
        win_bits = list(expl.get("car_a_advantages") or [])[:3]
    win_reason = (
        "; ".join(win_bits)
        if win_bits
        else "Under the current preference center, this entity has the highest overall utility."
    )

    portrait = build_preference_portrait(upper_coord, lower_coord, attr_names, labels)
    unc = portrait.get("uncertain") or []
    remaining = (
        f"Remaining uncertainty: slight uncertainty remains between {' vs '.join(unc[:2])}. "
        "This uncertainty does not change the final recommendation."
        if unc
        else "Remaining preference uncertainty is small and does not change the final recommendation."
    )

    return {
        "epsilon": float(epsilon),
        "num_questions": int(num_questions),
        "candidate_pool_n": int(candidate_pool_n),
        "stop_reason_code": stop_reason_code,
        "stop_reason": stop_reason,
        "recommended": rec,
        "competitors": comps,
        "win_reason": win_reason,
        "remaining_uncertainty": remaining,
        "interaction_summary": (
            f"You answered {num_questions} questions. "
            f"The system narrowed {candidate_pool_n} candidates down to 1 ε-approximate optimal result."
        ),
    }


def portrait_analysis_prompt(portrait: dict, attr_phrase: str, u_phrase: str, vertices_str: str) -> str:
    """LLM prompt constrained to the structured portrait."""
    valued = ", ".join(portrait.get("valued") or []) or "unclear"
    uncertain = ", ".join(portrait.get("uncertain") or []) or "few"
    less = ", ".join(portrait.get("less_influential") or []) or "few"
    return (
        f"Entities are described by attributes {attr_phrase}. "
        f"We learn the user's weight vector {u_phrase}.\n"
        f"Rule-based preference portrait so far:\n"
        f"- Likely more valued: {valued}\n"
        f"- Higher uncertainty: {uncertain}\n"
        f"- Less influential: {less}\n"
        f"{portrait.get('next_focus') or ''}\n"
        "These labels are preference-dimension names, not entity attribute values. "
        "Do not quote raw vertex coordinates as listing numbers.\n"
        "In at most 50 words, explain the user's trade-offs USING ONLY the dimensions named above, "
        "and state what the next question should try to distinguish. Do not invent other attributes."
    )
