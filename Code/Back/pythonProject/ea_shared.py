import itertools
import math
import random

import numpy as np

from structure.hyperplane import Hyperplane


def utility_range_bbox_stopped(dist, dim, epsilon):
    """
    Geometric stop used by AA (highRL): bbox diagonal of utility range vs epsilon * sqrt(dim) * 2.
    # EA (lowRL) uses Lemma 6 terminal-polyhedron stop per Technical Report Algorithm 2, not this bbox rule.
    """
    return float(dist) < float(epsilon) * math.sqrt(float(dim)) * 2.0


def unique_points_by_id(points):
    """Distinct database points by id (PR may list the same pT multiple times)."""
    seen = {}
    for p in points:
        if p.id not in seen:
            seen[p.id] = p
    return list(seen.values())


def ensure_min_pr_points(pr_points, pset, min_unique=2):
    """
    Demo fallback when PR has fewer than min_unique points after resampling.
    Not in the paper; avoids build_pairwise_candidates failing on a singleton list.
    """
    pr = unique_points_by_id(pr_points)
    if len(pr) >= min_unique:
        return pr
    used_ids = {p.id for p in pr}
    for q in pset.points:
        if q.id in used_ids:
            continue
        pr.append(q)
        used_ids.add(q.id)
        if len(pr) >= min_unique:
            break
    return pr


def model_basename_low(dataset_name, epsilon, trainning_epoch, action_space_size):
    return '_low_model_dim_' + dataset_name + '_' + str(epsilon) + '_' + str(trainning_epoch) + '_' + str(action_space_size) + '_' + '.mdl'


def model_basename_high(dataset_name, epsilon, trainning_epoch, action_space_size):
    return '_high_model_dim_' + dataset_name + '_' + str(epsilon) + '_' + str(trainning_epoch) + '_' + str(action_space_size) + '_' + '.mdl'


def build_pairwise_candidates(all_p, action_space_size):
    h_cand = []
    if len(all_p) * (len(all_p) - 1) < 2 * action_space_size:
        for p1, p2 in itertools.combinations(all_p, 2):
            h_cand.append(Hyperplane(p1=p1, p2=p2))
        while len(h_cand) < action_space_size:
            p1, p2 = random.sample(all_p, 2)
            h_cand.append(Hyperplane(p1=p1, p2=p2))
    else:
        selected_pairs = set()
        while len(h_cand) < action_space_size:
            p1, p2 = random.sample(all_p, 2)
            key = frozenset((p1.id, p2.id))
            if p1.id == p2.id or key in selected_pairs:
                continue
            selected_pairs.add(key)
            h_cand.append(Hyperplane(p1=p1, p2=p2))
    return h_cand


def pair_key(p1, p2):
    return frozenset((p1.id, p2.id))


def format_attr_labels(attrs):
    """Display labels for UI / LLM (e.g. mpg → MPG)."""
    special = {
        "mpg": "MPG",
        "enginesize": "EngineSize",
        "year": "Year",
        "price": "Price",
        "mileage": "Mileage",
        "tax": "Tax",
        "economy_score": "Economy",
        "condition_score": "Condition",
        "comfort_score": "Comfort",
        "maintenance_score": "Maintenance",
        "family_score": "Family",
        "sportiness_score": "Sportiness",
        "tech_score": "Technology",
        "appearance_score": "Appearance",
        "safety_score": "Safety",
        "reliability_score": "Reliability",
    }
    labels = []
    for a in attrs or []:
        key = str(a).strip()
        low = key.lower()
        if low in special:
            labels.append(special[low])
        elif key.endswith("_score"):
            base = key[: -len("_score")]
            labels.append(base[0].upper() + base[1:] if base else key)
        elif key:
            labels.append(key[0].upper() + key[1:])
        else:
            labels.append(key)
    return labels


def attr_prompt_phrase(attrs):
    """'Year, Price, Mileage, Tax, and MPG' for LLM prompts."""
    labels = format_attr_labels(attrs)
    if not labels:
        return "the selected attributes"
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def u_index_phrase(dim):
    """u = (u[0], …, u[dim-1])"""
    return "u = (" + ", ".join(f"u[{i}]" for i in range(dim)) + ")"


def select_action_avoiding_asked(brain, state_base, h_cand, asked_pairs, action_space_size):
    """
    Build NN state from candidates, pick an action whose pair was not asked this session.
    Returns (action_index into returned h_list, h_list of length action_space_size).
    """
    fresh = [h for h in h_cand if pair_key(h.p1, h.p2) not in asked_pairs]
    pool = fresh if fresh else list(h_cand)
    h_list = list(pool)
    while len(h_list) < action_space_size:
        h_list.append(h_list[0])
    h_list = h_list[:action_space_size]

    state = state_base
    for h in h_list:
        state = np.concatenate((state, h.norm))
    action = int(brain.chooseAction(state))
    if action < 0 or action >= len(h_list):
        action = 0
    if pair_key(h_list[action].p1, h_list[action].p2) in asked_pairs:
        for i, h in enumerate(h_list):
            if pair_key(h.p1, h.p2) not in asked_pairs:
                return i, h_list
    return action, h_list
