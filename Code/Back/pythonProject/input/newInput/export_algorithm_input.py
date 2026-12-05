"""
Export algorithm norm/org (+ config.json) from brand raw entity pool.

Pipeline:
  {prefix}_entity_pool_raw.csv
    → select attrs
    → higher-better map → subspace skyline
    → [near_skyline] top up candidate pool to pool_target by dominated margin
    → sample n by seed
    → (0,1] normalize → algorithm_input/<config_id>/

Example:
  python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax
  python export_algorithm_input.py --n 100 --pool-mode near_skyline --pool-multiplier 2.5
  python export_algorithm_input.py --n 200 --pool-mode near_skyline --pool-target 500
  python export_algorithm_input.py --n 100 --pool-mode strict
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POOL = HERE / "ukaudi_entity_pool_raw.csv"
OUT_ROOT = HERE / "algorithm_input"
INPUT_REL_PREFIX = "newInput"

EPS = 1e-6
DEFAULT_POOL_MODE = "near_skyline"
DEFAULT_POOL_MULTIPLIER = 2.5
DEFAULT_POOL_MIN_EXTRA = 50
SAMPLING_POLICY = "preserve_skyline_then_sample_near_v1"


def compact_config_id(config_id: str) -> str:
    """Keep long configuration IDs within the path budget for data and checkpoints."""
    if len(config_id.encode("utf-8")) <= 100:
        return config_id
    digest = hashlib.sha256(config_id.encode("utf-8")).hexdigest()[:24]
    return f"{config_id.split('_attrs-', 1)[0][:35]}_cfg-{digest}"


HIGHER_BETTER = {
    "year": True,
    "price": False,
    "mileage": False,
    "tax": False,
    "mpg": True,
    "engineSize": True,
    # text-enhanced scores (higher = better preference direction)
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

# Text-enhanced scores: prior fallback + confidence weighting (not neutral 0.5).
# adjusted = c * extracted + (1 - c) * prior; unmentioned => c=0 => prior.
TEXT_SCORE_MISSING_POLICY = "prior_fallback_confidence_weighted"
STRUCTURED_REQUIRED = {"year", "price", "mileage", "tax", "mpg", "engineSize"}


def is_text_score_attr(name: str) -> bool:
    return str(name).endswith("_score")


def confidence_col_name(score_attr: str) -> str:
    if str(score_attr).endswith("_score"):
        return score_attr[: -len("_score")] + "_confidence"
    return f"{score_attr}_confidence"


def normalize_filter_values(filter_values: dict | None) -> dict[str, list[str]]:
    """attr -> sorted unique string values. Empty lists are dropped."""
    if not isinstance(filter_values, dict):
        return {}
    out: dict[str, list[str]] = {}
    for raw_k, raw_v in filter_values.items():
        key = str(raw_k or "").strip()
        if not key:
            continue
        if isinstance(raw_v, str):
            vals = [raw_v]
        else:
            vals = list(raw_v or [])
        cleaned = []
        seen = set()
        for v in vals:
            s = str(v).strip()
            if not s or s.lower() in ("nan", "none"):
                continue
            if s not in seen:
                seen.add(s)
                cleaned.append(s)
        if cleaned:
            out[key] = sorted(cleaned)
    return out


def nominal_filter_suffix(filter_values: dict | None) -> str:
    payload = normalize_filter_values(filter_values)
    if not payload:
        return ""
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return "_nf" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:8]


def apply_nominal_filters(
    df: pd.DataFrame, filter_values: dict | None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep rows whose nominal columns match the selected values. Before skyline."""
    payload = normalize_filter_values(filter_values)
    meta: dict[str, Any] = {
        "applied": bool(payload),
        "before": int(len(df)),
        "after": int(len(df)),
        "filters": [],
    }
    if not payload:
        return df, meta
    out = df
    details = []
    for attr, allowed in payload.items():
        if attr not in out.columns:
            details.append({"attr": attr, "error": "column_missing", "kept": 0})
            out = out.iloc[0:0].copy()
            continue
        series = out[attr].map(lambda x: "" if pd.isna(x) else str(x).strip())
        mask = series.isin(set(allowed))
        kept = int(mask.sum())
        details.append({"attr": attr, "allowed_n": len(allowed), "kept": kept})
        out = out.loc[mask].reset_index(drop=True)
    meta["after"] = int(len(out))
    meta["filters"] = details
    return out, meta


def apply_text_score_prior_fallback(df: pd.DataFrame, attrs: list[str]) -> tuple[pd.DataFrame, dict]:
    """
    For each selected text *_score attribute:
      prior = median(score | observed)
      c = extraction confidence when observed, else 0
      adjusted = c * extracted + (1 - c) * prior
    Writes adjusted values back into the score column used for skyline/export.
    Also adds {attr}_observed (0/1) and keeps confidence for meta/entities.
    observed / confidence do NOT enter the utility attribute list.
    """
    out = df.copy()
    policy: dict[str, Any] = {}
    for a in attrs:
        if not is_text_score_attr(a):
            continue
        if a not in out.columns:
            raise ValueError(f"Attribute '{a}' not in pool columns")
        series = pd.to_numeric(out[a], errors="coerce")
        observed = series.notna()
        n_obs = int(observed.sum())
        n_miss = int((~observed).sum())
        if n_obs == 0:
            prior = 0.5
            prior_source = "fallback_0.5_no_observations"
        else:
            prior = float(np.median(series[observed].to_numpy(dtype=float)))
            prior_source = "median_observed"

        conf_col = confidence_col_name(a)
        if conf_col in out.columns:
            conf = pd.to_numeric(out[conf_col], errors="coerce")
        else:
            conf = pd.Series(np.nan, index=out.index, dtype=float)
        # Observed without confidence => treat as full-trust extraction (c=1)
        c = conf.where(observed, other=0.0)
        c = c.fillna(1.0).clip(0.0, 1.0)
        c = c.where(observed, other=0.0)

        extracted = series.fillna(prior)
        adjusted = c * extracted + (1.0 - c) * prior
        out[a] = adjusted.astype(float)
        base = a[: -len("_score")] if a.endswith("_score") else a
        obs_col = f"{base}_observed"
        out[obs_col] = observed.astype(int)
        if conf_col not in out.columns:
            out[conf_col] = np.where(observed, c, np.nan)

        obs_vals = series[observed].to_numpy(dtype=float) if n_obs else np.array([], dtype=float)
        adj_vals = adjusted.to_numpy(dtype=float)
        score_distribution = {
            "observed": {
                "n": n_obs,
                "min": round(float(np.min(obs_vals)), 6) if n_obs else None,
                "p25": round(float(np.percentile(obs_vals, 25)), 6) if n_obs else None,
                "median": round(float(np.median(obs_vals)), 6) if n_obs else None,
                "p75": round(float(np.percentile(obs_vals, 75)), 6) if n_obs else None,
                "max": round(float(np.max(obs_vals)), 6) if n_obs else None,
                "mean": round(float(np.mean(obs_vals)), 6) if n_obs else None,
            },
            "adjusted_all": {
                "n": int(len(adj_vals)),
                "min": round(float(np.min(adj_vals)), 6) if len(adj_vals) else None,
                "median": round(float(np.median(adj_vals)), 6) if len(adj_vals) else None,
                "mean": round(float(np.mean(adj_vals)), 6) if len(adj_vals) else None,
                "max": round(float(np.max(adj_vals)), 6) if len(adj_vals) else None,
                "n_at_prior": int(np.sum(np.isclose(adj_vals, prior, atol=1e-9))),
            },
        }

        policy[a] = {
            "missing_policy": TEXT_SCORE_MISSING_POLICY,
            "formula": "adjusted = c * extracted + (1 - c) * prior; unmentioned => c=0 => prior",
            "prior_value": round(prior, 6),
            "prior_source": prior_source,
            "prior_n": n_obs,
            "observed_count": n_obs,
            "missing_count": n_miss,
            "coverage": round(n_obs / len(out), 6) if len(out) else 0.0,
            "confidence_column": conf_col if conf_col in df.columns else None,
            "observed_column": obs_col,
            "score_distribution": score_distribution,
            "note": (
                "Unmentioned entities fall back to the attribute prior (median of observed). "
                "This is a baseline, not a claim that the car is average on the true latent attribute."
            ),
        }
    return out, policy


def normalize_column(raw: np.ndarray, higher_better: bool) -> np.ndarray:
    lo = float(np.min(raw))
    hi = float(np.max(raw))
    if hi - lo < EPS:
        return np.ones_like(raw, dtype=float)
    if higher_better:
        scored = (raw - lo) / (hi - lo)
    else:
        scored = (hi - raw) / (hi - lo)
    return scored * (1.0 - EPS) + EPS


def to_higher_better_matrix(df: pd.DataFrame, attrs: list[str]) -> np.ndarray:
    cols = []
    for a in attrs:
        raw = df[a].to_numpy(dtype=float)
        cols.append(raw if HIGHER_BETTER.get(a, True) else -raw)
    return np.column_stack(cols)


def skyline_indices(scores: np.ndarray) -> np.ndarray:
    """Pareto skyline: keep i if no j dominates i (all >= and one >)."""
    n = scores.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        si = scores[i]
        others = keep.copy()
        others[i] = False
        if not np.any(others):
            continue
        idx = np.flatnonzero(others)
        block = scores[idx]
        dominated = np.all(block >= si - 1e-12, axis=1) & np.any(block > si + 1e-12, axis=1)
        if np.any(dominated):
            keep[i] = False
            continue
        keep[idx[np.all(si >= block - 1e-12, axis=1) & np.any(si > block + 1e-12, axis=1)]] = False
    return np.flatnonzero(keep)


def unit_scale_scores(scores: np.ndarray) -> np.ndarray:
    """Per-dimension min-max to [0,1] for comparable dominated margins."""
    out = np.empty_like(scores, dtype=float)
    for j in range(scores.shape[1]):
        col = scores[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi - lo < 1e-12:
            out[:, j] = 0.0
        else:
            out[:, j] = (col - lo) / (hi - lo)
    return out


def dominated_margins(scores_unit: np.ndarray, sky_idx: np.ndarray) -> np.ndarray:
    """
    For each point i: min over dominators q of min_d (q_d - p_d).
    Skyline / undominated points get +inf (never selected as near).
    """
    n = scores_unit.shape[0]
    margins = np.full(n, np.inf, dtype=float)
    sky_set = set(int(i) for i in sky_idx)
    # Prefer dominators from full set (any point that strictly dominates)
    for i in range(n):
        if i in sky_set:
            continue
        pi = scores_unit[i]
        # q dominates p: all >= and one >
        ge = scores_unit >= pi - 1e-12
        gt = scores_unit > pi + 1e-12
        dom_mask = np.all(ge, axis=1) & np.any(gt, axis=1)
        dom_mask[i] = False
        if not np.any(dom_mask):
            continue
        diffs = scores_unit[dom_mask] - pi  # (>=0 on all dims for true dominators)
        # weakest edge of each dominator, then best (smallest) among dominators
        weak = diffs.min(axis=1)
        margins[i] = float(weak.min())
    return margins


def resolve_pool_target(
    n: int,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
) -> int:
    if pool_target is not None:
        return int(pool_target)
    return max(int(n * pool_multiplier), n + int(pool_min_extra))


def make_config_id(
    seed: int,
    n: int,
    attrs: list[str],
    prefix: str = "ukaudi",
    pool_mode: str = DEFAULT_POOL_MODE,
    pool_target: int | None = None,
    filter_values: dict | None = None,
) -> str:
    """
    ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax
    ukaudi_s42_n100_strict_attrs-year-price-mileage-tax
    """
    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    if mode in ("near", "near_skyline"):
        if pool_target is None:
            raise ValueError("pool_target required for near_skyline config_id")
        mid = f"pool{int(pool_target)}_near"
    elif mode in ("strict", "skyline", "strict_skyline"):
        mid = "strict"
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")
    return (
        f"{prefix}_s{seed}_n{n}_{mid}_attrs-{'-'.join(attrs)}"
        + nominal_filter_suffix(filter_values)
    )

def build_candidate_pool(
    df: pd.DataFrame,
    scores: np.ndarray,
    sky_idx: np.ndarray,
    pool_mode: str,
    pool_target: int,
) -> tuple[pd.DataFrame, dict]:
    """
    Keep all skyline points; optionally top up with near-skyline by dominated margin.
    Returns (candidate_df, meta_dict).
    """
    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    sky_n = int(len(sky_idx))
    sky_df = df.iloc[sky_idx].copy()

    meta = {
        "pool_mode": "near_skyline" if mode in ("near", "near_skyline") else "strict",
        "pool_target": int(pool_target),
        "skyline_rows": sky_n,
        "near_rows": 0,
        "candidate_pool_rows": sky_n,
        "near_selection_rule": None,
        "pool_warning": None,
    }

    if mode in ("strict", "skyline", "strict_skyline"):
        meta["pool_mode"] = "strict"
        return sky_df.reset_index(drop=True), meta

    # near_skyline
    meta["pool_mode"] = "near_skyline"
    meta["near_selection_rule"] = "dominated_margin_ascending"
    near_needed = max(0, int(pool_target) - sky_n)
    if near_needed == 0:
        # skyline already >= target: use skyline only (may be larger than pool_target)
        cand = sky_df.reset_index(drop=True)
        meta["candidate_pool_rows"] = len(cand)
        if sky_n > pool_target:
            meta["pool_warning"] = "skyline_larger_than_pool_target_no_near_added"
        return cand, meta

    scores_unit = unit_scale_scores(scores)
    margins = dominated_margins(scores_unit, sky_idx)
    non_sky = np.array([i for i in range(len(df)) if i not in set(int(x) for x in sky_idx)], dtype=int)
    if len(non_sky) == 0:
        cand = sky_df.reset_index(drop=True)
        meta["candidate_pool_rows"] = len(cand)
        meta["pool_warning"] = "near_skyline_pool_smaller_than_target"
        return cand, meta

    # finite margins only; ascending = closest to frontier first
    order = non_sky[np.argsort(margins[non_sky], kind="mergesort")]
    finite = order[np.isfinite(margins[order])]
    pick_near = finite[:near_needed]
    near_df = df.iloc[pick_near].copy()
    cand = pd.concat([sky_df, near_df], axis=0).reset_index(drop=True)
    meta["near_rows"] = int(len(pick_near))
    meta["candidate_pool_rows"] = int(len(cand))
    if len(cand) < pool_target:
        meta["pool_warning"] = "near_skyline_pool_smaller_than_target"
    return cand, meta


def estimate_candidate_pool(
    n: int,
    attrs: list[str],
    pool_path=None,
    pool_mode: str = DEFAULT_POOL_MODE,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
    filter_values: dict | None = None,
) -> dict[str, Any]:
    """
    Dry-run sizes for Training UI: pool rows → nominal filter → required dropna →
    Does not write algorithm_input.
    """
    pool = Path(pool_path) if pool_path is not None else POOL
    if not pool.is_file():
        raise FileNotFoundError(f"Missing pool: {pool}")

    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    if mode in ("near", "near_skyline"):
        mode = "near_skyline"
    elif mode in ("strict", "skyline", "strict_skyline"):
        mode = "strict"
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")

    n = int(n)
    resolved_target = resolve_pool_target(n, pool_target, pool_multiplier, pool_min_extra)
    df = pd.read_csv(pool)
    pool_rows = int(len(df))
    df, nf_meta = apply_nominal_filters(df, filter_values)
    after_nominal = int(len(df))
    if after_nominal == 0:
        return {
            "ok": True,
            "pool_file": str(pool.name),
            "pool_rows": pool_rows,
            "after_nominal_filter": 0,
            "nominal_filter": nf_meta,
            "after_required_field_filtering": 0,
            "after_prior_fallback_complete": 0,
            "strict_skyline_size": 0,
            "near_skyline_candidate_pool": 0,
            "near_skyline_target": resolved_target,
            "near_rows_added": 0,
            "pool_mode": mode,
            "active_candidate_pool": 0,
            "training_sample_size": n,
            "sample_valid": False,
            "status": "invalid",
            "message": "Nominal filter kept 0 entities. Pick more category values.",
            "attributes": list(attrs),
        }
    for a in attrs:
        if a not in df.columns:
            raise ValueError(f"Attribute '{a}' not in pool columns")
        df[a] = pd.to_numeric(df[a], errors="coerce")

    required = [a for a in attrs if a in STRUCTURED_REQUIRED or not is_text_score_attr(a)]
    if required:
        df = df.dropna(subset=required).reset_index(drop=True)
    after_required = int(len(df))
    df, _policy = apply_text_score_prior_fallback(df, attrs)
    df = df.dropna(subset=attrs).reset_index(drop=True)
    after_complete = int(len(df))

    scores = to_higher_better_matrix(df, attrs)
    sky_idx = skyline_indices(scores)
    sky_n = int(len(sky_idx))

    strict_cand, _ = build_candidate_pool(df, scores, sky_idx, "strict", resolved_target)
    near_cand, near_meta = build_candidate_pool(
        df, scores, sky_idx, "near_skyline", resolved_target
    )
    strict_n = int(len(strict_cand))
    near_n = int(len(near_cand))
    active_n = near_n if mode == "near_skyline" else strict_n
    valid = active_n >= n

    return {
        "ok": True,
        "pool_file": str(pool.name),
        "pool_rows": pool_rows,
        "after_nominal_filter": after_nominal,
        "nominal_filter": nf_meta,
        "after_required_field_filtering": after_required,
        "after_prior_fallback_complete": after_complete,
        "strict_skyline_size": strict_n,
        "near_skyline_candidate_pool": near_n,
        "near_skyline_target": resolved_target,
        "near_rows_added": int(near_meta.get("near_rows") or 0),
        "pool_mode": mode,
        "active_candidate_pool": active_n,
        "training_sample_size": n,
        "sample_valid": valid,
        "status": "valid" if valid else "invalid",
        "message": (
            None
            if valid
            else (
                f"Not enough candidates ({active_n}) to sample n={n}. "
                "Reduce the training sample size, switch to near-skyline, or change supplement attributes."
            )
        ),
        "attributes": list(attrs),
    }


def export(
    seed: int,
    n: int,
    attrs: list[str],
    prefix: str = "ukaudi",
    pool_path=None,
    pool_mode: str = DEFAULT_POOL_MODE,
    pool_target: int | None = None,
    pool_multiplier: float = DEFAULT_POOL_MULTIPLIER,
    pool_min_extra: int = DEFAULT_POOL_MIN_EXTRA,
    recommend_meta: dict | None = None,
    filter_values: dict | None = None,
    pool_suffix: str = "",
) -> Path:
    pool = Path(pool_path) if pool_path is not None else POOL
    if not pool.is_file():
        raise FileNotFoundError(
            f"Missing pool: {pool}. Run: python build_entity_pool.py --brand audi"
        )

    mode = (pool_mode or DEFAULT_POOL_MODE).strip().lower()
    if mode in ("near", "near_skyline"):
        mode = "near_skyline"
    elif mode in ("strict", "skyline", "strict_skyline"):
        mode = "strict"
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")

    resolved_target = resolve_pool_target(n, pool_target, pool_multiplier, pool_min_extra)

    df = pd.read_csv(pool)
    df, nf_meta = apply_nominal_filters(df, filter_values)
    if nf_meta.get("applied"):
        print(
            f"Nominal filter: {nf_meta['before']} → {nf_meta['after']} rows "
            f"({nf_meta.get('filters')})"
        )
    if len(df) == 0:
        raise ValueError(
            "Nominal filter removed every entity. Pick fewer/broader category values."
        )
    for a in attrs:
        if a not in df.columns:
            raise ValueError(f"Attribute '{a}' not in pool columns: {list(df.columns)}")
        df[a] = pd.to_numeric(df[a], errors="coerce")

    # Structured attrs must be present; text scores use prior fallback + confidence weighting
    required = [a for a in attrs if a in STRUCTURED_REQUIRED or not is_text_score_attr(a)]
    if required:
        df = df.dropna(subset=required).reset_index(drop=True)
    df, text_missing_policy = apply_text_score_prior_fallback(df, attrs)
    # After prior fallback, all selected attrs are numeric-complete
    df = df.dropna(subset=attrs).reset_index(drop=True)
    raw_n = len(df)

    scores = to_higher_better_matrix(df, attrs)
    sky_idx = skyline_indices(scores)
    sky_n = len(sky_idx)
    print(f"Subspace skyline on {attrs}: {raw_n} → {sky_n} points")

    cand, pool_meta = build_candidate_pool(df, scores, sky_idx, mode, resolved_target)
    cand_n = len(cand)
    print(
        f"Candidate pool ({pool_meta['pool_mode']}): skyline={sky_n} "
        f"+ near={pool_meta['near_rows']} → {cand_n} "
        f"(target={resolved_target})"
        + (f" WARNING={pool_meta['pool_warning']}" if pool_meta.get("pool_warning") else "")
    )

    if cand_n < n:
        raise ValueError(
            f"Not enough candidates: need n={n}, but candidate_pool has {cand_n} "
            f"(pool_mode={mode}, pool_target={resolved_target}, skyline={sky_n}). "
            "Reduce n or enlarge the raw pool / attributes."
        )

    rng = np.random.default_rng(seed)
    if mode == "near_skyline" and sky_n < n:
        # build_candidate_pool places all strict skyline rows first.
        near_pick = rng.choice(np.arange(sky_n, cand_n), size=n - sky_n, replace=False)
        pick = np.concatenate((np.arange(sky_n), near_pick))
    else:
        # When the skyline meets the sample budget, sample only its rows.
        pick = rng.choice(sky_n, size=n, replace=False)
    pick.sort()
    sample = cand.iloc[pick].copy().reset_index(drop=True)

    config_id = make_config_id(
        seed,
        n,
        attrs,
        prefix=prefix,
        pool_mode=mode,
        pool_target=resolved_target if mode == "near_skyline" else None,
        filter_values=filter_values,
    )
    config_id += pool_suffix
    if mode == "near_skyline":
        config_id += "_sp1"
    config_id = compact_config_id(config_id)
    out_dir = OUT_ROOT / config_id
    out_dir.mkdir(parents=True, exist_ok=True)

    org = sample[attrs].to_numpy(dtype=float)
    norm = np.column_stack(
        [normalize_column(org[:, i], HIGHER_BETTER.get(attrs[i], True)) for i in range(len(attrs))]
    )

    org_path = out_dir / "org.txt"
    with org_path.open("w", encoding="utf-8") as f:
        f.write(f"{n}\t{len(attrs)}\n")
        for row in org:
            parts = []
            for j, a in enumerate(attrs):
                v = row[j]
                if a in ("year", "price", "mileage", "tax") and abs(v - round(v)) < 1e-6:
                    parts.append(str(int(round(v))))
                elif a in ("mpg", "engineSize") or str(a).endswith("_score"):
                    parts.append(f"{v:.4g}")
                else:
                    parts.append(str(v))
            f.write("\t".join(parts) + "\n")

    norm_path = out_dir / "norm.txt"
    with norm_path.open("w", encoding="utf-8") as f:
        f.write(f"{n} {len(attrs)}\n")
        for row in norm:
            f.write("\t".join(f"{v:.6f}" for v in row) + "\n")

    sample_path = out_dir / "entities.csv"
    sample.to_csv(sample_path, index=False)

    try:
        pool_rel = str(pool.resolve().relative_to((HERE.parent).resolve())).replace("\\", "/")
    except ValueError:
        pool_rel = f"{INPUT_REL_PREFIX}/{pool.name}"

    norm_rel = f"{INPUT_REL_PREFIX}/algorithm_input/{config_id}/norm.txt"
    org_rel = f"{INPUT_REL_PREFIX}/algorithm_input/{config_id}/org.txt"

    core_attrs = [a for a in attrs if a in ("year", "price", "mileage", "tax")]
    extras = [a for a in attrs if a not in core_attrs]

    config = {
        "config_id": config_id,
        "dataset_id": prefix,
        "pool_type": "closed_world_batch" if "n1000" in pool.name else None,
        "enhanced_pool_size": 1000 if "n1000" in pool.name else None,
        "seed": seed,
        "n": n,
        "sample_size": n,
        "sampling_policy": SAMPLING_POLICY if mode == "near_skyline" else "skyline_random",
        "attributes": attrs,
        "selected_attributes": attrs,
        "core_attributes": core_attrs,
        "selected_supplementary_attributes": extras,
        "dim": len(attrs),
        "higher_better": {a: HIGHER_BETTER.get(a, True) for a in attrs},
        "pool_mode": pool_meta["pool_mode"],
        "pool_target": resolved_target,
        "pool_multiplier": float(pool_multiplier) if pool_target is None else None,
        "pool_min_extra": int(pool_min_extra) if pool_target is None else None,
        "skyline_rows": pool_meta["skyline_rows"],
        "near_rows": pool_meta["near_rows"],
        "candidate_pool_rows": pool_meta["candidate_pool_rows"],
        "near_selection_rule": pool_meta["near_selection_rule"],
        "pool_warning": pool_meta["pool_warning"],
        "nominal_filter": nf_meta,
        "filter_values": normalize_filter_values(filter_values),
        "skyline": {
            "space": "selected_attributes",
            "pool_rows_before_nominal_filter": nf_meta.get("before"),
            "skyline_rows": sky_n,
            "near_rows": pool_meta["near_rows"],
            "candidate_pool_rows": pool_meta["candidate_pool_rows"],
            "sampled": n,
            "pool_mode": pool_meta["pool_mode"],
            "pool_target": resolved_target,
        },
        "normalization": {
            "target_range": "(0, 1]",
            "eps": EPS,
            "rule": "higher: (x-min)/(max-min); lower: (max-x)/(max-min); then *(1-eps)+eps",
            "applied_after": "candidate_pool_then_sample",
        },
        "missing_policy": {
            "structured": "drop_rows_with_na",
            "text_scores": TEXT_SCORE_MISSING_POLICY,
            "formula": "adjusted = c * extracted + (1 - c) * prior; unmentioned => c=0 => prior",
            "prior": "median of observed scores for that attribute",
            "observed_and_confidence_in_utility": False,
            "text_attributes": text_missing_policy,
        },
        "pool_file": pool_rel if pool_rel.startswith("newInput") else f"{INPUT_REL_PREFIX}/{pool.name}",
        "norm_file": norm_rel,
        "org_file": org_rel,
        "entities_file": f"{INPUT_REL_PREFIX}/algorithm_input/{config_id}/entities.csv",
        "sample_entity_ids": sample["entity_id"].astype(int).tolist() if "entity_id" in sample.columns else [],
        "sample_source_rows": sample["source_row"].astype(int).tolist() if "source_row" in sample.columns else [],
    }
    if recommend_meta:
        config["attribute_recommendation"] = recommend_meta

    cfg_path = out_dir / "config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    (out_dir / "meta.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    latest = OUT_ROOT / "latest_config_id.txt"
    latest.write_text(config_id + "\n", encoding="utf-8")

    print(f"Exported config_id={config_id}")
    print(
        f"  dim={len(attrs)} attrs={attrs} "
        f"skyline={sky_n} near={pool_meta['near_rows']} cand={cand_n} → sample={n}"
    )
    print(f"  {cfg_path}")
    return cfg_path


def main() -> None:
    p = argparse.ArgumentParser(description="Export algorithm input with strict/near-skyline candidate pool")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=100, help="Final sample size into the algorithm")
    p.add_argument("--attrs", type=str, default="year,price,mileage,tax")
    p.add_argument("--prefix", type=str, default="ukaudi")
    p.add_argument("--pool", type=str, default=None, help="Path to raw entity pool CSV")
    p.add_argument(
        "--pool-mode",
        type=str,
        default=DEFAULT_POOL_MODE,
        choices=["near_skyline", "near", "strict", "strict_skyline"],
        help="near_skyline (default) or strict skyline only",
    )
    p.add_argument(
        "--pool-target",
        type=int,
        default=None,
        help="Candidate pool size C; if omitted, max(int(n*multiplier), n+min_extra)",
    )
    p.add_argument("--pool-multiplier", type=float, default=DEFAULT_POOL_MULTIPLIER)
    p.add_argument("--pool-min-extra", type=int, default=DEFAULT_POOL_MIN_EXTRA)
    args = p.parse_args()
    attrs = [a.strip() for a in args.attrs.split(",") if a.strip()]
    pool = Path(args.pool) if args.pool else None
    if pool is not None and not pool.is_absolute():
        pool = HERE / pool
    export(
        args.seed,
        args.n,
        attrs,
        prefix=args.prefix,
        pool_path=pool,
        pool_mode=args.pool_mode,
        pool_target=args.pool_target,
        pool_multiplier=args.pool_multiplier,
        pool_min_extra=args.pool_min_extra,
    )


if __name__ == "__main__":
    main()
