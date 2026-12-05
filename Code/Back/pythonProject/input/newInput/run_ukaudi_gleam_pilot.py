"""
Run GLEAM-style matching on a prepared UK Audi pilot folder (DashScope or OpenAI).

Expects pilot dir from prepare_uk_audi_pilot.py:
  structured.csv, right.txt, topk_neighbors.txt, ground_truth.csv

Reports:
  - raw pair-level P/R/F1
  - confidence-filtered pairs (default conf >= 0.75)
  - top1-constrained (one best match per left)

Usage (in WSL gleam env):
  source ~/.gleam_env
  python run_ukaudi_gleam_pilot.py --pilot .../gleam_pilot/pilot_n100_s42
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow importing GLEAM utils from ~/code/GLEAM
GLEAM_ROOT = Path(os.environ.get("GLEAM_ROOT", Path.home() / "code" / "GLEAM"))
sys.path.insert(0, str(GLEAM_ROOT))

import pandas as pd  # noqa: E402
from openai import OpenAI, OpenAIError  # noqa: E402

import utils as U  # noqa: E402
from utils import (  # noqa: E402
    OpenAIClientManager,
    extract_json_dict,
    load_file_exclude_attributes,
    process_multiple_rows_parallel,
    process_sample_files,
    read_topk_neighbors,
    save_debug_results_final,
)
from jinja2 import Template  # noqa: E402

STRICT_VEHICLE_GUIDE = """
You are a used-vehicle entity resolution model. Decide whether a candidate TEXT
description refers to the SAME individual listing / vehicle as the structured record.

## Same listing ≠ same model
- same_entity / same_listing: evidence supports the identical vehicle listing.
- same_model_only: model (and maybe year) agree, but mileage/price/engine/fuel/transmission
  clues are missing, conflicting, or leave several near-duplicates equally plausible.
- Do NOT treat "same model family" or "similar year" alone as a match.

## Decision policy (is_match + confidence)
1. Prefer agreement on model, year, fuelType, transmission, engineSize when present.
2. Clear conflict on model / fuelType / transmission / year (beyond ±1) → is_match=false.
3. same_model_only / weak numeric clues / several near-duplicates → you MAY still pick the
   single best candidate as is_match=true, but keep confidence LOW (well below 0.75).
   Do NOT force is_match=false solely because clues are incomplete (that hurts coverage).
4. strong_match: enough agreeing disambiguating clues → is_match=true with higher confidence.
5. Prefer at most ONE true match among candidates. If uncertain, keep the single best and
   mark others false with lower confidence.
6. Always return confidence in [0,1]. Use confidence >= 0.75 only for clear strong matches.

## Output completeness (required)
You MUST return exactly one JSON object for EVERY candidate_id in the input list.
Do not omit any candidate. Missing candidates will be treated as non-matches.
""".strip()

COMPLETE_BATCH_TEMPLATE = Template(
    """Select matches among the following candidates for the given entity record.
Return a JSON array with EXACTLY one object for each candidate index below.

Given entity record (named structured fields; may include structured_verbalization):
{{ anchor }}

Candidate records:{% for candidate in candidates %}
[{{ loop.index }}] {{ candidate }}{% endfor %}

Return ONLY JSON:
[{"candidate_id": N, "reason": "brief", "is_match": boolean, "confidence": 0.0, "primary_specific": true, "primary_match": true}, ...]

Rules:
- Include every candidate_id from 1 to {{ candidates|length }} exactly once.
- is_match=true only for the same vehicle listing (not merely same model).
- If only same-model evidence, prefer low confidence rather than forcing false.
- Prefer at most one true match.
- confidence in [0,1]; >=0.75 only for strong matches.
- Use structured_verbalization as a human-readable summary of the structured record;
  it does not replace the named fields.
"""
)

SCHEMA_BATCH_TEMPLATE_SRC = """Select matches among the following candidates for the given entity record.
Return a JSON array with EXACTLY one object for each candidate index below.

Given entity record (named structured fields; may include structured_verbalization):
{{ anchor }}

Candidate records:{% for candidate in candidates %}
[{{ loop.index }}] {{ candidate }}{% endfor %}

Return ONLY JSON:
[{"candidate_id": N, "reason": "brief", "is_match": boolean, "confidence": 0.0, "primary_specific": true, "primary_match": true}, ...]

Rules:
- Include every candidate_id from 1 to {{ candidates|length }} exactly once.
- is_match=true only for the same individual ENTITY_NOUN (not merely a similar one).
- If only broad agreement, prefer low confidence rather than forcing false.
- Prefer at most one true match.
- confidence in [0,1]; >=0.75 only for strong matches.
- Use structured_verbalization as a human-readable summary of the structured record;
  it does not replace the named fields.
"""


def _schema_template(profile: dict) -> Template:
    noun = re.sub(r"[{}%]", "", str(profile.get("entity_noun") or "entity"))
    return Template(SCHEMA_BATCH_TEMPLATE_SRC.replace("ENTITY_NOUN", noun))


def _load_matching_profile(pilot_dir: Path) -> dict | None:
    p = pilot_dir / "matching_profile.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _client_kwargs(api_key: str, base_url: str | None):
    kw = {"api_key": api_key, "timeout": 90.0}
    if base_url:
        kw["base_url"] = base_url
    return kw


def _complete_extract_json(
    extract_json: dict | None, n_candidates: int
) -> dict[int, dict]:
    """Ensure every candidate_id 1..n has a detail dict (fill omissions)."""
    out: dict[int, dict] = {}
    if extract_json:
        for k, v in extract_json.items():
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            if not isinstance(v, dict):
                continue
            row = dict(v)
            row["candidate_id"] = cid
            row.setdefault("is_match", False)
            if row.get("confidence") is None:
                row["confidence"] = 0.0
                row.setdefault("reason", "missing confidence; defaulted")
            out[cid] = row
    for cid in range(1, n_candidates + 1):
        if cid not in out:
            out[cid] = {
                "candidate_id": cid,
                "is_match": False,
                "confidence": 0.0,
                "reason": "missing from LLM output; filled as non-match",
                "primary_specific": False,
                "primary_match": False,
                "filled_missing": True,
            }
    return out


def _patch_strict_selector(
    model: str, guide: str | None = None, template: Template | None = None
) -> None:
    """Strict prompt (profile guide, or the vehicle baseline), complete per-candidate JSON."""
    _orig_init = U.GeneralizedSelecting.__init__
    guide = guide or STRICT_VEHICLE_GUIDE
    template = template or COMPLETE_BATCH_TEMPLATE

    def _patched_init(self, *args, **kwargs):
        kwargs.setdefault("model_name", model)
        kwargs.setdefault("template", template)
        return _orig_init(self, *args, **kwargs)

    def _patched_call(self, instance):
        client = self.client_manager.get_client()
        n_cand = len(instance["candidates"])
        primary = ", ".join(self.primary_attributes or [])
        secondary = ", ".join(self.secondary_attributes or [])
        for attempt in range(self.max_retries):
            try:
                content = (
                    guide
                    + f"\n\nDomain: {self.domain}"
                    + f"\nPrimary attributes: {primary}"
                    + f"\nSecondary attributes: {secondary}\n"
                    + f"\nThere are exactly {n_cand} candidates; return {n_cand} JSON objects.\n"
                )
                response = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": content},
                        {
                            "role": "user",
                            "content": self.template.render(
                                anchor=instance["anchor"],
                                candidates=instance["candidates"],
                            ),
                        },
                    ],
                    model=self.model,
                    seed=42,
                    temperature=0.0,
                    logprobs=self.model.startswith("gpt"),
                    top_logprobs=3 if self.model.startswith("gpt") else None,
                    max_tokens=10000,
                )
                llm_response = response.choices[0].message.content.strip()
                extract_json = U.extract_json_from_response(llm_response)
                extract_json = _complete_extract_json(extract_json, n_cand)
                preds = [False] * n_cand
                for candidate_idx, candidate_result in extract_json.items():
                    if 1 <= candidate_idx <= n_cand:
                        preds[candidate_idx - 1] = bool(
                            candidate_result.get("is_match")
                        )
                return preds, extract_json
            except (OpenAIError, TimeoutError) as e:
                if attempt == self.max_retries - 1:
                    print(f"Final API Error after {self.max_retries} attempts: {e}")
                    filled = _complete_extract_json(None, n_cand)
                    return [False] * n_cand, filled
                time.sleep(2 ** attempt)
        filled = _complete_extract_json(None, n_cand)
        return [False] * n_cand, filled

    U.GeneralizedSelecting.__init__ = _patched_init
    U.GeneralizedSelecting.__call__ = _patched_call


def _patch_min_candidates(min_n: int) -> None:
    """
    GLEAM stops after the first oracle batch with no match, so a left may only
    ever show rank-1 to the LLM. With min_n > 0, a left that ends with no match
    gets one extra oracle batch covering the unseen ranks up to min_n.
    min_n <= 0 keeps GLEAM's original behaviour.
    """
    if min_n <= 0:
        return
    for cls in (U.DiscreteThresholdSelector, U.BayesianGMMUpdaterDebug2):
        if getattr(cls, "_min_cand_patched", False):
            cls._min_cand_n = min_n
            continue
        orig_batch = cls.process_batch
        orig_run = cls.run_sequential_labeling

        def _batch(self, start_idx, end_idx, *a, _orig=orig_batch, **kw):
            self._seen_end = max(getattr(self, "_seen_end", 0), end_idx)
            return _orig(self, start_idx, end_idx, *a, **kw)

        def _run(self, _orig=orig_run, _cls=cls):
            _orig(self)
            seen = getattr(self, "_seen_end", 0)
            target = min(_cls._min_cand_n, len(self.df))
            if seen < target and not bool(self.df["True_Label"].any()):
                logging.info(f"min_candidates: extending oracle to ranks {seen}-{target - 1}")
                self.process_batch(seen, target)
            return self.df, self.debug_log

        cls.process_batch = _batch
        cls.run_sequential_labeling = _run
        cls._min_cand_n = min_n
        cls._min_cand_patched = True


def _extract_scored_pairs(debug_results: dict) -> list[dict]:
    """
    Flatten pair-aligned debug_results.
    New format: {left_id: {right_id: {confidence, is_match, neighbor_rank, ...}}}
    Legacy format also accepted: {left_id: {right_id: [rank, {...}]}}
    """
    rows: list[dict] = []
    for lid, mapping in (debug_results or {}).items():
        if not isinstance(mapping, dict):
            continue
        for rid, payload in mapping.items():
            detail: dict[str, Any] = {}
            rank = None
            if isinstance(payload, list) and payload:
                if isinstance(payload[0], (int, float)):
                    rank = int(payload[0])
                for item in payload:
                    if isinstance(item, dict):
                        detail = item
                        break
            elif isinstance(payload, dict):
                detail = payload
                if detail.get("neighbor_rank") is not None:
                    try:
                        rank = int(detail["neighbor_rank"])
                    except (TypeError, ValueError):
                        rank = None
            conf = detail.get("confidence")
            try:
                conf_f = float(conf) if conf is not None else None
            except (TypeError, ValueError):
                conf_f = None
            # Prefer true_label when present (authoritative after alignment fix)
            if "true_label" in detail:
                is_match = bool(detail.get("true_label"))
            else:
                is_match = bool(detail.get("is_match", False))
            rows.append(
                {
                    "ltable_id": int(lid),
                    "rtable_id": int(rid),
                    "predicted": int(is_match),
                    "confidence": conf_f,
                    "reason": detail.get("reason", ""),
                    "candidate_rank": rank,
                    "tfidf_score": detail.get("tfidf_score"),
                }
            )
    return rows


def _pair_metrics(gold: set[tuple[int, int]], predicted: set[tuple[int, int]]) -> dict:
    tp = gold & predicted
    fp = predicted - gold
    fn = gold - predicted
    prec = len(tp) / len(predicted) if predicted else 0.0
    rec = len(tp) / len(gold) if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "true_positives": len(tp),
        "false_positives": len(fp),
        "false_negatives": len(fn),
        "predicted_count": len(predicted),
        "ground_truth_count": len(gold),
    }


def _top1_select(pos_rows: list[dict]) -> list[dict]:
    """Keep one best positive per left: highest confidence, then better (lower) rank."""
    best: dict[int, dict] = {}
    for row in pos_rows:
        lid = int(row["ltable_id"])
        conf = row.get("confidence")
        conf_v = float(conf) if conf is not None else -1.0
        rank = row.get("candidate_rank")
        rank_v = int(rank) if rank is not None else 10**9
        cur = best.get(lid)
        if cur is None:
            best[lid] = row
            continue
        cur_conf = cur.get("confidence")
        cur_conf_v = float(cur_conf) if cur_conf is not None else -1.0
        cur_rank = cur.get("candidate_rank")
        cur_rank_v = int(cur_rank) if cur_rank is not None else 10**9
        if (conf_v, -rank_v) > (cur_conf_v, -cur_rank_v):
            best[lid] = row
    return list(best.values())


def _load_meta_blocking(pilot_dir: Path) -> dict:
    meta_path = pilot_dir / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8")).get("blocking_recall", {})
    return {}


def _load_left_matching_lines(pilot_dir: Path) -> list[str]:
    path = pilot_dir / "left_matching.txt"
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _jsonable_value(v: Any) -> Any:
    """Convert pandas/numpy scalars to JSON-serializable Python types."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    # numpy / pandas scalar → native
    if hasattr(v, "item") and not isinstance(v, (bytes, str)):
        try:
            return v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _enrich_left_file_with_matching(
    left_file: dict,
    structured_csv: Path,
    matching_lines: list[str],
) -> dict:
    """
    Replace opaque CSV row strings with named-field dicts + structured_verbalization.
    GLEAM serializes left_data[left_id] via json.dumps into the LLM anchor.
    """
    import copy

    df = pd.read_csv(structured_csv)
    enriched = copy.deepcopy(left_file)
    data = enriched["data"]
    n = len(data)
    new_rows = []
    for i in range(n):
        if "id" in df.columns:
            hit = df[df["id"].astype(int) == i]
            row = hit.iloc[0] if len(hit) else df.iloc[i]
        else:
            row = df.iloc[i]
        payload: dict[str, Any] = {}
        for c in df.columns:
            if c == "id":
                continue
            payload[str(c)] = _jsonable_value(row[c])
        if i < len(matching_lines) and matching_lines[i].strip():
            payload["structured_verbalization"] = matching_lines[i].strip()
        new_rows.append(payload)
    # Keep Series-like indexing by position (0..n-1) as GLEAM expects
    enriched["data"] = pd.Series(new_rows)
    return enriched


def _truncate_neighbors(
    neighbor_ids: dict,
    neighbor_scores: dict,
    k: int | None,
) -> tuple[dict, dict, int]:
    """Keep at most k neighbors per left (already score-sorted from topk file)."""
    if k is None or k <= 0:
        # infer current k
        sample = next(iter(neighbor_ids.values()), [])
        return neighbor_ids, neighbor_scores, len(sample)
    new_ids: dict = {}
    new_scores: dict = {}
    for lid, ids in neighbor_ids.items():
        scores = neighbor_scores.get(lid, [])
        new_ids[lid] = list(ids)[:k]
        new_scores[lid] = list(scores)[:k]
    return new_ids, new_scores, k


def _gold_positive_selection_rate(
    gold: set[tuple[int, int]],
    raw_pos: list[dict],
    top1_rows: list[dict],
) -> dict[str, Any]:
    """
    Among lefts where gold pair is in raw positives, fraction whose top1 == gold.
    Measures near-duplicate one-to-one selection quality (not blocking).
    """
    pos_by_left: dict[int, set[int]] = {}
    for r in raw_pos:
        lid = int(r["ltable_id"])
        pos_by_left.setdefault(lid, set()).add(int(r["rtable_id"]))
    gold_by_left = {lid: rid for lid, rid in gold}
    eligible = [
        lid
        for lid, grid in gold_by_left.items()
        if lid in pos_by_left and grid in pos_by_left[lid]
    ]
    top1_by_left = {int(r["ltable_id"]): int(r["rtable_id"]) for r in top1_rows}
    correct = sum(
        1
        for lid in eligible
        if top1_by_left.get(lid) == gold_by_left[lid]
    )
    return {
        "gold_positive_left_count": len(eligible),
        "gold_positive_selected_correct": correct,
        "gold_positive_selection_rate": (
            correct / len(eligible) if eligible else None
        ),
    }


def _top1_rank_then_conf(pos_rows: list[dict]) -> list[dict]:
    """One best positive per left: better (lower) neighbor rank, then higher confidence."""
    best: dict[int, dict] = {}
    for row in pos_rows:
        lid = int(row["ltable_id"])
        conf = row.get("confidence")
        conf_v = float(conf) if conf is not None else -1.0
        rank = row.get("candidate_rank")
        rank_v = int(rank) if rank is not None else 10**9
        cur = best.get(lid)
        if cur is None:
            best[lid] = row
            continue
        cur_conf = cur.get("confidence")
        cur_conf_v = float(cur_conf) if cur_conf is not None else -1.0
        cur_rank = cur.get("candidate_rank")
        cur_rank_v = int(cur_rank) if cur_rank is not None else 10**9
        # rank ASC (via -rank in compare), then conf DESC
        if (-rank_v, conf_v) > (-cur_rank_v, cur_conf_v):
            best[lid] = row
    return list(best.values())


def run_pilot(
    pilot_dir: Path,
    left_ids: list[int] | None = None,
    max_workers: int = 3,
    conf_threshold: float = 0.75,
    *,
    use_left_matching: bool = True,
    neighbor_topk: int | None = None,
    second_pass: bool = False,
    min_candidates: int = 0,
) -> dict:
    pilot_dir = pilot_dir.resolve()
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

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = pilot_dir / f"match_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=str(log_path),
        filemode="w",
        force=True,
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger().addHandler(console)

    left_path = pilot_dir / "structured.csv"
    right_path = pilot_dir / "right.txt"
    neighbors_path = pilot_dir / "topk_neighbors.txt"
    gt_path = pilot_dir / "ground_truth.csv"

    t0 = time.time()
    client = OpenAI(**_client_kwargs(api_key, base_url))
    ping = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=5,
        temperature=0,
    )
    print("api_ping:", (ping.choices[0].message.content or "").strip())
    print("endpoint:", base_url or "https://api.openai.com/v1", "model:", model)

    left_file = load_file_exclude_attributes(file_path=str(left_path))
    right_file = load_file_exclude_attributes(file_path=str(right_path))

    matching_lines = _load_left_matching_lines(pilot_dir)
    if use_left_matching:
        if not matching_lines:
            print("WARNING: --left-matching set but left_matching.txt missing; using named fields only")
        left_file = _enrich_left_file_with_matching(left_file, left_path, matching_lines)
        print(
            f"left_matching: injected structured_verbalization "
            f"({len(matching_lines)} lines) into LLM anchors"
        )
    else:
        print("left_matching: disabled (raw CSV row strings as anchors)")

    num_nodes, num_neighbors, neighbor_ids, neighbor_scores = read_topk_neighbors(
        str(neighbors_path)
    )
    neighbor_ids, neighbor_scores, effective_k = _truncate_neighbors(
        neighbor_ids, neighbor_scores, neighbor_topk
    )
    print(f"neighbors: nodes={num_nodes} file_k={num_neighbors} used_k={effective_k}")

    if left_ids is None:
        left_ids = list(range(num_nodes))
    print(f"matching left_ids count={len(left_ids)}")

    profile = _load_matching_profile(pilot_dir)
    if profile is not None:
        from matching_profile import build_matching_guide

        roles = {f["name"]: f.get("match_role") for f in profile.get("fields") or []}
        parsed = {
            "domain": profile.get("domain") or "entity matching",
            "primary_attributes": [n for n, r in roles.items() if r in ("identity", "discriminative")]
            or list(roles)[:3],
            "secondary_attributes": [n for n, r in roles.items() if r in ("supporting", "weak")],
            "problematic_attributes": [],
        }
        guide = build_matching_guide(profile)
        template = _schema_template(profile)
        print(f"matching_profile: {profile.get('profile_hash')} source={profile.get('source')}")
        print("attr_schema(from profile):", json.dumps(parsed, ensure_ascii=False)[:400])
    else:
        parsed = _vehicle_attr_schema(client, model, left_path, right_path)
        guide = template = None

    client_manager = OpenAIClientManager(api_key=api_key, base_url=base_url)
    config = {
        "client_manager": client_manager,
        "domain": parsed["domain"],
        "primary_attributes": parsed["primary_attributes"],
        "secondary_attributes": parsed["secondary_attributes"],
        "model_name": model,
    }

    _patch_strict_selector(model, guide, template)
    _patch_min_candidates(min_candidates)
    print(f"min_candidates: {min_candidates or 'off (GLEAM early stop)'}")

    results, debug_results = _run_selector(
        left_ids, neighbor_ids, neighbor_scores, left_file, right_file, max_workers, config
    )
    return _finish_pilot(
        pilot_dir=pilot_dir,
        timestamp=timestamp,
        t0=t0,
        model=model,
        base_url=base_url,
        left_ids=left_ids,
        conf_threshold=conf_threshold,
        use_left_matching=use_left_matching,
        effective_k=effective_k,
        second_pass=second_pass,
        results=results,
        debug_results=debug_results,
        gt_path=gt_path,
        log_path=log_path,
        profile=profile,
        min_candidates=min_candidates,
    )


def _run_selector(left_ids, neighbor_ids, neighbor_scores, left_file, right_file, max_workers, config):
    return process_multiple_rows_parallel(
        left_ids=left_ids,
        neighbor_ids=neighbor_ids,
        neighbor_scores=neighbor_scores,
        left_file=left_file,
        right_file=right_file,
        max_workers=max_workers,
        config=config,
    )


def _vehicle_attr_schema(client, model: str, left_path: Path, right_path: Path) -> dict:
    """Legacy vehicle baseline: LLM attr schema with vehicle defaults."""
    anchor_records = process_sample_files(file_path=str(left_path), num_sample_records=3)
    candidate_records = process_sample_files(file_path=str(right_path), num_sample_records=3)
    conversation = [
        {
            "role": "system",
            "content": "You are an expert at analyzing used-vehicle entity resolution data.",
        },
        {
            "role": "user",
            "content": f"""
Sample entity-resolution data:
- Structured records: {anchor_records}
- Text descriptions: {candidate_records}
Return only JSON:
{{
  "domain": "<brief domain name>",
  "primary_attributes": ["model", "year", "fuelType", "transmission"],
  "secondary_attributes": ["engineSize", "mileage", "price", "tax", "mpg"],
  "problematic_attributes": [
    {{"attribute": "<field_name>", "issue": "<problem>", "common_value": "<value>"}}
  ]
}}
Prefer primary attributes that uniquely identify a vehicle listing.
""",
        },
    ]
    resp = client.chat.completions.create(
        model=model, messages=conversation, temperature=0.0, max_tokens=800
    )
    parsed = extract_json_dict(resp.choices[0].message.content.strip())
    # Prefer vehicle-oriented primaries if model returns weak schema
    if not parsed.get("primary_attributes"):
        parsed["primary_attributes"] = ["model", "year", "fuelType", "transmission"]
    if not parsed.get("secondary_attributes"):
        parsed["secondary_attributes"] = ["engineSize", "mileage", "price"]
    if not parsed.get("domain"):
        parsed["domain"] = "used_vehicles"
    print("attr_schema:", json.dumps(parsed, ensure_ascii=False)[:400])
    return parsed


def _finish_pilot(
    *,
    pilot_dir: Path,
    timestamp: str,
    t0: float,
    model: str,
    base_url: str | None,
    left_ids: list[int],
    conf_threshold: float,
    use_left_matching: bool,
    effective_k: int,
    second_pass: bool,
    results: dict,
    debug_results: dict,
    gt_path: Path,
    log_path: Path,
    profile: dict | None,
    min_candidates: int = 0,
) -> dict:
    elapsed = time.time() - t0

    clean = {
        int(lid): {int(rid): bool(v) for rid, v in mapping.items()}
        for lid, mapping in results.items()
    }
    out_prefix = pilot_dir / f"{timestamp}_match"
    save_debug_results_final(debug_results, str(out_prefix) + "_debug.json")
    save_debug_results_final(clean, str(out_prefix) + "_pairs.json")

    # Labels come from True_Label (clean); confidence/rank joined from debug.
    # Note: debug is_match can disagree with True_Label — do not use it as the label.
    dbg_meta = {
        (r["ltable_id"], r["rtable_id"]): r for r in _extract_scored_pairs(debug_results)
    }
    scored = []
    for lid, mapping in clean.items():
        for rid, is_match in mapping.items():
            info = dbg_meta.get((lid, rid), {})
            scored.append(
                {
                    "ltable_id": lid,
                    "rtable_id": rid,
                    "predicted": int(bool(is_match)),
                    "confidence": info.get("confidence"),
                    "reason": info.get("reason", ""),
                    "candidate_rank": info.get("candidate_rank"),
                }
            )

    scored_df = pd.DataFrame(scored)
    scored_path = pilot_dir / "matched_pairs_scored.csv"
    scored_df.to_csv(scored_path, index=False)
    # Explicit pair-level debug table for downstream / ablation
    pair_debug_path = pilot_dir / "pair_level_debug.csv"
    scored_df.to_csv(pair_debug_path, index=False)

    # Snapshot first-pass positives for GPSR (before second-pass may drop FPs)
    first_pass_raw_pos = [r for r in scored if int(r.get("predicted", 0)) == 1]

    second_pass_meta = None
    if second_pass:
        from match_second_pass_disambiguation import run_second_pass_on_pilot

        print("running schema-configurable second-pass disambiguation on multi-match lefts…")
        second_pass_meta = run_second_pass_on_pilot(
            pilot_dir, pairs_csv="pair_level_debug.csv"
        )
        sp_path = pilot_dir / "pair_level_debug_second_pass.csv"
        if sp_path.is_file():
            scored_df = pd.read_csv(sp_path)
            scored = scored_df.to_dict(orient="records")
            scored_df.to_csv(pilot_dir / "matched_pairs_scored.csv", index=False)

    raw_pos = [r for r in scored if int(r.get("predicted", 0)) == 1]
    conf_pos = [
        r
        for r in raw_pos
        if r.get("confidence") is not None and float(r["confidence"]) >= conf_threshold
    ]
    # Default one-to-one: conf then rank (official after N=50/N=100 pilots)
    top1_from_raw = _top1_select(raw_pos)
    top1_from_conf = _top1_select(conf_pos) if conf_pos else []
    # Also report rank-then-conf for ablation parity
    top1_rank_then_conf = _top1_rank_then_conf(raw_pos)

    gt = pd.read_csv(gt_path)
    gold = set(zip(gt["ltable_id"].astype(int), gt["rtable_id"].astype(int)))
    raw_pred = {(int(r["ltable_id"]), int(r["rtable_id"])) for r in raw_pos}
    conf_pred = {(int(r["ltable_id"]), int(r["rtable_id"])) for r in conf_pos}
    top1_pred = {(int(r["ltable_id"]), int(r["rtable_id"])) for r in top1_from_raw}
    top1_conf_pred = {(int(r["ltable_id"]), int(r["rtable_id"])) for r in top1_from_conf}

    raw_metrics = _pair_metrics(gold, raw_pred)
    conf_metrics = _pair_metrics(gold, conf_pred)
    top1_metrics = _pair_metrics(gold, top1_pred)
    top1_metrics["top1_accuracy"] = (
        sum(1 for lid, rid in top1_pred if (lid, rid) in gold) / len(left_ids)
        if left_ids
        else 0.0
    )
    matched_left = len({lid for lid, _ in top1_pred})
    top1_metrics["coverage"] = matched_left / len(left_ids) if left_ids else 0.0
    top1_metrics["top1_accuracy_among_matched"] = (
        sum(1 for lid, rid in top1_pred if (lid, rid) in gold) / matched_left
        if matched_left
        else None
    )
    top1_conf_metrics = _pair_metrics(gold, top1_conf_pred)
    top1_conf_metrics["top1_accuracy"] = (
        sum(1 for lid, rid in top1_conf_pred if (lid, rid) in gold) / len(left_ids)
        if left_ids
        else 0.0
    )

    # GPSR uses first-pass positives as the eligible set (selection quality diagnostic)
    gpsr = _gold_positive_selection_rate(gold, first_pass_raw_pos, top1_from_raw)

    # multi-match stats on raw positives
    from collections import Counter

    left_counts = Counter(int(r["ltable_id"]) for r in raw_pos)
    multi_match_count = sum(1 for _, c in left_counts.items() if c > 1)
    max_matches_per_left = max(left_counts.values()) if left_counts else 0
    lefts_with_zero = len(left_ids) - len(left_counts)

    conf_vals = [
        float(r["confidence"]) for r in raw_pos if r.get("confidence") is not None
    ]
    avg_conf = sum(conf_vals) / len(conf_vals) if conf_vals else None
    low_conf_count = sum(1 for c in conf_vals if c < conf_threshold)

    # Write canonical matched_pairs = top1 conf-then-rank
    pairs_path = pilot_dir / "matched_pairs.csv"
    pd.DataFrame(
        [
            {
                "ltable_id": r["ltable_id"],
                "rtable_id": r["rtable_id"],
                "predicted": 1,
                "confidence": r.get("confidence"),
            }
            for r in top1_from_raw
        ]
    ).to_csv(pairs_path, index=False)

    pd.DataFrame(raw_pos).to_csv(pilot_dir / "matched_pairs_raw.csv", index=False)

    blocking = _load_meta_blocking(pilot_dir)
    report = {
        "phase": "B2",
        "timestamp": timestamp,
        "pilot_dir": str(pilot_dir),
        "model": model,
        "base_url": base_url,
        "n_left": len(left_ids),
        "conf_threshold": conf_threshold,
        "elapsed_sec": round(elapsed, 1),
        "adaptation": {
            "use_left_matching": use_left_matching,
            "neighbor_topk": effective_k,
            "second_pass": second_pass,
            "min_candidates": min_candidates,
            "one_to_one_rule": "top1_conf_then_rank",
        },
        "blocking_recall": blocking,
        "raw_pair_metrics": raw_metrics,
        "confidence_filtered_metrics": conf_metrics,
        "top1_constrained_metrics": top1_metrics,
        "top1_on_confidence_filtered": top1_conf_metrics,
        "top1_rank_then_conf_accuracy": (
            sum(
                1
                for r in top1_rank_then_conf
                if (int(r["ltable_id"]), int(r["rtable_id"])) in gold
            )
            / len(left_ids)
            if left_ids
            else 0.0
        ),
        "gold_positive_selection": gpsr,
        "multi_match": {
            "multi_match_count": multi_match_count,
            "max_matches_per_left": max_matches_per_left,
            "lefts_with_zero_match": lefts_with_zero,
            "lefts_with_any_match": len(left_counts),
        },
        "second_pass_meta": second_pass_meta,
        "confidence_stats": {
            "average_confidence_on_raw_positives": avg_conf,
            "low_confidence_positive_count": low_conf_count,
            "raw_positives_with_confidence": len(conf_vals),
            "raw_positive_count": len(raw_pos),
            "positives_missing_confidence": len(raw_pos) - len(conf_vals),
        },
        "files": {
            "matched_pairs_top1": pairs_path.name,
            "matched_pairs_raw": "matched_pairs_raw.csv",
            "matched_pairs_scored": scored_path.name,
            "debug": f"{timestamp}_match_debug.json",
            "log": log_path.name,
            "left_matching_txt": "left_matching.txt",
        },
        "notes": {
            "matched_pairs.csv_is_top1_conf_then_rank": True,
            "strict_vehicle_prompt": profile is None,
            "matching_prompt": "schema_profile" if profile is not None else "vehicle_baseline",
            "matching_profile_hash": (profile or {}).get("profile_hash"),
            "raw_labels_from_True_Label": True,
            "confidence_joined_from_debug": True,
            "debug_pair_alignment_fixed": True,
            "llm_batch_json_completed_per_candidate": True,
            "pair_level_debug_csv": "pair_level_debug.csv",
            "left_matching_injected": use_left_matching,
            "second_pass_is_schema_configurable_postprocess": True,
            "does_not_modify_gleam_core": True,
        },
    }
    report_path = pilot_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("RAW", raw_metrics)
    print(f"CONF>={conf_threshold}", conf_metrics)
    print("TOP1", top1_metrics)
    print("TOP1_CONF", top1_conf_metrics)
    print("GPSR", gpsr)
    print("MULTI", report["multi_match"])
    print("CONF_STATS", report["confidence_stats"])
    print(f"elapsed_sec={elapsed:.1f}")
    print("wrote", report_path)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--max-workers", type=int, default=3)
    p.add_argument("--conf-threshold", type=float, default=0.75)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional: only first L left ids (debug). Default: all.",
    )
    p.add_argument(
        "--left-matching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Inject left_matching.txt as structured_verbalization into LLM anchors (default: on)",
    )
    p.add_argument(
        "--neighbor-topk",
        type=int,
        default=None,
        help="Ablation: truncate TF-IDF neighbors to top-k before LLM (default: full list)",
    )
    p.add_argument(
        "--second-pass",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run schema-configurable multi-match one-to-one disambiguation after matching",
    )
    p.add_argument(
        "--left-ids-file",
        type=Path,
        default=None,
        help="Optional JSON list of left ids to match (e.g. matchable_left_ids.json)",
    )
    p.add_argument(
        "--min-candidates",
        type=int,
        default=0,
        help="Unmatched backfill: if no match is accepted, also judge unreviewed candidates "
        "inside this top-K (0 = GLEAM original early stop)",
    )
    args = p.parse_args()
    left_ids = None
    if args.left_ids_file is not None:
        ids_path = args.left_ids_file
        if not ids_path.is_file():
            ids_path = args.pilot / args.left_ids_file
        left_ids = [int(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
    elif args.limit:
        left_ids = list(range(args.limit))
    run_pilot(
        args.pilot,
        left_ids=left_ids,
        max_workers=args.max_workers,
        conf_threshold=args.conf_threshold,
        use_left_matching=args.left_matching,
        neighbor_topk=args.neighbor_topk,
        second_pass=args.second_pass,
        min_candidates=args.min_candidates,
    )


if __name__ == "__main__":
    main()
