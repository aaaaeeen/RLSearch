"""
Phase C column transforms.

LLM may only propose a whitelist rule. A deterministic executor runs it
from the immutable raw column. Missing and review token checks run before
every op. Nothing here evaluates generated code.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from typing import Any

import pandas as pd

OPS = {
    "identity",
    "extract_number",
    "extract_number_near_label",
    "map_values",
    "ordinal_map",
    "mark_missing",
    "parse_chinese_ratio",
}
TRANSFORM_SEMANTICS = {"numeric", "binary", "ordinal"}
DEFAULT_REVIEW_TOKENS = ("约", "大约", "将近", "差不多", "左右", "满", "以上", "以下", "不少于", "不超过")
DEFAULT_MISSING_TOKENS_ZH = ("暂无数据", "未知", "")
DEFAULT_MISSING_TOKENS_EN = ("N/A", "NA", "n/a", "unknown", "none", "")
DEFAULT_REVIEW_TOKENS_EN = ("about", "approx", "approximately", "around")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")


def _looks_chinese(*groups) -> bool:
    for group in groups:
        if isinstance(group, str):
            if _CJK_RE.search(group):
                return True
            continue
        for value in group or []:
            if _CJK_RE.search(str(value or "")):
                return True
    return False


def default_token_lists(*groups) -> tuple[list[str], list[str]]:
    if _looks_chinese(*groups):
        return list(DEFAULT_MISSING_TOKENS_ZH), list(DEFAULT_REVIEW_TOKENS)
    return list(DEFAULT_MISSING_TOKENS_EN), list(DEFAULT_REVIEW_TOKENS_EN)


_CN_DIGIT = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_RATIO_RE = re.compile(
    r"^\s*([0-9]+|[零〇一二两三四五六七八九十百]+)\s*梯\s*([0-9]+|[零〇一二两三四五六七八九十百]+)\s*户\s*$"
)


def rule_hash(rule: dict) -> str:
    raw = json.dumps(rule, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def execution_fingerprint(
    *,
    column: str,
    semantic_type: str,
    rule: dict,
    raw_sha256: str | None = None,
) -> str:
    """Identity that decides whether an accepted transform is still valid to run."""
    payload = {
        "column": column,
        "semantic_type": semantic_type,
        "rule": rule,
        "raw_sha256": raw_sha256 or "",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_rule(rule: dict | None) -> dict:
    if not isinstance(rule, dict):
        raise ValueError("rule must be an object")
    op = str(rule.get("op") or "").strip()
    if op not in OPS:
        raise ValueError(
            f"unsupported op '{op}'. Allowed: {', '.join(sorted(OPS))}. "
            "Arbitrary code is not executed."
        )
    params = dict(rule.get("params") or {})
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    missing = rule.get("missing_tokens")
    if missing is None:
        missing = [""]
    if not isinstance(missing, list) or any(not isinstance(x, str) for x in missing):
        raise ValueError("missing_tokens must be a list of strings")
    review = rule.get("review_tokens")
    if review is None:
        review = (
            list(DEFAULT_REVIEW_TOKENS)
            if op in ("extract_number", "extract_number_near_label", "parse_chinese_ratio", "identity")
            else []
        )
    if not isinstance(review, list) or any(not isinstance(x, str) for x in review):
        raise ValueError("review_tokens must be a list of strings")
    if op == "extract_number":
        strategy = params.get("strategy") or "first_number"
        if strategy not in ("first_number", "paren_number"):
            raise ValueError("extract_number.params.strategy must be first_number or paren_number")
        params["strategy"] = strategy
    if op == "extract_number_near_label":
        label = str(params.get("label") or "").strip()
        if not label or len(label) > 12:
            raise ValueError("extract_number_near_label.params.label must be a short non-empty string")
        position = str(params.get("position") or "before").strip()
        if position not in ("before", "after"):
            raise ValueError("extract_number_near_label.params.position must be before or after")
        params["label"] = label
        params["position"] = position
    if op == "map_values":
        mapping = params.get("mapping") or {}
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("map_values.params.mapping must be a non-empty object")
        cleaned = {}
        for key, val in mapping.items():
            cleaned[str(key)] = float(val)
        params["mapping"] = cleaned
    if op == "ordinal_map":
        levels = params.get("levels") or []
        if not isinstance(levels, list) or len(levels) < 2:
            raise ValueError("ordinal_map.params.levels needs at least two {label, score} entries")
        cleaned_levels = []
        for item in levels:
            if not isinstance(item, dict) or not str(item.get("label") or "").strip():
                raise ValueError("each ordinal level needs a label")
            cleaned_levels.append({"label": str(item["label"]), "score": float(item["score"])})
        params["levels"] = cleaned_levels
        extract = params.get("extract") or "none"
        if extract not in ("none", "before_paren"):
            raise ValueError("ordinal_map.params.extract must be none or before_paren")
        params["extract"] = extract
    if op == "parse_chinese_ratio":
        mode = params.get("mode")
        if mode not in ("elevator_per_household", "households_per_elevator"):
            raise ValueError(
                "parse_chinese_ratio.params.mode must be elevator_per_household "
                "or households_per_elevator"
            )
    return {
        "op": op,
        "params": params,
        "missing_tokens": [str(x) for x in missing],
        "review_tokens": [str(x) for x in review],
        "explanation": str(rule.get("explanation") or "")[:800],
    }


def _cn_int(token: str) -> int | None:
    text = token.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if text in ("十",):
        return 10
    if text in ("百",):
        return 100
    if "百" in text:
        left, _, right = text.partition("百")
        hundreds = _CN_DIGIT.get(left, 1) if left else 1
        if left and left not in _CN_DIGIT:
            return None
        rest = _cn_int(right) if right else 0
        if rest is None:
            return None
        return hundreds * 100 + rest
    if "十" in text:
        left, _, right = text.partition("十")
        tens = _CN_DIGIT.get(left, 1) if left else 1
        if left and left not in _CN_DIGIT:
            return None
        ones = _CN_DIGIT.get(right, 0) if right else 0
        if right and right not in _CN_DIGIT:
            return None
        return tens * 10 + ones
    if text in _CN_DIGIT:
        return _CN_DIGIT[text]
    return None


def _cell_result(value: float | None, status: str, reason: str) -> dict:
    return {"value": value, "status": status, "reason": reason}


def _has_review_token(text: str, tokens: list[str]) -> bool:
    return any(token and token in text for token in tokens)


def apply_rule_to_value(raw: Any, rule: dict) -> dict:
    checked = rule if "op" in rule and "missing_tokens" in rule else validate_rule(rule)
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return _cell_result(None, "missing", "empty")
    text = str(raw).strip() if not isinstance(raw, str) else raw.strip()
    missing_tokens = set(checked.get("missing_tokens") or [])
    if text in missing_tokens or ("" in missing_tokens and text == ""):
        return _cell_result(None, "missing", "marked_missing")
    if text == "":
        return _cell_result(None, "missing", "empty")

    review_tokens = list(checked.get("review_tokens") or [])
    op = checked["op"]
    params = checked.get("params") or {}

    if op == "mark_missing":
        return _cell_result(None, "missing", "marked_missing")

    if _has_review_token(text, review_tokens):
        return _cell_result(None, "needs_review", "approximate_or_bound")

    if op == "identity":
        try:
            return _cell_result(float(text.replace(",", "")), "success", "")
        except ValueError:
            return _cell_result(None, "failed", "not_numeric")

    if op == "extract_number":
        if params.get("strategy") == "paren_number":
            paren = re.search(r"[（(]\s*共\s*(-?\d+(?:\.\d+)?)\s*层\s*[）)]", text)
            if not paren:
                return _cell_result(None, "failed", "no_paren_number")
            return _cell_result(float(paren.group(1)), "success", "")
        match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        if not match:
            return _cell_result(None, "failed", "no_number")
        return _cell_result(float(match.group()), "success", "")

    if op == "extract_number_near_label":
        label = str(params.get("label") or "")
        position = params.get("position") or "before"
        escaped = re.escape(label)
        if position == "before":
            match = re.search(rf"(-?\d+(?:\.\d+)?)\s*{escaped}", text.replace(",", ""))
        else:
            match = re.search(rf"{escaped}\s*(-?\d+(?:\.\d+)?)", text.replace(",", ""))
        if not match:
            return _cell_result(None, "failed", "no_number_near_label")
        return _cell_result(float(match.group(1)), "success", "")

    if op == "map_values":
        mapping = params.get("mapping") or {}
        if text not in mapping:
            # case-insensitive fallback for Yes/No style labels
            lower_map = {str(k).lower(): v for k, v in mapping.items()}
            if text.lower() in lower_map:
                return _cell_result(float(lower_map[text.lower()]), "success", "")
            return _cell_result(None, "failed", "unmapped")
        return _cell_result(float(mapping[text]), "success", "")

    if op == "ordinal_map":
        label = text
        if params.get("extract") == "before_paren":
            before = re.match(r"^(.+?)\s*[（(]", text)
            label = before.group(1).strip() if before else text
        for item in params.get("levels") or []:
            if str(item.get("label")) == label:
                return _cell_result(float(item["score"]), "success", "")
        return _cell_result(None, "failed", "unmapped_level")

    if op == "parse_chinese_ratio":
        match = _RATIO_RE.match(text)
        if not match:
            return _cell_result(
                None,
                "failed",
                "Unsupported — requires a dedicated ratio parser",
            )
        elev = _cn_int(match.group(1))
        homes = _cn_int(match.group(2))
        if elev is None or homes is None or elev <= 0 or homes <= 0:
            return _cell_result(None, "failed", "unparsed_ratio")
        if params.get("mode") == "households_per_elevator":
            return _cell_result(homes / elev, "success", "")
        return _cell_result(elev / homes, "success", "")

    return _cell_result(None, "failed", "unsupported_op")


def execute_series(series: pd.Series, rule: dict) -> list[dict]:
    checked = validate_rule(rule)
    rows = []
    for idx, raw in enumerate(series.tolist()):
        item = apply_rule_to_value(raw, checked)
        item["row_index"] = idx
        item["raw"] = None if raw is None or (isinstance(raw, float) and pd.isna(raw)) else str(raw)
        rows.append(item)
    return rows


def summarize(rows: list[dict], sample_limit: int = 8) -> dict:
    counts = {"total": len(rows), "success": 0, "missing": 0, "failed": 0, "needs_review": 0}
    for row in rows:
        status = row.get("status")
        if status in counts:
            counts[status] += 1
    samples = []
    seen = set()
    for status in ("success", "missing", "failed", "needs_review"):
        for row in rows:
            if row.get("status") != status:
                continue
            key = (row.get("raw"), row.get("status"), row.get("reason"))
            if key in seen:
                continue
            seen.add(key)
            samples.append(
                {
                    "raw": row.get("raw"),
                    "value": row.get("value"),
                    "status": row.get("status"),
                    "reason": row.get("reason") or "",
                }
            )
            if sum(1 for s in samples if s["status"] == status) >= sample_limit:
                break
    failed_rows = [
        {
            "row_index": r.get("row_index"),
            "raw": r.get("raw"),
            "status": r.get("status"),
            "reason": r.get("reason") or "",
        }
        for r in rows
        if r.get("status") in ("failed", "needs_review")
    ][:200]
    success_values = [r["value"] for r in rows if r.get("status") == "success" and r.get("value") is not None]
    distinct = len({float(v) for v in success_values})
    return {
        "counts": counts,
        "samples": samples,
        "failed_rows": failed_rows,
        "success_distinct": distinct,
        "transform_success": counts["total"] > 0 and counts["failed"] + counts["needs_review"] < counts["total"],
        "core4_value_ok": distinct > 1 and len(success_values) / max(counts["total"], 1) >= 0.7,
    }


_FLOOR_CELL = re.compile(r"^(.+?)\s*[（(]\s*共\s*(\d+(?:\.\d+)?)\s*层\s*[）)]$")
_BAND_RANK = {"高层": 0, "高": 0, "中层": 1, "中": 1, "低层": 2, "低": 2}


def detect_extract_targets(labels: list[str]) -> dict | None:
    """One raw cell, several facts. User must pick a single target."""
    usable = [str(x).strip() for x in labels if str(x).strip()]
    if len(usable) < 2:
        return None
    parsed = []
    for text in usable:
        match = _FLOOR_CELL.match(text)
        if not match:
            continue
        parsed.append(
            {
                "original": text,
                "band": match.group(1).strip(),
                "floors": match.group(2),
            }
        )
    if len(parsed) / len(usable) < 0.6:
        return None
    bands = []
    for item in parsed:
        if item["band"] not in bands:
            bands.append(item["band"])
    if all(b in _BAND_RANK for b in bands):
        bands.sort(key=lambda b: _BAND_RANK[b])
    preview = parsed[:4]
    return {
        "kind": "floor_compound",
        "message": "This field encodes a floor band and the building’s total floors. Choose which target to convert this time. The original string is kept; only one typed numeric value is produced.",
        "band_labels": bands,
        "targets": [
            {
                "id": "floor_band",
                "title": "Floor band (low / mid / high)",
                "preview": [
                    {"original": row["original"], "extracted": row["band"]} for row in preview
                ],
            },
            {
                "id": "total_floors",
                "title": "Total floors (number in parentheses)",
                "preview": [
                    {"original": row["original"], "extracted": row["floors"]} for row in preview
                ],
            },
        ],
    }


def normalize_target_semantic(value: Any) -> str:
    raw = str(value or "").strip()
    if raw in TRANSFORM_SEMANTICS:
        return raw
    return "numeric"


def _distinct_labels(labels: list[str] | None) -> list[str]:
    out = []
    seen = set()
    for raw in labels or []:
        text = str(raw).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _parse_level_entries(raw: Any) -> list[dict]:
    if isinstance(raw, dict):
        seq = [{"label": key, "score": val} for key, val in raw.items()]
    elif isinstance(raw, list):
        seq = raw
    else:
        return []
    items = []
    for item in seq:
        if isinstance(item, str):
            label = item.strip()
        elif isinstance(item, dict):
            label = str(item.get("label") or item.get("name") or "").strip()
        else:
            continue
        if label:
            items.append({"label": label})
    return items


def _infer_near_label_position(label: str, examples: list | None, samples: list[str] | None) -> str | None:
    """Return before|after when examples/samples clearly show where the number sits.

    before = number then label (2厅); after = label then number (厅2).
    """
    lab = str(label or "").strip()
    if not lab:
        return None
    escaped = re.escape(lab)
    before_re = re.compile(rf"(-?\d+(?:\.\d+)?)\s*{escaped}")
    after_re = re.compile(rf"{escaped}\s*(-?\d+(?:\.\d+)?)")
    before_hits = 0
    after_hits = 0
    texts: list[str] = []
    for ex in examples or []:
        if not isinstance(ex, dict):
            continue
        raw = str(ex.get("raw") or "").strip()
        expected = str(ex.get("expected") or "").strip()
        if not raw:
            continue
        texts.append(raw)
        bm = before_re.search(raw.replace(",", ""))
        am = after_re.search(raw.replace(",", ""))
        if expected and bm and bm.group(1) == expected:
            before_hits += 1
        elif expected and am and am.group(1) == expected:
            after_hits += 1
        elif bm and not am:
            before_hits += 1
        elif am and not bm:
            after_hits += 1
        elif bm and am:
            # Prefer the match whose number equals expected when present.
            if expected and bm.group(1) == expected:
                before_hits += 1
            elif expected and am.group(1) == expected:
                after_hits += 1
    if before_hits == 0 and after_hits == 0:
        for raw in samples or []:
            text = str(raw or "").strip()
            if not text:
                continue
            bm = before_re.search(text.replace(",", ""))
            am = after_re.search(text.replace(",", ""))
            if bm and not am:
                before_hits += 1
            elif am and not bm:
                after_hits += 1
            elif bm and am:
                # Ambiguous compound like 3室2厅 with wrong label — skip.
                continue
    if before_hits > after_hits:
        return "before"
    if after_hits > before_hits:
        return "after"
    return None


def complete_near_label_rule(
    payload: dict,
    *,
    extract_target: dict | None = None,
    samples: list[str] | None = None,
) -> dict:
    """Correct extract_number_near_label.params.position using target examples.

    LLM often confuses before/after; 3室2厅 + label 厅 must be before (2厅), not after.
    """
    if not isinstance(payload, dict) or payload.get("op") != "extract_number_near_label":
        return payload
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    payload = {**payload, "params": dict(params)}
    label = str(payload["params"].get("label") or "").strip()
    examples = (extract_target or {}).get("examples") or []
    inferred = _infer_near_label_position(label, examples, samples)
    if inferred:
        payload["params"]["position"] = inferred
    elif payload["params"].get("position") not in ("before", "after"):
        payload["params"]["position"] = "before"
    return payload


def complete_suggested_rule(
    payload: dict,
    labels: list[str] | None,
    *,
    labels_already_extracted: bool = False,
    preferred_extract: str | None = None,
) -> dict:
    """Fill ordinal levels from the column when the model omits them.

    Equal-spaced scores: first label is the highest value. A partial model
    order is kept, then remaining real categories are appended.
    When labels_already_extracted=True, `labels` are the extract-target
    categories (e.g. 高/中/低) and must not be replaced by raw cell text.
    """
    if not isinstance(payload, dict) or payload.get("op") != "ordinal_map":
        return payload
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    payload = {**payload, "params": dict(params)}
    if preferred_extract in ("none", "before_paren"):
        payload["params"]["extract"] = preferred_extract
    clean = _distinct_labels(labels)
    parsed = _parse_level_entries(payload["params"].get("levels", payload.get("levels")))
    extract_mode = payload["params"].get("extract") or "none"
    if extract_mode == "before_paren" and not labels_already_extracted:
        stripped = []
        for text in clean:
            before = re.match(r"^(.+?)\s*[（(]", text)
            stripped.append(before.group(1).strip() if before else text)
        universe = _distinct_labels(stripped)
    else:
        universe = clean
    universe_set = set(universe)

    def _normalize_level_label(label: str) -> str:
        text = str(label or "").strip()
        if text in universe_set:
            return text
        if extract_mode == "before_paren" or labels_already_extracted:
            stripped = re.match(r"^(.+?)\s*[（(]", text)
            cand = stripped.group(1).strip() if stripped else text
            if cand in universe_set:
                return cand
        return ""

    picked = []
    seen = set()
    for item in parsed:
        label = _normalize_level_label(item["label"])
        if label and label not in seen:
            seen.add(label)
            picked.append(label)
    if not picked:
        picked = list(universe)
    else:
        for label in universe:
            if label not in seen:
                picked.append(label)
    if len(picked) < 2:
        return payload
    n = len(picked)
    payload["params"]["levels"] = [
        {"label": label, "score": float(n - index)} for index, label in enumerate(picked)
    ]
    if payload["params"].get("extract") not in ("none", "before_paren"):
        payload["params"]["extract"] = preferred_extract if preferred_extract in ("none", "before_paren") else "none"
    else:
        payload["params"]["extract"] = payload["params"].get("extract") or (
            preferred_extract if preferred_extract in ("none", "before_paren") else "none"
        )
    parsed_labels = [item["label"] for item in parsed]
    if parsed_labels != picked:
        note = "Levels use this column's categories, highest value at the top."
        explanation = str(payload.get("explanation") or "").strip()
        payload["explanation"] = (f"{explanation} {note}" if explanation else note)[:800]
    return payload


def order_ordinal_labels(
    *,
    labels: list[str],
    column: str = "",
    description: str = "",
    dataset_description: str = "",
    extract_target: dict | None = None,
) -> dict:
    """LLM-only ranking for ordinal Levels. Does not invent labels.

    Returns {ok, ordered_labels, explanation, llm_unavailable}.
    Highest everyday preference value first. Suggest/transform rules are separate.
    """
    universe = _distinct_labels(labels)
    if len(universe) < 2:
        return {
            "ok": True,
            "ordered_labels": universe,
            "explanation": "Need at least two labels to order.",
            "llm_unavailable": False,
        }
    prompt = {
        "task": (
            "Order these ordinal category labels from highest everyday preference value "
            "to lowest. Do not invent or drop labels."
        ),
        "column": column,
        "column_description": description,
        "dataset_description": dataset_description,
        "labels": universe,
        "chosen_target": {
            "key": (extract_target or {}).get("key"),
            "label": (extract_target or {}).get("label"),
            "description": (extract_target or {}).get("description") or "",
        }
        if extract_target
        else None,
        "output_shape": {
            "ordered_labels": ["highest_value_first", "...", "lowest"],
            "explanation": "short reason",
        },
        "constraints": [
            "Return JSON only.",
            "ordered_labels must be a permutation of the given labels (same set, same count).",
            "Highest everyday value / preference first (top of the list).",
        ],
    }
    try:
        from openai import OpenAI

        api_key = (
            os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GLEAM_API_KEY")
        )
        base_url = os.environ.get(
            "OPENAI_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=45.0)
        resp = client.chat.completions.create(
            model=os.environ.get("TRANSFORM_LLM_MODEL", "qwen-plus"),
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "You order ordinal category labels. Output one JSON object.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        return {
            "ok": True,
            "ordered_labels": universe,
            "explanation": f"LLM order unavailable ({exc}); using appearance order.",
            "llm_unavailable": True,
        }
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {
            "ok": True,
            "ordered_labels": universe,
            "explanation": "LLM did not return JSON; using appearance order.",
            "llm_unavailable": True,
        }
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {
            "ok": True,
            "ordered_labels": universe,
            "explanation": "LLM JSON could not be parsed; using appearance order.",
            "llm_unavailable": True,
        }
    raw_order = payload.get("ordered_labels") or payload.get("levels") or []
    universe_set = set(universe)
    ordered: list[str] = []
    seen: set[str] = set()
    for item in raw_order:
        if isinstance(item, dict):
            label = str(item.get("label") or "").strip()
        else:
            label = str(item or "").strip()
        if label in universe_set and label not in seen:
            seen.add(label)
            ordered.append(label)
    for label in universe:
        if label not in seen:
            ordered.append(label)
    return {
        "ok": True,
        "ordered_labels": ordered,
        "explanation": str(payload.get("explanation") or "Ordered by everyday preference (highest first).")[
            :500
        ],
        "llm_unavailable": False,
    }


def suggest_rule(
    *,
    column: str,
    semantic_type: str,
    unit: str,
    description: str,
    dataset_description: str,
    samples: list[str],
    labels: list[str] | None = None,
    extract_target: dict | None = None,
    analysis_tokens: dict | None = None,
) -> dict:
    """Ask the LLM for a whitelist rule. Does not transform any cell.

    analysis_tokens = {"missing": [...], "review": [...]} from AI Schema
    Analysis (full-column scan). When present they are the rule's tokens; the
    generic word lists are only used when no analysis exists for the column.
    """
    target_semantic = normalize_target_semantic(
        (extract_target or {}).get("semantic_type") if extract_target else semantic_type
    )
    if target_semantic not in TRANSFORM_SEMANTICS and semantic_type not in TRANSFORM_SEMANTICS:
        return {
            "ok": False,
            "unsupported": True,
            "llm_unavailable": False,
            "explanation": f"{semantic_type} cannot be transformed into a Core numeric dimension.",
            "rule": None,
        }
    effective_semantic = target_semantic if extract_target else semantic_type
    if analysis_tokens is not None:
        missing_defaults = [str(x) for x in (analysis_tokens.get("missing") or [""])]
        review_defaults = [str(x) for x in (analysis_tokens.get("review") or [])]
        token_constraints = [
            "missing_tokens and review_tokens in rule_shape were chosen by schema analysis from a scan of the whole column. Return them unchanged.",
            "A cell that contains a review token must not become an exact number.",
        ]
    else:
        missing_defaults, review_defaults = default_token_lists(
            dataset_description, description, column, samples, labels
        )
        token_constraints = [
            "missing_tokens apply before every op; list the whole-cell placeholders that appear in raw_samples or column_labels.",
            "Words that make a number approximate or a bound must stay in review_tokens and must not become exact numbers.",
        ]
    locale_constraints = [
        *token_constraints,
        "For a number next to a unit or label, use extract_number_near_label with params.label and position before|after.",
        "position=before means the number appears BEFORE the label; position=after means the label comes first.",
        "params.label must be copied character for character from raw_samples, in the samples' own language.",
        "Infer position from raw_samples.",
        "Only use parse_chinese_ratio when raw_samples are Chinese elevator/household ratio phrases (N梯M户); it needs an explicit mode.",
    ]
    prompt = {
        "task": "Propose one transformation rule. Do not invent cell values.",
        "column": column,
        "semantic_type": effective_semantic,
        "unit": unit or ((extract_target or {}).get("unit") if extract_target else ""),
        "column_description": description,
        "dataset_description": dataset_description,
        "raw_samples": samples[:12],
        "column_labels": _distinct_labels(labels or samples)[:80],
        "allowed_ops": sorted(OPS),
        "rule_shape": {
            "op": "extract_number|extract_number_near_label|map_values|ordinal_map|identity|mark_missing|parse_chinese_ratio",
            "params": {},
            "missing_tokens": missing_defaults,
            "review_tokens": review_defaults,
            "explanation": "short reason",
        },
        "constraints": [
            "Return JSON only.",
            "Never emit Python or JavaScript.",
            *locale_constraints,
            "For ordinal_map, prefer proposing op/params.extract and tokens; levels order is set separately in Configure and must not be your focus. If you include levels, keep the given column_labels order.",
            "If a cell contains several facts, extract ONLY the chosen_target. One rule yields one numeric.",
            "If no allowed op fits, return {\"unsupported\": true, \"explanation\": \"...\"}.",
        ],
    }
    extracted_labels = _distinct_labels(
        (extract_target or {}).get("extracted_labels") or []
    )
    preferred_extract = str((extract_target or {}).get("extract_mode") or "") or None
    if extract_target:
        prompt["chosen_target"] = {
            "key": extract_target.get("key"),
            "label": extract_target.get("label"),
            "semantic_type": extract_target.get("semantic_type"),
            "unit": extract_target.get("unit") or "",
            "description": extract_target.get("description") or "",
            "examples": extract_target.get("examples") or [],
            "extracted_labels": extracted_labels[:80],
            "extract_mode": preferred_extract or "none",
        }
        prompt["constraints"].append(
            "Honor chosen_target exactly. Do not extract a different fact from the same cell."
        )
        if extracted_labels:
            prompt["column_labels"] = extracted_labels[:80]
            prompt["constraints"].append(
                "For ordinal_map, params.levels MUST use chosen_target.extracted_labels only "
                "(already extracted categories). Do not put raw composite cell text into levels."
            )
            if preferred_extract == "before_paren":
                prompt["constraints"].append(
                    "Set ordinal_map.params.extract to before_paren so raw cells like "
                    "中层（共19层） map via the band label 中层."
                )
    try:
        from openai import OpenAI

        api_key = (
            os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GLEAM_API_KEY")
        )
        base_url = os.environ.get(
            "OPENAI_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=45.0)
        resp = client.chat.completions.create(
            model=os.environ.get("TRANSFORM_LLM_MODEL", "qwen-plus"),
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "You output one JSON object describing a whitelist transform rule.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        )
        text = resp.choices[0].message.content or ""
    except Exception as exc:
        return {
            "ok": False,
            "unsupported": False,
            "llm_unavailable": True,
            "explanation": f"LLM suggestion is unavailable ({exc}). You can still write the rule by hand.",
            "rule": None,
        }
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {
            "ok": False,
            "unsupported": True,
            "llm_unavailable": False,
            "explanation": "LLM did not return a JSON rule. Edit a rule manually.",
            "rule": None,
        }
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {
            "ok": False,
            "unsupported": True,
            "llm_unavailable": False,
            "explanation": "LLM JSON could not be parsed. Edit a rule manually.",
            "rule": None,
        }
    column_labels = extracted_labels or _distinct_labels(labels or samples)
    labels_already_extracted = bool(extracted_labels)
    if (
        payload.get("unsupported")
        and effective_semantic == "ordinal"
        and len(column_labels) >= 2
    ):
        payload = {
            "op": "ordinal_map",
            "params": {
                "extract": preferred_extract
                if preferred_extract in ("none", "before_paren")
                else "none",
                "levels": [],
            },
            "missing_tokens": missing_defaults,
            "review_tokens": [],
            "explanation": "Ordinal levels taken from this column's categories. Review the order before running.",
        }
    elif payload.get("unsupported"):
        return {
            "ok": False,
            "unsupported": True,
            "llm_unavailable": False,
            "explanation": str(payload.get("explanation") or "Unsupported — no whitelist rule fits."),
            "rule": None,
        }
    # When extracting an ordinal band from compound text, keep extract mode from the target.
    if extract_target and payload.get("op") == "ordinal_map":
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        mode = preferred_extract if preferred_extract in ("none", "before_paren") else None
        if mode:
            params = {**params, "extract": mode}
        elif params.get("extract") not in ("none", "before_paren"):
            params = {**params, "extract": "none"}
        payload = {**payload, "params": params}
    payload = complete_suggested_rule(
        payload,
        column_labels if payload.get("op") == "ordinal_map" else labels,
        labels_already_extracted=labels_already_extracted
        and payload.get("op") == "ordinal_map",
        preferred_extract=preferred_extract,
    )
    payload = complete_near_label_rule(
        payload,
        extract_target=extract_target,
        samples=list(samples or []) + list(labels or []),
    )
    if analysis_tokens is not None:
        # Data-checked tokens from schema analysis win over whatever the rule LLM echoed.
        payload["missing_tokens"] = list(missing_defaults)
        payload["review_tokens"] = list(review_defaults)
    else:
        if payload.get("missing_tokens") is None:
            payload["missing_tokens"] = missing_defaults
        if payload.get("review_tokens") is None:
            payload["review_tokens"] = review_defaults
    try:
        rule = validate_rule(payload)
    except ValueError as exc:
        return {
            "ok": False,
            "unsupported": True,
            "llm_unavailable": False,
            "explanation": f"Unsupported — {exc}",
            "rule": None,
        }
    return {
        "ok": True,
        "unsupported": False,
        "llm_unavailable": False,
        "explanation": rule["explanation"],
        "rule": rule,
    }


def new_attempt_id() -> str:
    return "att_" + uuid.uuid4().hex[:10]


def empty_column_slot() -> dict:
    return {
        "draft": None,
        "attempts": [],
        "accepted": None,
        "review_hint": None,
    }
