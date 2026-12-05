"""
LLM Schema Analysis and duplicate attribute check.

Suggestions only — never mutate raw cells. Floor/domain regex is not used here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from typing import Any


ALLOWED_EXTRACT_SEMANTICS = {"numeric", "binary", "ordinal"}

# Bump when the analysis output shape changes so cached analyses are recomputed.
ANALYSIS_VERSION = 2

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_FRAGMENT_SPLIT_RE = re.compile(r"[\s,，、。;；:：/|()（）\[\]【】·]+")
_MAX_TOKEN_LEN = 12
# A review token that hits nearly every cell is a unit/label, not a hedge.
_REVIEW_COVERAGE_LIMIT = 0.8


def column_token_evidence(values, *, max_placeholders: int = 20, max_fragments: int = 16) -> dict:
    """Scan one full raw column for what the LLM needs to pick tokens from.

    placeholder_candidates: short whole cells without digits (possible "no data" markers).
    number_context: words/affixes that sit next to numbers (possible hedges, bounds, units).
    Counts are cell counts over the whole column, not over the preview samples.
    """
    cells: Counter = Counter()
    rows = 0
    empty = 0
    for value in values:
        rows += 1
        if value is None or (isinstance(value, float) and value != value):
            empty += 1
            continue
        text = str(value).strip()
        if not text:
            empty += 1
            continue
        cells[text] += 1
    placeholders = [
        (text, count)
        for text, count in cells.most_common()
        if len(text) <= 24 and not any(ch.isdigit() for ch in text)
    ]
    # Many distinct digit-free cells means a name-like column; keep only the most frequent.
    if len(placeholders) > 50:
        placeholders = placeholders[:8]
    fragments: Counter = Counter()
    fragment_example: dict[str, str] = {}
    for text, count in cells.items():
        if len(text) > 40 or not any(ch.isdigit() for ch in text):
            continue
        stripped = _NUMBER_RE.sub(" ", text)
        for frag in set(_FRAGMENT_SPLIT_RE.split(stripped)):
            frag = frag.strip()
            if not frag or len(frag) > _MAX_TOKEN_LEN:
                continue
            fragments[frag] += count
            fragment_example.setdefault(frag, text)
    return {
        "rows": rows,
        "empty": empty,
        "distinct": len(cells),
        "placeholder_candidates": [
            {"value": text, "count": count} for text, count in placeholders[:max_placeholders]
        ],
        "number_context": [
            {"token": frag, "count": count, "example": fragment_example[frag]}
            for frag, count in fragments.most_common(max_fragments)
        ],
        "cells": cells,
    }


def _clean_token_list(raw: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        token = str(item if item is not None else "").strip()
        if token and token not in out:
            out.append(token)
    return out


def _lexicon_tokens() -> tuple[list[str], list[str]]:
    from structure import dataset_transform as dt

    missing = [*dt.DEFAULT_MISSING_TOKENS_ZH, *dt.DEFAULT_MISSING_TOKENS_EN]
    review = [*dt.DEFAULT_REVIEW_TOKENS, *dt.DEFAULT_REVIEW_TOKENS_EN]
    return [t for t in missing if t], [t for t in review if t]


def resolve_column_tokens(
    evidence: dict | None,
    *,
    missing: Any = None,
    review: Any = None,
    use_lexicon: bool = False,
) -> dict:
    """Keep only tokens that really occur in this column, with their cell counts.

    use_lexicon=True is the no-LLM fallback: the generic word lists are filtered
    down to the entries that are present in the column data.
    """
    cells: Counter = (evidence or {}).get("cells") or Counter()
    non_empty = sum(cells.values())
    if use_lexicon:
        missing_candidates, review_candidates = _lexicon_tokens()
    else:
        missing_candidates = _clean_token_list(missing)
        review_candidates = _clean_token_list(review)
    missing_out: list[str] = []
    missing_counts: dict[str, int] = {}
    for token in missing_candidates:
        count = int(cells.get(token, 0))
        if count <= 0:
            continue
        missing_out.append(token)
        missing_counts[token] = count
    review_out: list[str] = []
    review_counts: dict[str, int] = {}
    for token in review_candidates:
        if len(token) > _MAX_TOKEN_LEN or token.replace(".", "").isdigit():
            continue
        count = sum(n for text, n in cells.items() if token in text)
        if count <= 0:
            continue
        if non_empty and count / non_empty > _REVIEW_COVERAGE_LIMIT:
            continue
        review_out.append(token)
        review_counts[token] = int(count)
    # Empty cells are always missing.
    missing_out.append("")
    return {
        "missing_tokens": missing_out,
        "review_tokens": review_out,
        "token_counts": {"missing": missing_counts, "review": review_counts},
        "tokens_source": "data_lexicon" if use_lexicon else "ai_analysis",
        "column_stats": {
            "rows": int((evidence or {}).get("rows") or 0),
            "empty": int((evidence or {}).get("empty") or 0),
            "distinct": int((evidence or {}).get("distinct") or 0),
        },
    }


def _clean_guidance(raw: Any) -> dict:
    src = raw if isinstance(raw, dict) else {}
    return {
        "convert": str(src.get("convert") or "").strip()[:400],
        "tokens": str(src.get("tokens") or "").strip()[:400],
    }


def _llm_client(timeout: float = 90.0):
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
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def _chat_json(system: str, user_payload: dict, *, timeout: float = 90.0) -> dict:
    client = _llm_client(timeout)
    resp = client.chat.completions.create(
        model=os.environ.get("TRANSFORM_LLM_MODEL", "qwen-plus"),
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise ValueError("LLM returned an empty response")
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("LLM did not return JSON")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned invalid JSON: {e}") from e


def analysis_cache_key(
    *,
    file_sha256: str,
    dataset_description: str,
    columns: list[dict],
    samples_by_column: dict[str, list[str]],
) -> str:
    payload = {
        "version": ANALYSIS_VERSION,
        "sha256": file_sha256 or "",
        "description": dataset_description or "",
        "columns": [
            {
                "name": c.get("name"),
                "semantic_type": c.get("semantic_type"),
                "description": c.get("description") or "",
                "unit": c.get("unit") or "",
                "samples": (samples_by_column.get(c.get("name")) or [])[:8],
            }
            for c in columns
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _clean_target(raw: Any, column: str) -> dict | None:
    if not isinstance(raw, dict):
        return None
    key = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw.get("key") or "").strip()).strip("_").lower()
    label = str(raw.get("label") or key or "").strip()
    if not key or not label:
        return None
    semantic = str(raw.get("semantic_type") or "numeric").strip()
    if semantic not in ALLOWED_EXTRACT_SEMANTICS:
        semantic = "numeric"
    examples = []
    for ex in raw.get("examples") or []:
        if not isinstance(ex, dict):
            continue
        examples.append(
            {
                "raw": str(ex.get("raw") or "")[:120],
                "expected": str(ex.get("expected") if ex.get("expected") is not None else "")[:80],
            }
        )
        if len(examples) >= 4:
            break
    return {
        "key": key[:64],
        "label": label[:80],
        "semantic_type": semantic,
        "unit": str(raw.get("unit") or "")[:40],
        "description": str(raw.get("description") or "")[:300],
        "how": str(raw.get("how") or "").strip()[:400],
        "examples": examples,
        "source_column": column,
    }


_SUGGESTION_KINDS = {"convert", "split", "text", "none"}
_SUGGESTED_SEMANTICS = {
    "numeric",
    "binary",
    "ordinal",
    "nominal",
    "free_text",
    "datetime",
    "identifier",
    "text",
}


def _normalize_suggestion(item: dict, targets: list[dict]) -> tuple[str, str]:
    """Return (suggestion_kind, suggested_semantic)."""
    raw_kind = str(item.get("suggestion") or item.get("suggestion_kind") or "").strip().lower()
    raw_sem = str(
        item.get("suggested_semantic")
        or item.get("suggested_semantic_type")
        or item.get("convert_to")
        or ""
    ).strip().lower()
    if raw_sem in ("date", "date_time", "date-time", "timestamp"):
        raw_sem = "datetime"
    if raw_sem == "text":
        raw_sem = "free_text"
    if raw_kind == "text" or raw_sem in ("free_text", "text"):
        # Name / address / phone / URL style fields that stay descriptive.
        if raw_kind in ("", "none", "text") or not targets:
            return "text", "free_text"
    if targets and (raw_kind == "split" or item.get("is_composite") or len(targets) >= 2):
        return "split", raw_sem if raw_sem in _SUGGESTED_SEMANTICS else ""
    if raw_kind == "convert" or raw_sem in ("numeric", "datetime", "binary", "ordinal"):
        if raw_sem not in _SUGGESTED_SEMANTICS or raw_sem in ("free_text", "nominal", "identifier"):
            raw_sem = "numeric" if raw_sem not in ("datetime", "binary", "ordinal") else raw_sem
        return "convert", raw_sem
    if raw_kind in _SUGGESTION_KINDS and raw_kind != "convert":
        return raw_kind, raw_sem if raw_sem in _SUGGESTED_SEMANTICS else ""
    return "none", ""


def _empty_column_analysis(name: str, evidence: dict | None) -> dict:
    return {
        "column": name,
        "suggestion": "none",
        "suggested_semantic": "",
        "is_composite": False,
        "reason": "",
        "extract_targets": [],
        "notes": "",
        "guidance": _clean_guidance(None),
        # No LLM verdict for this column: generic word lists filtered by the column data.
        **resolve_column_tokens(evidence, use_lexicon=True),
    }


def normalize_analysis_payload(
    payload: dict,
    column_names: list[str],
    evidence_by_column: dict[str, dict] | None = None,
) -> dict:
    by_name = {str(c): True for c in column_names}
    evidence_by_column = evidence_by_column or {}
    columns_out = {}
    for item in payload.get("columns") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("column") or item.get("name") or "").strip()
        if name not in by_name:
            continue
        targets = []
        seen = set()
        for t in item.get("extract_targets") or []:
            cleaned = _clean_target(t, name)
            if not cleaned or cleaned["key"] in seen:
                continue
            seen.add(cleaned["key"])
            targets.append(cleaned)
        suggestion, suggested_semantic = _normalize_suggestion(item, targets)
        is_composite = suggestion == "split" or (
            bool(item.get("is_composite")) and len(targets) >= 1
        )
        if suggestion != "split":
            targets = []
        columns_out[name] = {
            "column": name,
            "suggestion": suggestion,
            "suggested_semantic": suggested_semantic,
            "is_composite": is_composite,
            "reason": str(item.get("reason") or "")[:400],
            "extract_targets": targets,
            "notes": str(item.get("notes") or "")[:300],
            "guidance": _clean_guidance(item.get("guidance")),
            **resolve_column_tokens(
                evidence_by_column.get(name),
                missing=item.get("missing_tokens"),
                review=item.get("review_tokens"),
            ),
        }
    for name in column_names:
        if name not in columns_out:
            columns_out[name] = _empty_column_analysis(name, evidence_by_column.get(name))
    return {
        "ok": True,
        "columns": columns_out,
        "summary": str(payload.get("summary") or "")[:500],
        "domain": str(payload.get("domain") or "").strip()[:80],
    }


def analyze_schema(
    *,
    dataset_description: str,
    columns: list[dict],
    samples_by_column: dict[str, list[str]],
    evidence_by_column: dict[str, dict] | None = None,
) -> dict:
    """Batch LLM analysis. Returns suggestions only.

    evidence_by_column comes from column_token_evidence() over the full raw
    column. The LLM picks missing/review tokens from it and writes the
    Configure guidance for this dataset's domain; every token is then
    re-checked against the column data in normalize_analysis_payload().
    """
    column_names = [str(c.get("name") or "") for c in columns if c.get("name")]
    evidence_by_column = evidence_by_column or {}

    def _column_prompt(c: dict) -> dict:
        name = c.get("name")
        evidence = evidence_by_column.get(name) or {}
        return {
            "name": name,
            "semantic_type": c.get("semantic_type"),
            "description": c.get("description") or "",
            "unit": c.get("unit") or "",
            "samples": (samples_by_column.get(name) or [])[:10],
            "full_column_scan": {
                "rows": evidence.get("rows") or 0,
                "empty_cells": evidence.get("empty") or 0,
                "distinct_values": evidence.get("distinct") or 0,
                "placeholder_candidates": evidence.get("placeholder_candidates") or [],
                "number_context": evidence.get("number_context") or [],
            },
        }

    prompt = {
        "task": (
            "For each column, suggest how it should appear in schema review: "
            "convert to a typed attribute, split into multiple facts, mark as plain text, or leave empty. "
            "Also decide, from the full-column scan, which cells mean 'no data' and which words make a "
            "number approximate, and write short conversion guidance for this dataset's domain."
        ),
        "dataset_description": dataset_description,
        "columns": [_column_prompt(c) for c in columns],
        "transform_operations": {
            "Extract number": "first number in the cell, or the number inside parentheses",
            "Extract number near label": "the number directly before or after a given label",
            "Map values": "category label -> number",
            "Ordinal map": "ordered category labels -> rank score",
            "Identity": "cell is already a plain number",
        },
        "output_shape": {
            "domain": "2-4 words naming what the rows describe",
            "summary": "short overview",
            "columns": [
                {
                    "column": "name",
                    "suggestion": "convert|split|text|none",
                    "suggested_semantic": "numeric|datetime|binary|ordinal|free_text|",
                    "is_composite": False,
                    "reason": "why",
                    "extract_targets": [
                        {
                            "key": "snake_case_english_id",
                            "label": "short name of this one fact",
                            "semantic_type": "numeric|binary|ordinal",
                            "unit": "",
                            "description": "",
                            "how": "which transform operation and settings read this fact, quoting one sample cell",
                            "examples": [
                                {"raw": "a cell copied from samples", "expected": "the one fact for this target"}
                            ],
                        }
                    ],
                    "missing_tokens": ["whole-cell placeholders copied from placeholder_candidates"],
                    "review_tokens": ["hedge/bound words copied from number_context or samples"],
                    "guidance": {
                        "convert": "how to turn this column's cells into a number or level",
                        "tokens": "why these missing/review tokens, or why none are needed",
                    },
                    "notes": "",
                }
            ],
        },
        "constraints": [
            "Return JSON only.",
            "suggestion=convert when the column should become numeric/datetime/binary/ordinal for preference or time use. Set suggested_semantic accordingly.",
            (
                "suggestion=split when one cell encodes two or more independent facts. "
                "Copy extract_targets.examples.raw from the provided samples; do not switch language "
                "or borrow examples from another domain. Fill extract_targets; is_composite=true."
            ),
            "suggestion=text for names, addresses, phones, URLs, free remarks that are not preference dimensions.",
            "suggestion=none when the current semantic type is already fine and no split/convert is needed. Leave extract_targets=[].",
            "Do not invent facts that are not visible in samples.",
            "Do not emit executable code.",
            "extract_targets keys must be snake_case English identifiers; only used when suggestion=split.",
            "extract_targets labels, descriptions, and example raw strings must match the language of the column samples.",
            (
                "missing_tokens: whole-cell values that mean the fact is absent or not provided. "
                "Copy them character for character from placeholder_candidates. A real category is "
                "never a missing token. Return [] when the column has none; do not add generic "
                "placeholders that are not in the scan."
            ),
            (
                "review_tokens: words or symbols that make a number approximate, a lower/upper bound, "
                "or a range, so it must not be stored as an exact value. Copy them from number_context "
                "tokens or samples exactly as written. Units, counters, and field labels are not review "
                "tokens. Return [] for category columns and when the scan shows no such wording."
            ),
            (
                "guidance.convert and guidance.tokens: at most 35 words each, written in English for the "
                "person configuring this column. Name the transform operation to use and quote real cells "
                "from this column verbatim in their original language. A review token means the cell is "
                "Needs Review and is not stored as an exact number. Leave both empty for text, "
                "identifier, and datetime columns."
            ),
            "extract_targets.how: at most 30 words, in English, quoting a real cell and the label next to the wanted number or the category to keep.",
            "Cover every listed column name exactly once.",
        ],
    }
    try:
        payload = _chat_json(
            "You analyze tabular schemas for convert / split / text suggestions and per-column "
            "missing/review tokens. Output one JSON object.",
            prompt,
            timeout=240.0,
        )
    except Exception as exc:
        return {
            "ok": False,
            "llm_unavailable": True,
            "explanation": f"Schema analysis unavailable ({exc}). You can still configure transforms manually.",
            "columns": {
                name: _empty_column_analysis(name, evidence_by_column.get(name))
                for name in column_names
            },
            "summary": "",
            "domain": "",
        }
    normalized = normalize_analysis_payload(payload, column_names, evidence_by_column)
    normalized["llm_unavailable"] = False
    return normalized


def duplicate_check_cache_key(attributes: list[dict]) -> str:
    payload = [
        {
            "id": a.get("attribute_id") or a.get("name"),
            "name": a.get("name"),
            "source_column": a.get("source_column") or "",
            "semantic_type": a.get("semantic_type"),
            "description": a.get("description") or "",
            "extract_target_key": a.get("extract_target_key") or "",
            "included": bool(a.get("included", True)),
        }
        for a in attributes
        if a.get("included", True)
    ]
    payload.sort(key=lambda x: str(x.get("id") or ""))
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def deterministic_duplicate_conflicts(attributes: list[dict]) -> list[dict]:
    """Programmatic blocks: same display name, or same source+target key twice."""
    included = [a for a in attributes if a.get("included", True)]
    conflicts = []
    by_name: dict[str, list[str]] = {}
    by_src_target: dict[str, list[str]] = {}
    for a in included:
        aid = str(a.get("attribute_id") or a.get("name") or "")
        name = str(a.get("name") or "").strip().lower()
        if name:
            by_name.setdefault(name, []).append(aid)
        src = str(a.get("source_column") or "")
        key = str(a.get("extract_target_key") or "")
        if src and key:
            by_src_target.setdefault(f"{src}::{key}", []).append(aid)
    for name, ids in by_name.items():
        if len(ids) > 1:
            conflicts.append(
                {
                    "severity": "error",
                    "code": "duplicate_attribute_name",
                    "attribute_ids": ids,
                    "message": f"Included attributes share the same name '{name}'. Rename or exclude one.",
                    "suggestion": "Keep one attribute or rename a derived attribute.",
                }
            )
    for key, ids in by_src_target.items():
        if len(ids) > 1:
            conflicts.append(
                {
                    "severity": "error",
                    "code": "duplicate_derivation_target",
                    "attribute_ids": ids,
                    "message": f"Same extract target created twice ({key}).",
                    "suggestion": "Remove the extra derivation.",
                }
            )
    return conflicts


def check_semantic_duplicates(*, attributes: list[dict], dataset_description: str) -> dict:
    included = [a for a in attributes if a.get("included", True)]
    hard = deterministic_duplicate_conflicts(attributes)
    prompt = {
        "task": "Find semantically duplicate attributes among the included set.",
        "dataset_description": dataset_description,
        "attributes": [
            {
                "attribute_id": a.get("attribute_id") or a.get("name"),
                "name": a.get("name"),
                "kind": a.get("kind") or "source",
                "source_column": a.get("source_column") or "",
                "extract_target_key": a.get("extract_target_key") or "",
                "semantic_type": a.get("semantic_type"),
                "unit": a.get("unit") or "",
                "description": a.get("description") or "",
            }
            for a in included
        ],
        "constraints": [
            "Return JSON only: {groups:[{attribute_ids, severity, reason, suggestion}]}",
            "severity error = clearly the same fact twice; warning = related but possibly both useful.",
            "A source text column and a number extracted from it are NOT automatically duplicates.",
            "bedroom_count and living_room_count are different — do not mark as duplicate.",
            "Do not delete attributes; only advise.",
        ],
    }
    try:
        payload = _chat_json(
            "You check schema attributes for semantic duplicates. Output one JSON object.",
            prompt,
        )
    except Exception as exc:
        return {
            "ok": True,
            "llm_unavailable": True,
            "explanation": f"Duplicate check LLM unavailable ({exc}). Deterministic checks still applied.",
            "blocking": hard,
            "warnings": [],
            "can_proceed": len(hard) == 0,
        }

    warnings = []
    blocking = list(hard)
    known = {str(a.get("attribute_id") or a.get("name")) for a in included}
    for group in payload.get("groups") or []:
        if not isinstance(group, dict):
            continue
        ids = [str(x) for x in (group.get("attribute_ids") or []) if str(x) in known]
        if len(ids) < 2:
            continue
        severity = str(group.get("severity") or "warning").lower()
        item = {
            "severity": "error" if severity == "error" else "warning",
            "code": "semantic_overlap",
            "attribute_ids": ids,
            "message": str(group.get("reason") or "Possible overlapping attributes.")[:400],
            "suggestion": str(group.get("suggestion") or "")[:300],
        }
        if item["severity"] == "error":
            blocking.append(item)
        else:
            warnings.append(item)
    return {
        "ok": True,
        "llm_unavailable": False,
        "blocking": blocking,
        "warnings": warnings,
        "can_proceed": len(blocking) == 0,
        "summary": str(payload.get("summary") or "")[:400],
    }
