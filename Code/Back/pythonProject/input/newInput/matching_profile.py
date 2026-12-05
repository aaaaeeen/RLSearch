"""
Schema-driven Matching Profile for Step 5 (closed-world entity matching).

The profile answers "which fields identify the SAME entity", which is a different
question from user preference: it never reuses Core / EA / AA weights.

  1. field statistics from the dataset's Core pool (missing rate, unique ratio, ...)
  2. LLM suggestion (weight / independence / conflict rule / text aliases) from the
     confirmed schema context + statistics + a few sample rows / texts
  3. deterministic validation against the statistics (adjustments are recorded)
  4. cached per (schema, pool hash) so the same input yields the same profile

Also provides schema-driven row verbalization, ASCII folding for the GLEAM graph
blocker (its tokenizer drops non-ASCII), and profile-driven field conflict checks.

Keep this module importable without pypinyin / openai (the WSL matcher imports
`build_matching_guide` only).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
PROFILE_VERSION = "matching_profile_v2"

META_COLUMNS = {"id", "entity_id", "source_row", "text_id", "anonymous_text_id", "row_id"}
MATCH_ROLES = ("identity", "discriminative", "supporting", "weak")
CONFLICT_TYPES = ("exact", "numeric", "none")
SEVERITIES = ("hard", "soft")
_ROLE_BASE = {"identity": 3.0, "discriminative": 2.0, "supporting": 1.0, "weak": 0.5}
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_PUNCT_TO_ASCII = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-",
     "\u2212": "-", "\uff5e": "-", "\u301c": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
)
_UNIT_SCALES = (1e-6, 1e-4, 1e-3, 1e-2, 1e2, 1e3, 1e4, 1e6)
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kK](?![a-zA-Z]))?")


# ---------------------------------------------------------------- normalization

def ascii_fold(text: Any) -> str:
    """Lower-cased ASCII form; CJK → space-separated pinyin syllables."""
    if text is None:
        return ""
    s = str(text)
    if _CJK_RE.search(s):
        try:
            from pypinyin import lazy_pinyin
        except ImportError as e:  # pragma: no cover - environment issue
            raise RuntimeError(
                "pypinyin is required to fold CJK text for GLEAM graph blocking "
                "(pip install pypinyin)"
            ) from e
        parts = []
        for tok in lazy_pinyin(s):
            parts.append(f" {tok} " if _is_pinyin_syllable(tok) else tok)
        s = "".join(parts)
    s = unicodedata.normalize("NFKD", s).translate(_PUNCT_TO_ASCII)
    s = s.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", s).strip()


def _is_pinyin_syllable(tok: str) -> bool:
    return bool(tok) and tok.isascii() and tok.isalpha() and len(tok) <= 6


_ALIAS_STOP = {
    "in", "on", "at", "of", "to", "by", "for", "near", "the", "and", "with", "from",
    "located in", "located at", "around", "about", "approx",
}


def _usable_alias(alias: str) -> bool:
    a = ascii_fold(alias)
    core = re.sub(r"[^a-z0-9 ]+", "", a).strip()
    return len(core) >= 3 and not core.replace(" ", "").isdigit() and core not in _ALIAS_STOP


def _is_meta(col: str) -> bool:
    c = str(col)
    return c in META_COLUMNS or c.startswith("_")


def _context_columns(ctx: dict | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c in (ctx or {}).get("columns") or []:
        if isinstance(c, dict) and c.get("name"):
            out[str(c["name"])] = c
    return out


def display_value(value: Any, col_meta: dict | None = None) -> str | None:
    """Readable cell value: confirmed level label for coded ordinals, ints without .0."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    labels = (col_meta or {}).get("value_labels") or {}
    num = pd.to_numeric(value, errors="coerce")
    if labels and not pd.isna(num):
        lab = labels.get(f"{float(num):g}")
        if lab:
            return str(lab)
    if isinstance(value, str):
        v = value.strip()
        return v or None
    if not pd.isna(num):
        f = float(num)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    return str(value).strip() or None


def _field_label(name: str, col_meta: dict | None) -> str:
    return str(name).replace("_", " ")


def verbalize_row(row: Any, profile: dict, ctx: dict | None = None) -> str:
    """'field: value; ...' over the profile fields (highest weight first)."""
    cols = _context_columns(ctx)
    parts = []
    for f in sorted(profile.get("fields") or [], key=lambda x: -float(x.get("weight") or 0)):
        name = f["name"]
        try:
            raw = row[name]
        except (KeyError, IndexError, TypeError):
            continue
        val = display_value(raw, cols.get(name))
        if val is None:
            continue
        unit = str((cols.get(name) or {}).get("unit") or "").strip()
        parts.append(f"{_field_label(name, cols.get(name))}: {val}" + (f" {unit}" if unit else ""))
    return "; ".join(parts)


# ---------------------------------------------------------------- statistics

def field_stats(df: pd.DataFrame, ctx: dict | None = None, *, max_rows: int = 20000) -> dict[str, dict]:
    cols_meta = _context_columns(ctx)
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=0)
    out: dict[str, dict] = {}
    n = len(df)
    for col in df.columns:
        if _is_meta(col):
            continue
        meta = cols_meta.get(str(col)) or {}
        s = df[col]
        disp = s.map(lambda v: display_value(v, meta))
        nonnull = disp.dropna()
        nn = int(len(nonnull))
        num = pd.to_numeric(s, errors="coerce")
        is_coded = bool(meta.get("value_labels"))
        numeric = (not is_coded) and nn > 0 and float(num.notna().sum()) >= 0.95 * nn
        vc = nonnull.value_counts()
        uniq = nonnull.drop_duplicates()
        tok_by_val = {
            v: len(ascii_fold(v).split()) if _CJK_RE.search(str(v)) else len(str(v).split())
            for v in uniq
        }
        tokens = nonnull.map(tok_by_val)
        avg_tok = float(tokens.mean()) if nn else 0.0
        categorical = is_coded or len(vc) <= 50 or (
            len(vc) <= 300 and nn and len(vc) / nn < 0.05 and avg_tok <= 3
        )
        st: dict[str, Any] = {
            "name": str(col),
            "kind": "numeric" if numeric else ("categorical" if categorical else "text"),
            "coded_labels": is_coded,
            "missing_rate": round(1.0 - nn / n, 4) if n else 1.0,
            "n_unique": int(len(vc)),
            "unique_ratio": round(len(vc) / nn, 4) if nn else 0.0,
            "top_share": round(float(vc.iloc[0]) / nn, 4) if nn else 1.0,
            "avg_tokens": round(avg_tok, 2),
            "samples": [str(x) for x in vc.index[:6]],
            "semantic_type": meta.get("semantic_type") or "",
            "description": meta.get("description") or "",
            "unit": meta.get("unit") or "",
        }
        if numeric:
            vals = num.dropna().astype(float)
            st.update(
                {
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "median": float(vals.median()),
                    "integer_valued": bool((vals % 1 == 0).all()),
                }
            )
        if st["kind"] == "categorical":
            st["known_values"] = [str(x) for x in vc.index[:300]]
        out[str(col)] = st
    return out


def _year_like(st: dict) -> bool:
    return (
        st.get("kind") == "numeric"
        and st.get("integer_valued")
        and 1800 <= float(st.get("min", 0)) <= float(st.get("max", 0)) <= 2100
    )


# ---------------------------------------------------------------- heuristic + validation

def heuristic_field(st: dict) -> dict:
    kind = st["kind"]
    if kind == "numeric":
        role = "discriminative" if st["unique_ratio"] > 0.01 else "supporting"
        if _year_like(st):
            conflict = {"type": "numeric", "tolerance": 1, "relative_tolerance": None, "severity": "soft"}
        else:
            conflict = {"type": "numeric", "tolerance": None, "relative_tolerance": 0.05, "severity": "soft"}
    elif kind == "categorical":
        role = "supporting"
        conflict = {"type": "exact", "tolerance": None, "relative_tolerance": None, "severity": "soft"}
    else:
        role = "identity" if st["unique_ratio"] > 0.1 else "supporting"
        conflict = {"type": "exact", "tolerance": None, "relative_tolerance": None, "severity": "soft"}
    return {
        "name": st["name"],
        "match_role": role,
        "weight": _ROLE_BASE[role],
        "independence": st["avg_tokens"] <= 3,
        "conflict": conflict,
        "text_aliases": [st["name"].replace("_", " ")],
        "rationale": "heuristic default from field statistics",
    }


def validate_profile(raw_fields: list[dict], stats: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Apply statistic checks to LLM (or heuristic) suggestions; return fields + adjustments."""
    adjustments: list[dict] = []

    def adj(field: str, rule: str, before: Any, after: Any, reason: str) -> None:
        adjustments.append(
            {"field": field, "rule": rule, "before": before, "after": after, "reason": reason}
        )

    by_name = {str(f.get("name")): f for f in raw_fields if isinstance(f, dict) and f.get("name")}
    fields: list[dict] = []
    for name, st in stats.items():
        f = by_name.get(name)
        if f is None:
            f = heuristic_field(st)
            adj(name, "missing_suggestion", None, "heuristic", "LLM gave no rule for this field")
        f = dict(f)
        f["name"] = name
        role = str(f.get("match_role") or "supporting")
        if role not in MATCH_ROLES:
            adj(name, "role_normalized", role, "supporting", "unknown match_role")
            role = "supporting"
        try:
            w = float(f.get("weight"))
        except (TypeError, ValueError):
            w = _ROLE_BASE[role]
        w = max(w, 0.0)

        # Low discriminating power cannot be an identity key.
        if role == "identity" and st["unique_ratio"] < 0.02 and st["kind"] != "text":
            adj(name, "identity_low_cardinality", role, "supporting",
                f"unique ratio {st['unique_ratio']:.3f} is too low to identify an entity")
            role = "supporting"
        if st["missing_rate"] > 0.3:
            nw = w * (1.0 - st["missing_rate"])
            adj(name, "missing_rate_discount", round(w, 4), round(nw, 4),
                f"missing rate {st['missing_rate']:.0%}")
            w = nw
        if st["top_share"] > 0.9:
            nw = min(w, 0.2)
            if nw != w:
                adj(name, "near_constant_cap", round(w, 4), round(nw, 4),
                    f"top value covers {st['top_share']:.0%} of rows")
            w = nw
        f["match_role"] = role
        f["weight_raw"] = w

        indep = bool(f.get("independence", st["avg_tokens"] <= 3))
        if st["avg_tokens"] <= 1.5 and not indep:
            adj(name, "single_token_independent", indep, True, "single-token values")
            indep = True
        if st["avg_tokens"] > 12 and indep:
            adj(name, "long_text_shared_weight", indep, False,
                f"avg {st['avg_tokens']} tokens; per-token full weight would dominate")
            indep = False
        f["independence"] = indep

        c = dict(f.get("conflict") or {})
        ctype = str(c.get("type") or "none")
        if ctype not in CONFLICT_TYPES:
            ctype = "none"
        if ctype == "numeric" and st["kind"] != "numeric":
            adj(name, "conflict_type", "numeric", "exact", "field is not numeric")
            ctype = "exact"
        if ctype == "exact" and st["kind"] == "numeric":
            adj(name, "conflict_type", "exact", "numeric", "numeric field compared with tolerance")
            ctype = "numeric"
        tol = c.get("tolerance")
        rel = c.get("relative_tolerance")
        if ctype == "numeric":
            try:
                tol = None if tol is None else abs(float(tol))
            except (TypeError, ValueError):
                tol = None
            try:
                rel = None if rel is None else abs(float(rel))
            except (TypeError, ValueError):
                rel = None
            if tol is None and rel is None:
                default = heuristic_field(st)["conflict"]
                tol, rel = default["tolerance"], default["relative_tolerance"]
                adj(name, "tolerance_default", None, tol if tol is not None else rel,
                    "numeric rule without tolerance")
            if st.get("integer_valued") and tol is not None and tol < 1 and rel is None:
                adj(name, "integer_tolerance", tol, 1, "integer field")
                tol = 1
        else:
            tol = rel = None
        sev = str(c.get("severity") or "soft")
        if sev not in SEVERITIES:
            sev = "soft"
        if sev == "hard" and (ctype == "none" or st["missing_rate"] > 0.2):
            adj(name, "hard_to_soft", "hard", "soft",
                "hard conflicts need a comparable rule and a well-populated field")
            sev = "soft"
        f["conflict"] = {"type": ctype, "tolerance": tol, "relative_tolerance": rel, "severity": sev}

        raw_aliases = [str(a).strip() for a in (f.get("text_aliases") or []) if str(a).strip()]
        aliases = [a for a in raw_aliases if _usable_alias(a)]
        if len(aliases) < len(raw_aliases):
            adjustments.append(
                {
                    "field": name,
                    "rule": "alias_filter",
                    "before": raw_aliases,
                    "after": aliases,
                    "reason": "dropped stop words, symbols and bare numbers (they anchor unrelated numbers)",
                }
            )
        base_alias = name.replace("_", " ")
        if base_alias not in aliases:
            aliases.insert(0, base_alias)
        f["text_aliases"] = aliases[:8]
        f["rationale"] = str(f.get("rationale") or "")[:300]
        if st.get("known_values"):
            f["known_values"] = st["known_values"]
        f["year_like"] = _year_like(st)
        fields.append(f)

    total = sum(max(f["weight_raw"], 0.0) for f in fields) or 1.0
    for f in fields:
        f["weight"] = round(max(f.pop("weight_raw"), 0.0) / total, 4)
    floor = 0.01
    for f in fields:
        if f["weight"] < floor:
            adj(f["name"], "weight_floor", f["weight"], floor, "keep every confirmed field in the graph")
            f["weight"] = floor
    total = sum(f["weight"] for f in fields) or 1.0
    for f in fields:
        f["weight"] = round(f["weight"] / total, 4)
    fields.sort(key=lambda x: -x["weight"])
    return fields, adjustments


# ---------------------------------------------------------------- LLM suggestion

_PROFILE_SYSTEM = (
    "You configure entity-resolution (record linkage) for a dataset. The task links a "
    "structured record to the free-text description of the SAME individual entity. "
    "You decide which fields identify an entity, not which fields users prefer. "
    "Return only JSON."
)


def _llm_prompt(ctx: dict, stats: dict[str, dict], sample_rows: list[str], sample_texts: list[str]) -> str:
    fields = []
    for st in stats.values():
        fields.append(
            {
                k: st.get(k)
                for k in (
                    "name", "kind", "semantic_type", "unit", "description", "missing_rate",
                    "n_unique", "unique_ratio", "top_share", "avg_tokens", "samples", "min", "max",
                )
                if st.get(k) not in (None, "", [])
            }
        )
    return (
        f"Dataset: {ctx.get('label') or ctx.get('dataset_id')}\n"
        f"Entity type: {ctx.get('entity_type') or 'unknown'}\n"
        f"Description: {str(ctx.get('description') or '')[:400]}\n\n"
        f"Structured fields (statistics from the cleaned pool):\n{json.dumps(fields, ensure_ascii=False)}\n\n"
        "Sample structured records:\n- " + "\n- ".join(sample_rows) + "\n\n"
        "Sample text descriptions (the other side of the link; may use another language, "
        "transliteration or paraphrase):\n- " + "\n- ".join(t[:400] for t in sample_texts) + "\n\n"
        "For EVERY field return a rule. Return JSON:\n"
        "{\n"
        '  "domain": "<short domain name>",\n'
        '  "entity_noun": "<singular noun for one entity, e.g. listing, property, vehicle>",\n'
        '  "identity_definition": "<one sentence: when are two records the same entity>",\n'
        '  "fields": [\n'
        '    {"name": "<field>", "match_role": "identity|discriminative|supporting|weak",\n'
        '     "weight": <0-1 importance for deciding identity>,\n'
        '     "independence": <true if each token of the value is independently identifying '
        "(short codes, names, years); false if tokens of a long value share the weight>,\n"
        '     "conflict": {"type": "exact|numeric|none", "tolerance": <absolute or null>,\n'
        '                  "relative_tolerance": <fraction or null>, "severity": "hard|soft"},\n'
        '     "text_aliases": ["<words the text uses for this field, any language>"],\n'
        '     "rationale": "<short>"}\n'
        "  ]\n"
        "}\n"
        "Guidance:\n"
        "- Weight = how well the field separates one entity from near-duplicates of the same kind; "
        "high-cardinality specific fields (names, addresses, model codes) usually matter more than "
        "broad categories (city, type).\n"
        "- Do NOT weight by user preference; a field that changes over time (e.g. price) may differ "
        "between records of the same entity, so make it soft with a tolerance.\n"
        "- severity=hard only when a clear disagreement proves different entities.\n"
        "- Use numeric with a tolerance for numbers; exact for categories / names.\n"
    )


def _parse_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    return json.loads(m.group(0) if m else t)


def llm_suggest(
    ctx: dict,
    stats: dict[str, dict],
    sample_rows: list[str],
    sample_texts: list[str],
    *,
    model: str = "qwen-plus",
) -> dict:
    from generate_entity_text import _llm_client

    client, model = _llm_client(model)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _PROFILE_SYSTEM},
            {"role": "user", "content": _llm_prompt(ctx, stats, sample_rows, sample_texts)},
        ],
        temperature=0.0,
        max_tokens=2500,
    )
    usage = getattr(resp, "usage", None)
    out = _parse_json(resp.choices[0].message.content)
    out["_usage"] = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
    return out


# ---------------------------------------------------------------- build / cache

def _schema_key(stats: dict[str, dict], pool_hash: str) -> str:
    sig = json.dumps(
        {
            "version": PROFILE_VERSION,
            "fields": [[k, v["kind"], v["coded_labels"]] for k, v in sorted(stats.items())],
            "pool": pool_hash,
        },
        sort_keys=True,
    )
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def profile_hash(profile: dict) -> str:
    core = {
        "fields": [
            {k: f.get(k) for k in ("name", "match_role", "weight", "independence", "conflict", "text_aliases")}
            for f in profile.get("fields") or []
        ],
        "entity_noun": profile.get("entity_noun"),
        "identity_definition": profile.get("identity_definition"),
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def profile_cache_dir(dataset_id: str) -> Path:
    return HERE / "preprocess_runs" / dataset_id / "matching_profiles"


def build_profile(
    *,
    dataset_id: str,
    pool_df: pd.DataFrame,
    ctx: dict | None,
    sample_texts: list[str],
    pool_hash: str = "",
    use_llm: bool = True,
    force: bool = False,
    model: str = "qwen-plus",
) -> dict:
    """Return a validated profile, reusing the cached one for the same schema + pool."""
    ctx = ctx or {}
    stats = field_stats(pool_df, ctx)
    if not stats:
        raise ValueError("no matchable structured fields (only id/meta columns)")
    key = _schema_key(stats, pool_hash)
    cache = profile_cache_dir(dataset_id) / f"{key}.json"
    if cache.is_file() and not force:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("source") == "llm_validated" or not use_llm:
            cached["cache_hit"] = True
            return cached

    sample_rows = []
    heur = {"fields": [heuristic_field(st) for st in stats.values()]}
    for _, r in pool_df.sample(n=min(5, len(pool_df)), random_state=1).iterrows():
        sample_rows.append(verbalize_row(r, heur, ctx))

    suggestion: dict = {}
    source = "heuristic"
    error = None
    if use_llm:
        try:
            suggestion = llm_suggest(ctx, stats, sample_rows, sample_texts[:3], model=model)
            source = "llm_validated"
        except Exception as e:  # LLM unavailable → reproducible heuristic profile
            error = f"{type(e).__name__}: {e}"
            suggestion = {}
    fields, adjustments = validate_profile(
        suggestion.get("fields") or heur["fields"], stats
    )
    entity_noun = str(suggestion.get("entity_noun") or ctx.get("entity_type") or "entity").strip()
    if entity_noun in ("", "other"):
        entity_noun = "entity"
    profile = {
        "version": PROFILE_VERSION,
        "dataset_id": dataset_id,
        "schema_key": key,
        "core4_pool_hash": pool_hash,
        "source": source,
        "llm_model": model if source == "llm_validated" else None,
        "llm_error": error,
        "llm_usage": suggestion.get("_usage"),
        "domain": str(suggestion.get("domain") or ctx.get("label") or dataset_id),
        "entity_noun": entity_noun,
        "identity_definition": str(
            suggestion.get("identity_definition")
            or f"Two records describe the same individual {entity_noun}."
        ),
        "fields": fields,
        "llm_suggestion_fields": suggestion.get("fields") if source == "llm_validated" else None,
        "validation_adjustments": adjustments,
        "field_stats": stats,
        "independent_of_preference_weights": True,
        "note": (
            "Matching weights decide record identity only; they are not derived from Core, "
            "EA or AA preference weights."
        ),
    }
    profile["profile_hash"] = profile_hash(profile)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    profile["cache_hit"] = False
    return profile


def blocking_weights(profile: dict) -> dict[str, dict]:
    """GLEAM `left_weights`: {column: {weight, independence}} for every left column."""
    return {
        f["name"]: {"weight": float(f["weight"]), "independence": bool(f["independence"])}
        for f in profile.get("fields") or []
    }


# ---------------------------------------------------------------- LLM matching guide

def build_matching_guide(profile: dict) -> str:
    """System guide for the GLEAM selector, generated from the profile (no vehicle rules)."""
    noun = profile.get("entity_noun") or "entity"
    fields = profile.get("fields") or []
    lines = [
        f"You are an entity resolution model for {profile.get('domain') or 'this dataset'}. Decide whether a "
        f"candidate TEXT description refers to the SAME individual {noun} as the structured record.",
        f"Identity: {profile.get('identity_definition')}",
        "",
        "## Same entity ≠ similar entity",
        "- Matching decides identity, not preference or overall similarity.",
        "- Agreement only on broad fields is not enough when several candidates share them.",
        "- The text may express structured values in another language, transliteration, "
        "abbreviation or paraphrase; treat equivalent expressions as agreement.",
        "",
        "## Field rules (dataset matching profile, most decisive first)",
    ]
    for f in fields:
        c = f.get("conflict") or {}
        rule = ""
        if c.get("type") == "numeric":
            if c.get("tolerance") is not None:
                rule = f"numeric, agree within ±{c['tolerance']:g}"
            elif c.get("relative_tolerance") is not None:
                rule = f"numeric, agree within ±{float(c['relative_tolerance']) * 100:g}%"
            else:
                rule = "numeric"
        elif c.get("type") == "exact":
            rule = "same value / name"
        else:
            rule = "context only"
        sev = (
            "a clear contradiction means a different entity (is_match=false)"
            if c.get("severity") == "hard"
            else "disagreement lowers confidence but does not alone reject"
        )
        lines.append(
            f"- {f['name']} (role={f.get('match_role')}, weight={float(f.get('weight') or 0):.2f}): {rule}; {sev}."
        )
    lines += [
        "",
        "## Decision policy (is_match + confidence)",
        "1. Prefer agreement on the highest-weight fields that the text mentions.",
        "2. A clear contradiction on a hard field → is_match=false.",
        "3. Only weak / broad agreement, or several near-duplicate candidates equally plausible → you MAY "
        "still pick the single best candidate as is_match=true, but keep confidence LOW (well below 0.75). "
        "Do NOT force is_match=false solely because clues are incomplete.",
        "4. Several agreeing decisive fields → is_match=true with higher confidence.",
        "5. Prefer at most ONE true match among candidates.",
        "6. Always return confidence in [0,1]. Use confidence >= 0.75 only for clear strong matches.",
        "",
        "## Output completeness (required)",
        "You MUST return exactly one JSON object for EVERY candidate_id in the input list.",
        "Do not omit any candidate. Missing candidates will be treated as non-matches.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- conflict checks

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "single": 1, "double": 2, "twin": 2,
}
_NUMWORD_RE = re.compile(r"(?<![a-z])(" + "|".join(_NUMBER_WORDS) + r")(?![a-z])")
_RANGE_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kK](?![a-zA-Z]))?\s*(?:-|to)\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kK](?![a-zA-Z]))?"
)
_ANCHOR_WINDOW = 30
_UPPER_RE = re.compile(r"\b(under|below|less than|up to|within|max(imum)?)\W*$")
_LOWER_RE = re.compile(r"\b(over|above|more than|at least|from|min(imum)?)\W*$")


def _num_value(raw: str, k: str | None) -> tuple[float, float]:
    raw = raw.replace(",", "")
    v = float(raw)
    if not k:
        return v, 0.0
    step = 10 ** -len(raw.split(".")[1]) if "." in raw else 1
    # 'k' figures are coarse bands in listing prose ('around the 5k range' for 6.5k)
    return v * 1000.0, max(500.0 * step, 0.35 * v * 1000.0)


def _numbers(text: str) -> list[tuple[float, float, int, float]]:
    """(low, high, position, rounding slack). Ranges like '12k-15k' keep both ends;
    '15k' is rounded to the nearest thousand; 'three' counts as 3."""
    out = []
    covered: set[int] = set()
    for m in _RANGE_RE.finditer(text):
        lo, s1 = _num_value(m.group(1), m.group(2) or m.group(4))
        hi, s2 = _num_value(m.group(3), m.group(4))
        if lo <= hi:
            out.append((lo, hi, m.start(), max(s1, s2)))
            covered.update(range(m.start(), m.end()))
    for m in _NUM_RE.finditer(text):
        if m.start() in covered:
            continue
        v, sl = _num_value(m.group(1), m.group(2))
        lo, hi = v, v
        before = text[max(0, m.start() - 14) : m.start()]
        after = text[m.end() : m.end() + 6]
        if _UPPER_RE.search(before):
            lo = 0.0
        elif _LOWER_RE.search(before) or after.lstrip("+ -").startswith("plus") or after.startswith("+"):
            hi = float("inf")
        out.append((lo, hi, m.start(), sl))
    for m in _NUMWORD_RE.finditer(text):
        v = float(_NUMBER_WORDS[m.group(1)])
        out.append((v, v, m.start(), 0.0))
    return out


def _alias_positions(text: str, aliases: list[str]) -> list[int]:
    pos = []
    for a in aliases:
        fa = ascii_fold(a)
        if not fa:
            continue
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(fa), text):
            pos.append(m.start())
            pos.append(m.end())
    return pos


def _anchor_numbers(profile: dict, text_folded: str, nums: list) -> dict[str, list]:
    """Assign each number to the numeric field whose alias is nearest (within a short window)."""
    alias_pos = {
        f["name"]: _alias_positions(text_folded, f.get("text_aliases") or [])
        for f in profile.get("fields") or []
        if (f.get("conflict") or {}).get("type") == "numeric" and not f.get("year_like")
    }
    out: dict[str, list] = {n: [] for n in alias_pos}
    for lo, hi, p, sl in nums:
        best, best_d = None, _ANCHOR_WINDOW + 1
        for name, poss in alias_pos.items():
            for a in poss:
                d = abs(p - a)
                if d < best_d:
                    best, best_d = name, d
        if best is not None:
            out[best].append((lo, hi, sl))
    return out


def _contains_word(text_pad: str, value: str) -> bool:
    return bool(value) and f" {value} " in text_pad


def _fold_value(v: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", ascii_fold(v)).strip()


def _prefix_overlap(a: str, b: str) -> bool:
    """Tokens share a stem ('semi auto' vs 'semi automatic', 'auto' vs 'automatic')."""
    ta = [t for t in a.split() if len(t) >= 3]
    tb = [t for t in b.split() if len(t) >= 3]
    return any(x.startswith(y) or y.startswith(x) for x in ta for y in tb)


def _within(lo: float, hi: float, target: float, limit: float) -> bool:
    return lo - limit - 1e-9 <= target <= hi + limit + 1e-9


def field_evidence(
    field: dict,
    left_value: Any,
    text_folded: str,
    *,
    nums: list | None = None,
    anchored: list | None = None,
    left_folded_all: str = "",
) -> str | None:
    """'agree' | 'conflict' | None for one profile field against one (ascii-folded) text."""
    c = field.get("conflict") or {}
    ctype = c.get("type")
    if ctype == "none" or left_value is None:
        return None
    if ctype == "numeric":
        lv = pd.to_numeric(left_value, errors="coerce")
        if pd.isna(lv):
            return None
        lv = float(lv)
        tol = c.get("tolerance")
        rel = c.get("relative_tolerance")
        limit = tol if tol is not None else abs(lv) * float(rel or 0.05)
        if nums is None:
            nums = _numbers(text_folded)
        if field.get("year_like"):
            years = [(lo, hi) for lo, hi, _, sl in nums if 1800 <= lo <= hi <= 2100 and float(lo).is_integer() and not sl]
            if any(_within(lo, hi, lv, limit) for lo, hi in years):
                return "agree"
            return "conflict" if years else None
        if anchored is None:
            anchored = _anchor_numbers({"fields": [field]}, text_folded, nums).get(field["name"], [])
        if any(_within(lo, hi, lv, limit + sl) for lo, hi, sl in anchored):
            return "agree"
        # units may differ between table and text (e.g. 128 [10k CNY] vs 1.28 million)
        if any(
            _within(lo, hi, lv * s, limit * s + sl) for lo, hi, sl in anchored for s in _UNIT_SCALES
        ):
            return "agree"
        if anchored:
            return "conflict"
        if any(_within(lo, hi, lv, limit + sl) for lo, hi, _, sl in nums):
            return "agree"
        return None

    lval = _fold_value(str(left_value))
    if not lval:
        return None
    pad = f" {re.sub(r'[^a-z0-9 ]+', ' ', text_folded)} "
    pad = re.sub(r"\s+", " ", pad)
    toks = [t for t in lval.split() if len(t) >= 2]
    if len(toks) > 3:
        hit = sum(1 for t in toks if f" {t} " in pad)
        return "agree" if hit / len(toks) >= 0.5 else None
    if _contains_word(pad, lval) or (
        " " in lval and _contains_word(pad, lval.replace(" ", ""))
    ):
        return "agree"
    known = field.get("known_values") or []
    if known and len(known) <= 300:
        for kv in known:
            fk = _fold_value(kv)
            if not fk or fk == lval or len(fk.replace(" ", "")) < 3 or _prefix_overlap(fk, lval):
                continue
            # the record itself mentions it elsewhere (e.g. a city name inside the address)
            if left_folded_all and (
                _contains_word(left_folded_all, fk) or _contains_word(left_folded_all, fk.replace(" ", ""))
            ):
                continue
            if _contains_word(pad, fk) or (" " in fk and _contains_word(pad, fk.replace(" ", ""))):
                return "conflict"
    return None


def evaluate_pair(
    profile: dict, left: dict, text: str = "", *, folded: str | None = None
) -> tuple[list[str], list[str], float]:
    """Return (conflicts, agreements, penalty) for a candidate pair."""
    if folded is None:
        folded = ascii_fold(text)
    conflicts: list[str] = []
    agrees: list[str] = []
    penalty = 0.0
    nums = _numbers(folded)
    anchors = _anchor_numbers(profile, folded, nums)
    vals = {}
    for f in profile.get("fields") or []:
        v = left.get(f["name"])
        vals[f["name"]] = None if v is None or (isinstance(v, float) and pd.isna(v)) else v
    left_all = " " + " ".join(_fold_value(str(v)) for v in vals.values() if v is not None) + " "
    left_all = re.sub(r"\s+", " ", left_all)
    for f in profile.get("fields") or []:
        ev = field_evidence(
            f,
            vals[f["name"]],
            folded,
            nums=nums,
            anchored=anchors.get(f["name"]),
            left_folded_all=left_all,
        )
        if ev == "agree":
            agrees.append(f["name"])
        elif ev == "conflict":
            conflicts.append(f"{f['name']}_conflict")
            w = float(f.get("weight") or 0)
            if (f.get("conflict") or {}).get("severity") == "hard":
                penalty += min(0.30, 0.10 + 0.6 * w)
            else:
                penalty += min(0.15, 0.05 + 0.3 * w)
    return conflicts, agrees, penalty


def load_profile(pilot_dir: Path) -> dict | None:
    p = Path(pilot_dir) / "matching_profile.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_for_ui(profile: dict) -> dict:
    return {
        "profile_hash": profile.get("profile_hash"),
        "schema_key": profile.get("schema_key"),
        "source": profile.get("source"),
        "llm_model": profile.get("llm_model"),
        "llm_error": profile.get("llm_error"),
        "domain": profile.get("domain"),
        "entity_noun": profile.get("entity_noun"),
        "identity_definition": profile.get("identity_definition"),
        "fields": [
            {
                k: f.get(k)
                for k in ("name", "match_role", "weight", "independence", "conflict", "text_aliases", "rationale")
            }
            | {
                "missing_rate": (profile.get("field_stats") or {}).get(f["name"], {}).get("missing_rate"),
                "unique_ratio": (profile.get("field_stats") or {}).get(f["name"], {}).get("unique_ratio"),
            }
            for f in profile.get("fields") or []
        ],
        "validation_adjustments": profile.get("validation_adjustments") or [],
        "independent_of_preference_weights": True,
    }
