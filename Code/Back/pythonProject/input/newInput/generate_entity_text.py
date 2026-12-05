"""
Generate synthetic unstructured vehicle descriptions (listing-style + soft aspects).

Design (v3):
  - ~70% entities get text; soft aspects 1–3; coarse clues probabilistic max 0–2.

Design (v4):
  - Opener always includes model+year+fuel+transmission.
  - Hard clues by priority: must 1 of {mileage, price}, then +1 of {mileage, price, engine};
    optional 0–1 aux from {tax, mpg, running_cost}. Finer mileage/price bands.
  - Soft aspects still 1–4 (uncompressed); not truncated to favor hard clues.
  - Never embed entity_id / unique codes; never embed preference scores.

Executor:
  - llm (default): field-conditioned clue plan + DashScope/OpenAI rewrite to natural text
  - template: legacy phrase concatenation (dev fallback only)

Usage:
  python generate_entity_text.py --version v4 --seed 42 --coverage 0.70 --executor llm
  python generate_entity_text.py --version v4 --seed 42 --coverage 0.70 --executor template
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Allow importing structure.* when launched with cwd=newInput.
_PY_ROOT = HERE.parents[1]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))
# Prefer Step-2 core-cleaned pool; fall back to legacy raw pool for older runs.
_CORE = HERE / "ukaudi_entity_pool_core_cleaned.csv"
_LEGACY = HERE / "ukaudi_entity_pool_raw.csv"
DEFAULT_POOL = _CORE if _CORE.is_file() else _LEGACY
PROMPT_VERSION_V3 = "synthetic_v3_listing_clues"
PROMPT_VERSION_V4 = "synthetic_v4_priority_clues"
PROMPT_VERSION_V4_LLM = "v4_field_conditioned_001"
PROMPT_VERSION = PROMPT_VERSION_V3  # default; overridden by --version / executor
AUX_CLUE_PROB_V4 = 0.55

# Filled at run() start from --dataset-context (label / entity_type / description).
_DATASET_CONTEXT: dict = {}

_META_FACT_SKIP = {
    "entity_id",
    "source_row",
    "has_text_description",
    "description_text",
    "generated_text",
    "aspects",
    "aspect_sources",
    "listing_clues",
    "n_aspects",
    "n_listing_clues",
    "generation_seed",
    "prompt_version",
    "executor",
    "is_synthetic",
    "note",
}


def _row_columns(row) -> list[str]:
    try:
        return [str(c) for c in list(row.index)]
    except Exception:
        return []


def _is_vehicle_schema(columns) -> bool:
    if columns is None:
        cols: set[str] = set()
    else:
        cols = {str(c) for c in list(columns)}
    return ("model" in cols or "fuelType" in cols) and (
        "mileage" in cols or "engineSize" in cols or "transmission" in cols
    )


def _active_generation_mode(ctx: dict | None = None) -> str:
    ctx = ctx or _DATASET_CONTEXT or {}
    mode = str(ctx.get("generation_mode") or "").strip().lower()
    if mode in ("vehicle", "generic"):
        return mode
    return "vehicle" if ctx.get("is_vehicle") else "generic"


def _llm_system_prompt(ctx: dict | None = None) -> str:
    """Dataset-aware system prompt — never hardcode Audi/cars for other domains."""
    ctx = ctx or _DATASET_CONTEXT or {}
    label = str(ctx.get("label") or ctx.get("dataset_id") or "custom dataset").strip()
    entity = str(ctx.get("entity_type") or "other").strip() or "other"
    desc = str(ctx.get("description") or "").strip()
    scenario = str(ctx.get("scenario") or "").strip()
    vehicle = _active_generation_mode(ctx) == "vehicle"
    if vehicle:
        domain_line = (
            "Domain: used-vehicle listings. Mention model/year/fuel/transmission when present in facts."
        )
    else:
        domain_line = (
            f"Domain: {entity} listings for dataset “{label}”. "
            "Write for THIS domain only — do NOT invent cars, mileage, fuel type, or Audi/BMW language "
            "unless those facts appear in the structured record."
        )
    extra = ""
    if scenario:
        extra += f"\nDetected scenario: {scenario}"
    if desc:
        extra += f"\nDataset description: {desc[:500]}"
    return (
        "You write short natural listing-style descriptions for a demo enrichment pipeline.\n"
        f"{domain_line}{extra}\n"
        "Rules:\n"
        "- Output ONLY the description paragraph (no title, bullets, or JSON).\n"
        "- Weave in EVERY required hard clue phrase (light paraphrase OK; keep the facts).\n"
        "- Include EVERY soft evaluation cue provided — these are the focus soft aspects to emphasize.\n"
        "- Ground wording in the structured facts JSON; do not invent conflicting numbers or IDs.\n"
        "- Do NOT include entity_id, VIN, stock numbers, URLs, or unique codes.\n"
        "- Keep length about 2–5 sentences."
    )


LLM_SYSTEM = _llm_system_prompt({"is_vehicle": True, "entity_type": "vehicle"})


def _llm_client(model: str):
    from openai import OpenAI

    # API key must come from the environment. Do not hardcode it.
    api_key = (
        os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GLEAM_API_KEY")
    )
    base_url = os.environ.get(
        "OPENAI_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    return OpenAI(api_key=api_key, base_url=base_url, timeout=90.0), model


def _schema_column_order() -> list[str]:
    """Preferred order from dataset context columns (Include-only schema)."""
    cols = (_DATASET_CONTEXT or {}).get("columns") or []
    names: list[str] = []
    for c in cols:
        if isinstance(c, dict) and c.get("name"):
            names.append(str(c["name"]))
        elif isinstance(c, str):
            names.append(c)
    return names


def _context_column(name: str) -> dict:
    for c in (_DATASET_CONTEXT or {}).get("columns") or []:
        if isinstance(c, dict) and c.get("name") == name:
            return c
    return {}


def _value_label(name: str, value) -> str | None:
    """Confirmed level label for an ordinal/binary typed score (e.g. floor_category 2 → 中层)."""
    labels = _context_column(name).get("value_labels") or {}
    if not labels:
        return None
    try:
        return labels.get(f"{float(value):g}")
    except (TypeError, ValueError):
        return None


def _row_fact_dict(row) -> dict:
    """Schema-driven facts: use confirmed/included columns when available."""
    # Ordering hints only — not an allowlist that blocks other domains.
    preferred_hints = [
        "model",
        "year",
        "price",
        "mileage",
        "fuelType",
        "transmission",
        "engineSize",
        "tax",
        "mpg",
        "name",
        "city",
        "address",
        "area",
        "rooms",
        "bedroom_count",
        "floor",
        "province",
        "toward",
        "unit",
    ]
    out = {}
    index = set(_row_columns(row))
    schema_order = _schema_column_order()
    # If schema lists columns, only emit those that exist on the row (respect Exclude).
    allowed = set(schema_order) if schema_order else None

    def _put(k: str) -> None:
        if k in out or k not in index or k in _META_FACT_SKIP or str(k).startswith("_"):
            return
        if allowed is not None and k not in allowed:
            return
        try:
            v = row[k]
        except Exception:
            return
        if v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v):
            return
        if hasattr(v, "item"):
            try:
                v = v.item()
            except Exception:
                pass
        text = str(v).strip()
        if not text or text.lower() in ("nan", "none", "null", "<na>"):
            return
        out[k] = _value_label(k, v) or v

    for k in schema_order or preferred_hints:
        _put(k)
    for k in preferred_hints:
        _put(k)
    for k in sorted(index):
        if len(out) >= 24:
            break
        _put(str(k))
    return out


def _llm_write_listing(
    client,
    model: str,
    *,
    facts: dict,
    hard_phrases: list[str],
    soft_phrases: list[str],
    soft_aspects: list[str],
    soft_profiles: list[dict] | None = None,
    max_retries: int = 3,
) -> str:
    system = _llm_system_prompt(_DATASET_CONTEXT)
    profiles = soft_profiles or []
    user = (
        "Structured entity record (facts only):\n"
        + json.dumps(facts, ensure_ascii=False, default=str)
        + "\n\nRequired hard clue phrases to weave in:\n"
        + json.dumps(hard_phrases, ensure_ascii=False)
        + "\n\nConfirmed soft aspect profiles (authoritative):\n"
        + json.dumps(profiles, ensure_ascii=False)
        + "\n\nSoft evaluation cues (aspect order "
        + json.dumps(soft_aspects, ensure_ascii=False)
        + "):\n"
        + json.dumps(soft_phrases, ensure_ascii=False)
        + "\n\nWrite one natural listing description for this entity's domain. "
        "Honor each profile's generation_mode: synthetic cues are demo evaluations "
        "(do not claim measured evidence); evidence_grounded cues must stay within facts."
    )
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.7,
                max_tokens=400,
            )
            text = (resp.choices[0].message.content or "").strip()
            # Strip accidental fences / labels
            if text.startswith("```"):
                text = text.strip("`").strip()
                if text.lower().startswith("text"):
                    text = text[4:].lstrip("\n").strip()
            if text:
                return " ".join(text.split())
        except Exception as e:
            last_err = e
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"LLM text generation failed: {last_err}")

# Relative sampling weights (not hard quotas). Wider pool → sparse discovery later.
ASPECT_WEIGHTS = {
    "economy": 0.48,
    "condition": 0.42,
    "comfort": 0.40,
    "maintenance": 0.36,
    "family_use": 0.28,
    "sportiness": 0.24,
    "technology": 0.22,
    "appearance": 0.18,
    "safety": 0.18,
    "reliability": 0.20,
}

# UI / catalog aliases → internal aspect keys
ASPECT_ALIASES = {
    "family": "family_use",
    "family_use": "family_use",
    "tech": "technology",
    "technology": "technology",
}

# Soft clues per text → (lo, hi) inclusive
SOFT_PER_TEXT_RANGES = {
    "1-2": (1, 2),
    "1-4": (1, 4),
    "2-4": (2, 4),
    "short": (1, 2),
    "balanced": (1, 4),
    "rich": (2, 4),
}

# Hard density → (prefer_second_strong, aux_prob)
HARD_DENSITY_V4 = {
    "low": (False, 0.25),
    "medium": (True, AUX_CLUE_PROB_V4),
    "high": (True, 0.90),
}

# Coarse listing-clue probabilities (at most 0–2 numeric/magnitude clues per text)
CLUE_PROBS = {
    "mileage_band": 0.40,
    "price_band": 0.30,
    "engine_size": 0.30,
    "running_cost_level": 0.15,
}
CLUE_MAX = 2

SOFT_PHRASES = {
    "comfort": [
        "The cabin feels quiet and comfortable for daily commuting, especially on longer drives.",
        "Seat support is decent and the ride is easy on longer journeys.",
        "Interior materials feel pleasant and the cabin stays relatively refined at speed.",
        "Day-to-day driving is relaxed, with a cabin that does not feel fatiguing.",
    ],
    "maintenance": [
        "Overall upkeep appears straightforward, which suits owners who prefer lower hassle ownership.",
        "Service history looks manageable for a daily driver, with no standout complexity mentioned.",
        "Owners may find routine maintenance relatively predictable for this class of car.",
        "The package looks practical for commuting, with ownership demands that feel under control.",
    ],
    "family_use": [
        "It can work well as a practical family runaround for school runs and weekend trips.",
        "Cabin space and day-to-day usability make it a reasonable option for shared household use.",
        "Boot access and passenger room feel suitable for light family duties.",
        "A sensible choice if you need a car that can switch between commuting and family errands.",
    ],
    "sportiness": [
        "Steering response feels engaging enough for drivers who still want a bit of fun.",
        "The car has a slightly sportier character without becoming impractical.",
        "On open roads it feels keen to push on, while remaining usable every day.",
        "There is a hint of driver appeal here if you value a more dynamic feel.",
    ],
    "appearance": [
        "The exterior looks tidy and presentable for its age.",
        "Styling is understated but still neat for everyday use.",
        "Overall appearance is clean and easy to live with.",
        "It presents well as a daily car without drawing unnecessary attention.",
    ],
    "technology": [
        "Infotainment and connectivity feel up to date for everyday phone pairing and navigation.",
        "Driver aids and the centre screen make the cabin feel more modern than older peers.",
        "Tech features are practical rather than flashy, which suits commuting use.",
        "Digital controls are straightforward enough that new owners should settle in quickly.",
    ],
    "safety": [
        "Buyers looking for peace of mind may appreciate the reassuring safety-oriented equipment list.",
        "Assistance features and visibility make it feel composed in urban traffic.",
        "It presents as a sensible choice if primary concern is day-to-day safety and confidence.",
        "Family buyers may like the generally cautious, confidence-building character of the package.",
    ],
    "reliability": [
        "Ownership notes suggest a durable, no-drama character for regular commuting.",
        "It comes across as a dependable daily runner rather than a fragile special.",
        "Long-term predictability looks like a selling point for risk-averse buyers.",
        "The overall impression is of a car built for consistent, low-surprise ownership.",
    ],
}


def _percentile_ranks(series: pd.Series) -> pd.Series:
    return series.rank(method="average", pct=True)


def _pick_weighted(rng: np.random.Generator, weights: dict[str, float], k: int) -> list[str]:
    keys = list(weights.keys())
    w = np.array([weights[k_] for k_ in keys], dtype=float)
    w = w / w.sum()
    k = min(k, len(keys))
    chosen = []
    avail = list(range(len(keys)))
    avail_w = w.copy()
    for _ in range(k):
        avail_w = avail_w / avail_w.sum()
        i = int(rng.choice(len(avail), p=avail_w))
        idx = avail.pop(i)
        avail_w = np.delete(avail_w, i)
        chosen.append(keys[idx])
    return chosen


def economy_phrase(row, ranks, rng: np.random.Generator) -> str:
    bits = []
    if ranks["price"] <= 0.35:
        bits.append("asking price looks competitive for the segment")
    elif ranks["price"] >= 0.75:
        bits.append("pricing sits toward the premium side of similar listings")
    if ranks["mpg"] >= 0.65:
        bits.append("fuel economy is a clear plus for regular use")
    elif ranks["mpg"] <= 0.30:
        bits.append("fuel use is average rather than class-leading")
    if ranks["tax"] <= 0.35:
        bits.append("road tax looks relatively light")
    if not bits:
        bits.append("running costs feel broadly typical for this model class")
    rng.shuffle(bits)
    return "On the economy side, " + ", and ".join(bits[:2]) + "."


def condition_phrase(row, ranks, rng: np.random.Generator) -> str:
    bits = []
    if ranks["year"] >= 0.65:
        bits.append("the model year is relatively recent")
    elif ranks["year"] <= 0.30:
        bits.append("it is an older generation listing")
    if ranks["mileage"] <= 0.35:
        bits.append("mileage is on the lower side")
    elif ranks["mileage"] >= 0.70:
        bits.append("mileage is higher than many peers")
    if not bits:
        bits.append("age and mileage sit around the middle of the market")
    return "In terms of condition, " + " and ".join(bits[:2]) + "."


def sportiness_phrase(row, ranks, rng: np.random.Generator) -> str:
    if "engineSize" in ranks and ranks["engineSize"] >= 0.65:
        return str(
            rng.choice(
                [
                    "The larger engine size gives a more eager pull that suits drivers who like a responsive feel.",
                    "With a relatively strong powertrain for the class, it feels keener when accelerating onto faster roads.",
                ]
            )
        )
    if "engineSize" in ranks and ranks["engineSize"] <= 0.35:
        return str(
            rng.choice(
                [
                    "Power delivery is modest rather than sporty, focusing on easy town driving.",
                    "It prioritises calm drivability over outright punch.",
                ]
            )
        )
    return soft_phrase("sportiness", rng)


def soft_phrase(aspect: str, rng: np.random.Generator) -> str:
    bank = SOFT_PHRASES[aspect]
    return str(rng.choice(bank))


def _mileage_band_edges(miles: float) -> tuple[int, int]:
    """Finer buckets for v4 (still coarse, not exact)."""
    m = float(miles)
    edges = [0, 10000, 20000, 30000, 40000, 50000, 70000, 90000, 10**9]
    for i in range(len(edges) - 1):
        if m < edges[i + 1]:
            return edges[i], edges[i + 1]
    return 90000, 120000


def _mileage_band_phrase(miles: float, rng: np.random.Generator, *, fine: bool = False) -> str:
    if fine:
        lo, hi = _mileage_band_edges(miles)
        if hi >= 10**9 or lo >= 90000:
            return str(
                rng.choice(
                    [
                        "Mileage is over 90k miles.",
                        "The odometer sits in the 90k-plus range.",
                    ]
                )
            )
        lo_k, hi_k = lo // 1000, hi // 1000
        mid = 0.5 * (lo + hi)
        if miles < lo + 0.35 * (hi - lo):
            tone = "low-to-mid"
        elif miles > lo + 0.65 * (hi - lo):
            tone = "mid-to-high"
        else:
            tone = "mid"
        return str(
            rng.choice(
                [
                    f"Mileage is in the {tone} {lo_k}k range (about {lo_k}–{hi_k}k).",
                    f"The odometer sits in the {lo_k}k–{hi_k}k band.",
                    f"Expect mileage around the {lo_k}k to {hi_k}k window.",
                    f"Mileage is in the low-to-mid {int(mid // 1000)}k range."
                    if tone == "low-to-mid"
                    else f"Mileage is around the {int(mid // 1000)}k range.",
                ]
            )
        )
    step = int(rng.choice([10000, 15000]))
    lo = int(max(0, (miles // step) * step))
    hi = lo + step
    lo_k, hi_k = lo // 1000, hi // 1000
    return str(
        rng.choice(
            [
                f"Mileage is around the {lo_k}k–{hi_k}k range.",
                f"The odometer sits roughly in the {lo_k}–{hi_k} thousand mile band.",
                f"Expect mileage in a broad {lo_k}k to {hi_k}k window.",
            ]
        )
    )


def _price_band_edges(price: float) -> tuple[int, int]:
    p = float(price)
    edges = [0, 8000, 10000, 12000, 15000, 20000, 30000, 10**9]
    for i in range(len(edges) - 1):
        if p < edges[i + 1]:
            return edges[i], edges[i + 1]
    return 30000, 50000


def _price_band_phrase(price: float, rng: np.random.Generator, *, fine: bool = False) -> str:
    if fine:
        lo, hi = _price_band_edges(price)
        if hi >= 10**9 or lo >= 30000:
            return str(
                rng.choice(
                    [
                        "Asking price sits in the £30k-plus range.",
                        "Budget-wise it lands above the £30k mark.",
                    ]
                )
            )
        if lo == 0:
            return str(
                rng.choice(
                    [
                        f"Asking price is under £{hi // 1000}k.",
                        f"Priced under the £{hi:,} mark.",
                    ]
                )
            )
        return str(
            rng.choice(
                [
                    f"Asking price sits around the £{lo // 1000}k–£{hi // 1000}k band.",
                    f"Budget-wise it lands around the low £{lo // 1000}k range."
                    if price < lo + 0.4 * (hi - lo)
                    else f"Priced in the general £{lo // 1000}k to £{hi // 1000}k area.",
                    f"Price is around the £{int(price // 1000)}k range.",
                ]
            )
        )
    step = int(rng.choice([2000, 3000]))
    lo = int(max(0, (price // step) * step))
    hi = lo + step
    return str(
        rng.choice(
            [
                f"Asking price sits in a broad £{lo // 1000}k–£{hi // 1000}k band.",
                f"Budget-wise it lands around the £{lo:,}–£{hi:,} bracket.",
                f"Priced in the general £{lo // 1000}k to £{hi // 1000}k area.",
            ]
        )
    )


def _tax_band_phrase(tax: float, rng: np.random.Generator) -> str:
    t = float(tax)
    if t <= 20:
        band = "very low"
    elif t <= 50:
        band = "low"
    elif t <= 150:
        band = "moderate"
    else:
        band = "higher"
    return str(
        rng.choice(
            [
                f"Road tax looks {band} for this class.",
                f"Annual tax sits in a {band} band.",
            ]
        )
    )


def _mpg_band_phrase(mpg: float, rng: np.random.Generator) -> str:
    m = float(mpg)
    if m >= 60:
        band = "strong"
    elif m >= 45:
        band = "solid"
    elif m >= 35:
        band = "average"
    else:
        band = "modest"
    return str(
        rng.choice(
            [
                f"Fuel economy looks {band} for everyday use.",
                f"MPG sits in a {band} band for this segment.",
            ]
        )
    )


def _engine_phrase(engine: float, rng: np.random.Generator) -> str:
    eng = f"{engine:.1f}".rstrip("0").rstrip(".")
    return str(
        rng.choice(
            [
                f"It is listed with a {eng}L engine.",
                f"Engine size is noted around {eng} litres.",
                f"The {eng}L powertrain is part of the listing notes.",
            ]
        )
    )


def _running_cost_phrase(ranks_row: dict, rng: np.random.Generator) -> str:
    mpg_r = float(ranks_row.get("mpg", 0.5))
    tax_r = float(ranks_row.get("tax", 0.5))
    score = 0.6 * mpg_r + 0.4 * (1.0 - tax_r)
    if score >= 0.66:
        level = "low"
    elif score <= 0.34:
        level = "high"
    else:
        level = "moderate"
    return str(
        rng.choice(
            [
                f"Overall running costs look {level} for this class of car.",
                f"Day-to-day running costs feel {level} rather than extreme.",
                f"Ownership notes point to {level} running-cost pressure.",
            ]
        )
    )


def normalize_aspect_name(name: str) -> str | None:
    key = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    key = re.sub(r"_+", "_", key).strip("_")
    if not key:
        return None
    key = ASPECT_ALIASES.get(key, key)
    if key in ASPECT_WEIGHTS:
        return key
    # Keep custom UI / LLM soft clues (not limited to the car aspect bank).
    if re.match(r"^[a-z][a-z0-9_]{1,31}$", key):
        return key
    return None


def normalize_focus_aspects(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace("|", ",").split(",") if p.strip()]
    else:
        parts = list(raw)
    out: list[str] = []
    seen = set()
    for p in parts:
        a = normalize_aspect_name(p)
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def parse_soft_per_text(spec: str | None) -> tuple[int, int]:
    if not spec:
        return (1, 4)
    key = str(spec).strip().lower().replace("–", "-").replace(" ", "")
    if key in SOFT_PER_TEXT_RANGES:
        return SOFT_PER_TEXT_RANGES[key]
    # allow "1-4" style already normalized
    if "-" in key:
        a, b = key.split("-", 1)
        try:
            lo, hi = int(a), int(b)
            if 1 <= lo <= hi <= 8:
                return (lo, hi)
        except ValueError:
            pass
    return (1, 4)


def _weights_for(aspects: list[str]) -> dict[str, float]:
    return {a: float(ASPECT_WEIGHTS.get(a, 0.28)) for a in aspects if a}


def _aspect_profiles_map() -> dict[str, dict]:
    profiles = (_DATASET_CONTEXT or {}).get("aspect_profiles") or []
    out: dict[str, dict] = {}
    for p in profiles:
        if isinstance(p, dict) and p.get("name"):
            out[str(p["name"])] = p
    return out


def _stable_soft_level(seed: int, entity_id: int, aspect: str) -> str:
    try:
        from structure.soft_aspects import stable_synthetic_level

        return stable_synthetic_level(seed, entity_id, aspect)
    except Exception:
        digest = hashlib.md5(f"{seed}|{entity_id}|{aspect}".encode()).hexdigest()
        x = int(digest[:8], 16) / float(0xFFFFFFFF)
        if x < 0.33:
            return "low"
        if x < 0.66:
            return "mid"
        return "high"


def schedule_balanced_aspect_sets(
    n_entities: int,
    focus: list[str],
    *,
    soft_lo: int,
    soft_hi: int,
    seed: int,
    focus_ratio: float,
    generation_mode: str,
) -> list[list[tuple[str, str]]]:
    """Assign (aspect, source) lists so focus aspects are covered evenly across entities."""
    focus = [a for a in (focus or []) if a]
    if n_entities <= 0:
        return []
    rng = np.random.default_rng(seed + 91)
    if not focus:
        # Vehicle legacy fallback only.
        out = []
        for _i in range(n_entities):
            n_asp = int(rng.integers(soft_lo, soft_hi + 1))
            aspects = _pick_weighted(rng, ASPECT_WEIGHTS, n_asp)
            out.append([(a, "background") for a in aspects])
        return out

    custom = any(a not in ASPECT_WEIGHTS for a in focus) or generation_mode == "generic"
    background = [] if custom else [a for a in ASPECT_WEIGHTS if a not in set(focus)]
    # Round-robin primary focus so each selected aspect appears ~equally.
    order = focus[:]
    rng.shuffle(order)
    assignments: list[list[tuple[str, str]]] = []
    for i in range(n_entities):
        n_asp = int(rng.integers(soft_lo, soft_hi + 1))
        n_asp = max(1, min(n_asp, max(len(focus), 1)))
        primary = order[i % len(order)]
        chosen = [primary]
        sources = ["focus"]
        remain_f = [a for a in focus if a not in chosen]
        remain_b = [a for a in background if a not in chosen]
        while len(chosen) < n_asp:
            use_focus = True if custom or focus_ratio >= 1.0 - 1e-9 else bool(rng.random() < focus_ratio)
            if use_focus and remain_f:
                pick = remain_f[int(rng.integers(0, len(remain_f)))]
                chosen.append(pick)
                sources.append("focus")
                remain_f = [a for a in remain_f if a != pick]
            elif (not use_focus) and remain_b:
                pick = remain_b[int(rng.integers(0, len(remain_b)))]
                chosen.append(pick)
                sources.append("background")
                remain_b = [a for a in remain_b if a != pick]
            elif remain_f:
                pick = remain_f[int(rng.integers(0, len(remain_f)))]
                chosen.append(pick)
                sources.append("focus")
                remain_f = [a for a in remain_f if a != pick]
            else:
                break
        assignments.append(list(zip(chosen, sources)))
    return assignments


def _sample_soft_aspects_focus_background(
    rng: np.random.Generator,
    *,
    n_asp: int,
    focus: list[str],
    focus_ratio: float,
) -> tuple[list[str], list[str]]:
    """
    Returns (aspects, sources) where sources[i] is 'focus' or 'background'.
    At least one focus when focus non-empty; focus_ratio=1 forbids background.
    Custom (non-car-bank) focus aspects are kept; car background is not injected
    into a custom-domain focus list.
    """
    focus = [a for a in (focus or []) if a]
    custom_domain = any(a not in ASPECT_WEIGHTS for a in focus)
    if custom_domain:
        # Do not mix housing/etc. focus with hardcoded car backgrounds.
        background: list[str] = []
    else:
        background = [a for a in ASPECT_WEIGHTS if a not in set(focus)]
    fr = max(0.0, min(1.0, float(focus_ratio)))

    if not focus:
        # legacy: sample from full car pool only when caller passed no focus
        aspects = _pick_weighted(rng, ASPECT_WEIGHTS, n_asp)
        return aspects, ["background"] * len(aspects)

    max_slots = max(len(focus), len(background), 1)
    n_asp = max(1, min(int(n_asp), max_slots))
    chosen: list[str] = []
    sources: list[str] = []

    # must include one focus
    must = _pick_weighted(rng, _weights_for(focus), 1)[0]
    chosen.append(must)
    sources.append("focus")

    focus_remain = [a for a in focus if a not in chosen]
    bg_remain = [a for a in background if a not in chosen]

    while len(chosen) < n_asp:
        use_focus = True
        if fr >= 1.0 - 1e-9:
            use_focus = True
        elif fr <= 1e-9:
            use_focus = False if bg_remain else True
        else:
            use_focus = bool(rng.random() < fr)

        if use_focus and focus_remain:
            pool, src = focus_remain, "focus"
        elif (not use_focus) and bg_remain:
            pool, src = bg_remain, "background"
        elif focus_remain:
            pool, src = focus_remain, "focus"
        elif bg_remain:
            pool, src = bg_remain, "background"
        else:
            break
        pick = _pick_weighted(rng, _weights_for(pool), 1)[0]
        chosen.append(pick)
        sources.append("focus" if pick in focus else "background")
        focus_remain = [a for a in focus_remain if a != pick]
        bg_remain = [a for a in bg_remain if a != pick]

    return chosen, sources


def _custom_soft_phrase(aspect: str, rng: np.random.Generator) -> str:
    label = str(aspect or "quality").replace("_", " ").strip() or "quality"
    return str(
        rng.choice(
            [
                f"The listing lightly highlights {label} for everyday use.",
                f"A note on {label} comes through in how the place is described.",
                f"Buyers comparing options may weigh the {label} angle here.",
                f"Soft cues around {label} are part of the narrative tone.",
            ]
        )
    )


def _profile_soft_phrase(
    aspect: str,
    profile: dict | None,
    *,
    seed: int,
    entity_id: int,
    rng: np.random.Generator,
) -> str:
    """Stable synthetic / grounded soft cue from confirmed profile + entity score."""
    prof = profile or {}
    desc = str(prof.get("description") or aspect.replace("_", " ")).strip()
    mode = str(prof.get("generation_mode") or "synthetic").strip().lower()
    level = _stable_soft_level(seed, int(entity_id), aspect)
    tone = {
        "low": "modest / below-average",
        "mid": "moderate / typical",
        "high": "favorable / above-average",
    }.get(level, "moderate / typical")
    evidence = prof.get("evidence_fields") or []
    if mode == "evidence_grounded" and evidence:
        ev = ", ".join(str(x) for x in evidence[:4])
        return str(
            rng.choice(
                [
                    f"Based on structured fields ({ev}), the listing suggests {desc} in a {tone} way.",
                    f"Available facts ({ev}) support a {tone} reading of {desc}.",
                ]
            )
        )
    # Synthetic: reproducible evaluation, explicitly not a measurement claim.
    return str(
        rng.choice(
            [
                f"[Synthetic soft aspect] A demo evaluation of {desc} for this entity is {tone}; not a measured survey result.",
                f"[Synthetic soft aspect] Consistent synthetic cue for {desc}: {tone} (seed-stable; not raw data).",
            ]
        )
    )


def _phrases_for_aspects(
    row,
    ranks_row: dict,
    rng: np.random.Generator,
    aspects: list[str],
    *,
    seed: int = 42,
    entity_id: int = 0,
) -> list[str]:
    phrases: list[str] = []
    profiles = _aspect_profiles_map()
    for a in aspects:
        if a in profiles:
            phrases.append(
                _profile_soft_phrase(
                    a, profiles[a], seed=seed, entity_id=entity_id, rng=rng
                )
            )
            continue
        if a == "economy":
            phrases.append(economy_phrase(row, ranks_row, rng))
        elif a == "condition":
            phrases.append(condition_phrase(row, ranks_row, rng))
        elif a == "sportiness":
            phrases.append(sportiness_phrase(row, ranks_row, rng))
        else:
            phrase_key = a if a in SOFT_PHRASES else ASPECT_ALIASES.get(a, a)
            if phrase_key in SOFT_PHRASES:
                phrases.append(soft_phrase(phrase_key, rng))
            else:
                phrases.append(
                    _profile_soft_phrase(
                        a, {"description": a, "generation_mode": "synthetic"},
                        seed=seed, entity_id=entity_id, rng=rng,
                    )
                )
    return phrases


def _soft_aspects_and_phrases(
    row,
    ranks_row: dict,
    rng: np.random.Generator,
    *,
    n_asp: int,
    focus: list[str] | None = None,
    focus_ratio: float = 1.0,
    preset: list[tuple[str, str]] | None = None,
    seed: int = 42,
    entity_id: int = 0,
) -> tuple[list[str], list[str], list[str]]:
    """Returns aspects, phrases, sources."""
    if preset:
        aspects = [a for a, _s in preset]
        sources = [s for _a, s in preset]
    elif focus:
        aspects, sources = _sample_soft_aspects_focus_background(
            rng, n_asp=n_asp, focus=focus, focus_ratio=focus_ratio
        )
    else:
        aspects = _pick_weighted(rng, ASPECT_WEIGHTS, n_asp)
        sources = ["background"] * len(aspects)
    phrases = _phrases_for_aspects(
        row, ranks_row, rng, aspects, seed=seed, entity_id=entity_id
    )
    return aspects, phrases, sources


def _opener_v3(row, rng: np.random.Generator) -> str:
    model = str(row.get("model", "Audi")).strip() or "Audi"
    year = int(row["year"]) if pd.notna(row["year"]) else ""
    fuel = str(row.get("fuelType", "")).strip()
    trans = str(row.get("transmission", "")).strip()
    base_bits = []
    if fuel:
        base_bits.append(fuel.lower())
    if trans:
        base_bits.append(trans.lower())
    clue_txt = f", {' '.join(base_bits)}" if base_bits else ""
    return str(
        rng.choice(
            [
                f"This {year} Audi {model}{clue_txt} is presented as a practical daily option.".replace(
                    "  ", " "
                ),
                f"Listing notes for this Audi {model} ({year}) highlight everyday usability.".replace(
                    "  ", " "
                ),
                f"A used Audi {model} from {year}, described for buyers comparing day-to-day ownership.".replace(
                    "  ", " "
                ),
            ]
        )
    )


def _opener_v4(row, rng: np.random.Generator) -> str:
    model = str(row.get("model", "Audi")).strip() or "Audi"
    year = int(row["year"]) if pd.notna(row.get("year")) else ""
    fuel = str(row.get("fuelType", "")).strip().lower()
    trans = str(row.get("transmission", "")).strip().lower()
    bits = [b for b in (fuel, trans) if b]
    tail = f", {' '.join(bits)}" if bits else ""
    return str(
        rng.choice(
            [
                f"This {year} Audi {model}{tail} is presented as a practical daily option.".replace(
                    "  ", " "
                ),
                f"Listing notes for this {year} Audi {model}{tail} highlight everyday usability.".replace(
                    "  ", " "
                ),
                f"A used Audi {model} from {year}{tail}, described for buyers comparing ownership.".replace(
                    "  ", " "
                ),
            ]
        )
    )


def _field_str(row, *names: str) -> str:
    for name in names:
        try:
            if name not in row.index:
                continue
            v = row.get(name)
        except Exception:
            continue
        if v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v):
            continue
        text = str(v).strip()
        if text and text.lower() not in ("nan", "none", "null", "<na>"):
            return text
    return ""


def _opener_dynamic(row, rng: np.random.Generator) -> str:
    """Unified mode: vehicle branch only when generation_mode == vehicle."""
    if _active_generation_mode() == "vehicle":
        return _opener_v4(row, rng)
    facts = _row_fact_dict(row)
    # Neutral entity opener from whatever identifying facts exist.
    id_keys = [
        "name",
        "title",
        "model",
        "address",
        "city",
        "brand",
        "product",
        "sku_name",
    ]
    head = ""
    for k in id_keys:
        if k in facts and str(facts[k]).strip():
            head = str(facts[k]).strip()
            break
    head = head or "This listing"
    extras = []
    for k in ("city", "year", "area", "rooms", "bedroom_count", "price"):
        if k in facts and str(facts[k]).strip():
            extras.append(f"{k}={facts[k]}")
        if len(extras) >= 3:
            break
    detail = f" ({', '.join(extras)})" if extras else ""
    return str(
        rng.choice(
            [
                f"{head}{detail} is presented as a practical everyday option.",
                f"Listing notes for {head}{detail} highlight day-to-day usability.",
                f"A structured listing for {head}{detail}, described for buyers comparing options.",
            ]
        )
    )


def _generic_numeric_hard_clues(
    row, rng: np.random.Generator, *, hard_density: str
) -> list[tuple[str, str]]:
    """Hard clues from whatever numeric fields exist (non-car datasets)."""
    preferred = [
        "price",
        "area",
        "year",
        "bedroom_count",
        "rooms",
        "floor",
        "toward",
        "unit",
    ]
    schema_cols = _schema_column_order()
    if schema_cols:
        # Only fields of the confirmed schema (Working Dataset), preferred names first.
        candidates = [c for c in preferred if c in schema_cols] + [
            c for c in schema_cols if c not in preferred
        ]
    else:
        candidates = preferred
    avail: list[tuple[str, str]] = []
    seen = set()
    index = set(_row_columns(row))
    for col in candidates:
        if col in seen or col not in index or col in _META_FACT_SKIP or str(col).startswith("_"):
            continue
        meta = _context_column(col)
        role = str(meta.get("role") or "")
        if role in ("entity_id", "entity_key", "identifier", "text_description", "description"):
            continue
        raw = row.get(col)
        num = pd.to_numeric(raw, errors="coerce")
        label = _value_label(col, num) if not pd.isna(num) else None
        if label:
            avail.append(
                (f"{col}_note", f"The listing notes {col.replace('_', ' ')} as {label}.")
            )
            seen.add(col)
            continue
        if pd.isna(num):
            if col not in preferred:
                continue
            # keep short categorical hard clue
            text = _field_str(row, col)
            if text:
                avail.append((f"{col}_note", f"The listing notes {col.replace('_', ' ')} as {text}."))
                seen.add(col)
            continue
        val = float(num)
        if col == "price":
            avail.append(
                (
                    "price_band",
                    str(
                        rng.choice(
                            [
                                f"Asking price context sits near {val:g}.",
                                f"The listed price band is around {val:g}.",
                            ]
                        )
                    ),
                )
            )
        elif col == "area":
            avail.append(
                (
                    "area_band",
                    str(
                        rng.choice(
                            [
                                f"Floor area sits around the {int(round(val))}㎡ band.",
                                f"Living space is in the neighborhood of {int(round(val))} square meters.",
                            ]
                        )
                    ),
                )
            )
        elif col == "year":
            avail.append(
                (
                    "year_note",
                    str(
                        rng.choice(
                            [
                                f"The build / listing year is around {int(round(val))}.",
                                f"Year context sits near {int(round(val))}.",
                            ]
                        )
                    ),
                )
            )
        elif col in ("bedroom_count", "rooms"):
            avail.append(
                (
                    f"{col}_note",
                    str(
                        rng.choice(
                            [
                                f"Layout cues point to about {int(round(val))} bedroom-related capacity.",
                                f"Room count context is near {int(round(val))}.",
                            ]
                        )
                    ),
                )
            )
        else:
            shown = f"{int(round(val))}" if float(val).is_integer() else f"{val:g}"
            unit = str(meta.get("unit") or "").strip()
            avail.append(
                (
                    f"{col}_band",
                    f"Structured notes place {col.replace('_', ' ')} near {shown}"
                    + (f" {unit}" if unit else "")
                    + ".",
                )
            )
        seen.add(col)
    if not avail:
        return []
    prefer_second, _aux = HARD_DENSITY_V4.get(
        str(hard_density or "medium").lower(), HARD_DENSITY_V4["medium"]
    )
    rng.shuffle(avail)
    out = [avail[0]]
    if prefer_second and len(avail) > 1:
        out.append(avail[1])
    if hard_density == "high":
        for item in avail[2:4]:
            out.append(item)
    return out


def _maybe_closer(rng: np.random.Generator) -> str:
    if rng.random() >= 0.35:
        return ""
    if bool((_DATASET_CONTEXT or {}).get("is_vehicle")):
        peers = "similar cars in the same budget"
    else:
        peers = "similar listings in the same budget"
    return " " + str(
        rng.choice(
            [
                "Overall it reads as a sensible shortlist candidate.",
                f"Worth comparing against {peers}.",
                "A reasonable option if these priorities match your needs.",
            ]
        )
    )


def generate_for_row_v3(
    row,
    ranks_row,
    rng: np.random.Generator,
    *,
    soft_lo: int = 1,
    soft_hi: int = 3,
    focus: list[str] | None = None,
    focus_ratio: float = 1.0,
    preset: list[tuple[str, str]] | None = None,
    seed: int = 42,
    entity_id: int = 0,
) -> tuple[str, list[str], list[str], list[str], list[str], list[str]]:
    """v3: soft lo–hi; coarse clues probabilistic, max 0–2."""
    n_asp = int(rng.integers(soft_lo, soft_hi + 1))
    aspects, soft_phrases, sources = _soft_aspects_and_phrases(
        row,
        ranks_row,
        rng,
        n_asp=n_asp,
        focus=focus,
        focus_ratio=focus_ratio,
        preset=preset,
        seed=seed,
        entity_id=entity_id,
    )

    pool: list[tuple[str, str]] = []
    miles = pd.to_numeric(row.get("mileage"), errors="coerce")
    price = pd.to_numeric(row.get("price"), errors="coerce")
    engine = pd.to_numeric(row.get("engineSize"), errors="coerce")
    if pd.notna(miles) and rng.random() < CLUE_PROBS["mileage_band"]:
        pool.append(("mileage_band", _mileage_band_phrase(float(miles), rng)))
    if pd.notna(price) and rng.random() < CLUE_PROBS["price_band"]:
        pool.append(("price_band", _price_band_phrase(float(price), rng)))
    if pd.notna(engine) and rng.random() < CLUE_PROBS["engine_size"]:
        pool.append(("engine_size", _engine_phrase(float(engine), rng)))
    if rng.random() < CLUE_PROBS["running_cost_level"]:
        pool.append(("running_cost_level", _running_cost_phrase(ranks_row, rng)))
    rng.shuffle(pool)
    clue_kinds = [k for k, _ in pool[:CLUE_MAX]]
    clue_phrases = [p for _, p in pool[:CLUE_MAX]]

    body = " ".join(clue_phrases + soft_phrases)
    return (
        f"{_opener_dynamic(row, rng)} {body}{_maybe_closer(rng)}".strip(),
        aspects,
        clue_kinds,
        sources,
        clue_phrases,
        soft_phrases,
    )


def generate_for_row_v4(
    row,
    ranks_row,
    rng: np.random.Generator,
    *,
    soft_lo: int = 1,
    soft_hi: int = 4,
    focus: list[str] | None = None,
    focus_ratio: float = 1.0,
    hard_density: str = "medium",
    preset: list[tuple[str, str]] | None = None,
    seed: int = 42,
    entity_id: int = 0,
) -> tuple[str, list[str], list[str], list[str], list[str], list[str]]:
    """v4: priority hard clues (fine bands); soft controlled by focus / soft_per / ratio."""
    n_asp = int(rng.integers(soft_lo, soft_hi + 1))
    aspects, soft_phrases, sources = _soft_aspects_and_phrases(
        row,
        ranks_row,
        rng,
        n_asp=n_asp,
        focus=focus,
        focus_ratio=focus_ratio,
        preset=preset,
        seed=seed,
        entity_id=entity_id,
    )

    # Generic datasets must not use vehicle hard-clue bands (£ / mileage / mpg).
    if _active_generation_mode() != "vehicle":
        hard = _generic_numeric_hard_clues(row, rng, hard_density=hard_density)
        clue_kinds = [k for k, _ in hard]
        clue_phrases = [p for _, p in hard]
        body = " ".join(clue_phrases + soft_phrases)
        return (
            f"{_opener_dynamic(row, rng)} {body}{_maybe_closer(rng)}".strip(),
            aspects,
            clue_kinds,
            sources,
            clue_phrases,
            soft_phrases,
        )

    miles = pd.to_numeric(row.get("mileage"), errors="coerce") if "mileage" in row.index else np.nan
    price = pd.to_numeric(row.get("price"), errors="coerce") if "price" in row.index else np.nan
    engine = (
        pd.to_numeric(row.get("engineSize"), errors="coerce")
        if "engineSize" in row.index
        else np.nan
    )
    tax = pd.to_numeric(row.get("tax"), errors="coerce") if "tax" in row.index else np.nan
    mpg = pd.to_numeric(row.get("mpg"), errors="coerce") if "mpg" in row.index else np.nan

    prefer_second, aux_prob = HARD_DENSITY_V4.get(
        str(hard_density or "medium").lower(), HARD_DENSITY_V4["medium"]
    )

    strong_avail: list[tuple[str, str]] = []
    if pd.notna(miles):
        strong_avail.append(("mileage_band", _mileage_band_phrase(float(miles), rng, fine=True)))
    if pd.notna(price):
        strong_avail.append(("price_band", _price_band_phrase(float(price), rng, fine=True)))
    engine_opt: tuple[str, str] | None = None
    if pd.notna(engine):
        engine_opt = ("engine_size", _engine_phrase(float(engine), rng))

    # Must pick 1 of {mileage, price}; then optionally +1 of {mileage, price, engine}.
    strong: list[tuple[str, str]] = []
    mp = [c for c in strong_avail if c[0] in ("mileage_band", "price_band")]
    if mp:
        first = mp[int(rng.integers(0, len(mp)))]
        strong.append(first)
        rest = [c for c in strong_avail if c[0] != first[0]]
        if engine_opt is not None:
            rest.append(engine_opt)
        if rest and prefer_second:
            strong.append(rest[int(rng.integers(0, len(rest)))])
        elif rest and hard_density == "high":
            strong.append(rest[int(rng.integers(0, len(rest)))])
    elif engine_opt is not None:
        strong.append(engine_opt)

    # high: try to include all remaining strong + engine
    if hard_density == "high":
        have = {k for k, _ in strong}
        for c in strong_avail:
            if c[0] not in have:
                strong.append(c)
                have.add(c[0])
        if engine_opt is not None and engine_opt[0] not in have:
            strong.append(engine_opt)

    aux_pool: list[tuple[str, str]] = []
    if pd.notna(tax):
        aux_pool.append(("tax_band", _tax_band_phrase(float(tax), rng)))
    if pd.notna(mpg):
        aux_pool.append(("mpg_band", _mpg_band_phrase(float(mpg), rng)))
    if _active_generation_mode() == "vehicle":
        aux_pool.append(("running_cost_level", _running_cost_phrase(ranks_row, rng)))
    aux: list[tuple[str, str]] = []
    if aux_pool and rng.random() < aux_prob:
        aux.append(aux_pool[int(rng.integers(0, len(aux_pool)))])
    if hard_density == "high" and aux_pool:
        # add a second aux when available and not already chosen
        remain = [c for c in aux_pool if c[0] not in {k for k, _ in aux}]
        if remain and rng.random() < 0.55:
            aux.append(remain[int(rng.integers(0, len(remain)))])

    hard = strong + aux
    # Non-car pools often lack mileage/engine — fall back to generic numeric clues.
    if not hard:
        hard = _generic_numeric_hard_clues(row, rng, hard_density=hard_density)
    clue_kinds = [k for k, _ in hard]
    clue_phrases = [p for _, p in hard]

    body = " ".join(clue_phrases + soft_phrases)
    return (
        f"{_opener_dynamic(row, rng)} {body}{_maybe_closer(rng)}".strip(),
        aspects,
        clue_kinds,
        sources,
        clue_phrases,
        soft_phrases,
    )


def generate_for_row(
    row,
    ranks_row,
    rng: np.random.Generator,
    *,
    version: str = "v3",
    soft_lo: int = 1,
    soft_hi: int = 4,
    focus: list[str] | None = None,
    focus_ratio: float = 1.0,
    hard_density: str = "medium",
    preset: list[tuple[str, str]] | None = None,
    seed: int = 42,
    entity_id: int = 0,
) -> tuple[str, list[str], list[str], list[str], list[str], list[str]]:
    if version == "v4":
        return generate_for_row_v4(
            row,
            ranks_row,
            rng,
            soft_lo=soft_lo,
            soft_hi=soft_hi,
            focus=focus,
            focus_ratio=focus_ratio,
            hard_density=hard_density,
            preset=preset,
            seed=seed,
            entity_id=entity_id,
        )
    return generate_for_row_v3(
        row,
        ranks_row,
        rng,
        soft_lo=soft_lo,
        soft_hi=min(soft_hi, 3),
        focus=focus,
        focus_ratio=focus_ratio,
        preset=preset,
        seed=seed,
        entity_id=entity_id,
    )


def _checkpoint_paths(out_csv: Path) -> tuple[Path, Path]:
    stem = out_csv.stem
    return (
        out_csv.with_name(f"{stem}.checkpoint.jsonl"),
        out_csv.with_name(f"{stem}.checkpoint_meta.json"),
    )


def _checkpoint_fingerprint(
    *,
    seed: int,
    coverage: float,
    version: str,
    executor: str,
    llm_model: str,
    focus: list[str],
    soft_per_text: str,
    focus_ratio: float,
    hard_density: str,
    pool_name: str,
    n_cover: int,
) -> dict:
    return {
        "seed": int(seed),
        "coverage": round(float(coverage), 6),
        "version": str(version),
        "executor": str(executor),
        "llm_model": str(llm_model or ""),
        "focus_aspects": list(focus or []),
        "soft_per_text": str(soft_per_text),
        "focus_ratio": round(float(focus_ratio), 6),
        "hard_density": str(hard_density),
        "pool_file": str(pool_name),
        "n_cover": int(n_cover),
    }


def _fingerprints_match(saved: dict, current: dict) -> bool:
    if not saved or not current:
        return False
    keys = (
        "seed",
        "version",
        "executor",
        "llm_model",
        "soft_per_text",
        "hard_density",
        "pool_file",
        "n_cover",
    )
    for k in keys:
        if saved.get(k) != current.get(k):
            return False
    try:
        if abs(float(saved.get("coverage") or 0) - float(current.get("coverage") or 0)) > 1e-6:
            return False
        if abs(float(saved.get("focus_ratio") or 0) - float(current.get("focus_ratio") or 0)) > 1e-6:
            return False
    except (TypeError, ValueError):
        return False
    return list(saved.get("focus_aspects") or []) == list(current.get("focus_aspects") or [])


def _load_checkpoint(
    jsonl_path: Path,
    meta_path: Path,
    fingerprint: dict,
) -> tuple[dict[int, tuple[str, bool]], int, int]:
    """Return {entity_id: (text, ok)}, llm_ok, llm_fallback. Empty if mismatch."""
    if not jsonl_path.is_file():
        return {}, 0, 0
    saved_fp: dict = {}
    if meta_path.is_file():
        try:
            saved_fp = json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") or {}
        except Exception:
            saved_fp = {}
    if saved_fp and not _fingerprints_match(saved_fp, fingerprint):
        print(
            "Checkpoint fingerprint mismatch; ignoring existing checkpoint and starting fresh",
            flush=True,
        )
        return {}, 0, 0
    texts: dict[int, tuple[str, bool]] = {}
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                eid = int(rec["entity_id"])
                text = str(rec.get("description_text") or "")
                ok = bool(rec.get("ok", True))
            except Exception:
                continue
            texts[eid] = (text, ok)
    llm_ok = sum(1 for _t, ok in texts.values() if ok)
    llm_fallback = sum(1 for _t, ok in texts.values() if not ok)
    return texts, llm_ok, llm_fallback


def _append_checkpoint(
    jsonl_path: Path,
    lock: threading.Lock,
    entity_id: int,
    text: str,
    ok: bool,
) -> None:
    rec = json.dumps(
        {"entity_id": int(entity_id), "description_text": text, "ok": bool(ok)},
        ensure_ascii=False,
    )
    with lock:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(rec + "\n")
            f.flush()


def _write_checkpoint_meta(
    meta_path: Path,
    fingerprint: dict,
    done: int,
    total: int,
    llm_ok: int,
    llm_fallback: int,
) -> None:
    payload = {
        "fingerprint": fingerprint,
        "done": int(done),
        "total": int(total),
        "llm_ok": int(llm_ok),
        "llm_fallback": int(llm_fallback),
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def inspect_text_checkpoint(run_dir: Path, out_name: str = "text_pool.csv") -> dict:
    """Read checkpoint stats from a text-run directory (used by the run registry)."""
    out_csv = Path(run_dir) / out_name
    jsonl_path, meta_path = _checkpoint_paths(out_csv)
    done = 0
    total = None
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            done = int(data.get("done") or 0)
            total = data.get("total")
            if total is not None:
                total = int(total)
        except Exception:
            done = 0
            total = None
    if (done <= 0 or total is None) and jsonl_path.is_file():
        n = 0
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    n += 1
        done = max(done, n)
    resumable = jsonl_path.is_file() and done > 0
    return {
        "checkpoint_done": done,
        "checkpoint_total": total,
        "resumable": resumable,
        "checkpoint_path": str(jsonl_path.name) if jsonl_path.is_file() else None,
    }


def run(
    pool_path: Path,
    out_csv: Path,
    out_meta: Path,
    seed: int,
    coverage: float,
    limit: int | None = None,
    prefix: str = "ukaudi",
    version: str = "v3",
    focus_aspects: list[str] | None = None,
    soft_per_text: str = "1-4",
    focus_ratio: float = 0.8,
    hard_density: str = "medium",
    executor: str = "llm",
    llm_model: str = "qwen-plus",
    max_workers: int = 6,
    dataset_context: dict | None = None,
    aspect_profiles: list | None = None,
    resume: bool = True,
) -> dict:
    global PROMPT_VERSION, _DATASET_CONTEXT
    executor = str(executor or "llm").strip().lower()
    if executor not in ("llm", "template"):
        executor = "llm"
    if version == "v4":
        PROMPT_VERSION = PROMPT_VERSION_V4_LLM if executor == "llm" else PROMPT_VERSION_V4
    else:
        PROMPT_VERSION = PROMPT_VERSION_V3

    focus = normalize_focus_aspects(focus_aspects)
    soft_lo, soft_hi = parse_soft_per_text(soft_per_text)
    try:
        fr = max(0.0, min(1.0, float(focus_ratio)))
    except Exception:
        fr = 0.8
    hard_density = str(hard_density or "medium").lower()
    if hard_density not in HARD_DENSITY_V4:
        hard_density = "medium"

    df = pd.read_csv(pool_path)
    if "entity_id" not in df.columns:
        raise ValueError(f"{pool_path} missing entity_id")

    ctx = dict(dataset_context or {})
    if aspect_profiles:
        ctx["aspect_profiles"] = aspect_profiles
    # Unify mode once for prompt/opener/hard clues/coverage.
    try:
        from structure.soft_aspects import resolve_generation_mode

        mode = resolve_generation_mode(
            dataset_id=str(ctx.get("dataset_id") or prefix or ""),
            entity_type=str(ctx.get("entity_type") or ""),
            columns=list(ctx.get("columns") or []),
            force=str(ctx.get("generation_mode") or "") or None,
        )
    except Exception:
        mode = "vehicle" if _is_vehicle_schema(df.columns) else "generic"
    ctx["generation_mode"] = mode
    ctx["is_vehicle"] = mode == "vehicle"
    # If focus empty but profiles present, use profile names.
    if not focus and ctx.get("aspect_profiles"):
        focus = normalize_focus_aspects(
            [p.get("name") for p in ctx["aspect_profiles"] if isinstance(p, dict)]
        )
    _DATASET_CONTEXT = ctx

    if limit is not None and limit > 0:
        df = df.head(int(limit)).copy()

    n = len(df)
    rng = np.random.default_rng(seed)
    rank_cols = [
        "year",
        "price",
        "mileage",
        "tax",
        "mpg",
        "engineSize",
        "area",
        "bedroom_count",
        "toward",
    ]
    ranks = {
        c: _percentile_ranks(pd.to_numeric(df[c], errors="coerce"))
        for c in rank_cols
        if c in df.columns
    }

    n_cover = max(0, min(n, int(round(n * float(coverage)))))
    covered_idx = [int(i) for i in rng.choice(n, size=n_cover, replace=False)]
    covered_set = set(covered_idx)
    # Balanced soft-aspect schedule across covered entities (generic / custom focus).
    aspect_schedule = schedule_balanced_aspect_sets(
        len(covered_idx),
        focus,
        soft_lo=soft_lo,
        soft_hi=soft_hi,
        seed=seed,
        focus_ratio=fr,
        generation_mode=mode,
    )
    schedule_by_pos = {
        covered_idx[i]: aspect_schedule[i] for i in range(len(covered_idx))
    }

    if version != "v4":
        clue_keys = list(CLUE_PROBS.keys())
    elif mode == "vehicle":
        clue_keys = [
            "mileage_band",
            "price_band",
            "engine_size",
            "tax_band",
            "mpg_band",
            "running_cost_level",
        ]
    else:
        # Generic clue kinds are named after the dataset's own fields; count as seen.
        clue_keys = []
    aspect_counts: dict[str, int] = {a: 0 for a in ASPECT_WEIGHTS}
    focus_counts: dict[str, int] = {a: 0 for a in ASPECT_WEIGHTS}
    background_counts: dict[str, int] = {a: 0 for a in ASPECT_WEIGHTS}
    clue_counts = {k: 0 for k in clue_keys}

    # Phase 1: field-conditioned clue plans (deterministic given seed)
    plans: list[dict] = []
    for pos in range(n):
        if pos not in covered_set:
            continue
        row = df.iloc[pos]
        eid = int(row["entity_id"])
        ranks_row = {c: float(ranks[c].iloc[pos]) for c in ranks}
        ent_rng = np.random.default_rng(seed + eid * 10007)
        preset = schedule_by_pos.get(pos)
        draft, aspects, clue_kinds, sources, hard_phrases, soft_phrases = generate_for_row(
            row,
            ranks_row,
            ent_rng,
            version=version,
            soft_lo=soft_lo,
            soft_hi=soft_hi,
            focus=focus or None,
            focus_ratio=fr,
            hard_density=hard_density,
            preset=preset,
            seed=seed,
            entity_id=eid,
        )
        for a, src in zip(aspects, sources):
            aspect_counts[a] = aspect_counts.get(a, 0) + 1
            if src == "focus":
                focus_counts[a] = focus_counts.get(a, 0) + 1
            else:
                background_counts[a] = background_counts.get(a, 0) + 1
        for k in clue_kinds:
            clue_counts[k] = clue_counts.get(k, 0) + 1
        used_profiles = [
            p
            for p in (ctx.get("aspect_profiles") or [])
            if isinstance(p, dict) and p.get("name") in set(aspects)
        ]
        plans.append(
            {
                "entity_id": eid,
                "draft": draft,
                "aspects": aspects,
                "sources": sources,
                "clue_kinds": clue_kinds,
                "hard_phrases": hard_phrases,
                "soft_phrases": soft_phrases,
                "soft_profiles": used_profiles,
                "facts": _row_fact_dict(row),
            }
        )

    llm_ok = 0
    llm_fallback = 0
    domain = str(ctx.get("generation_mode") or ("vehicle" if ctx.get("is_vehicle") else "generic"))
    note = (
        f"Synthetic listing-style {domain} description for demo enrichment; "
        "coarse structured clues only; not scraped marketplace reviews; no entity_id."
    )
    if executor == "llm":
        note = (
            f"LLM-generated listing-style {domain} description (field-conditioned v4 plan); "
            "prompt is dataset-context-aware; soft aspects honor profile generation_mode; "
            "not scraped marketplace reviews; no entity_id embedded."
        )
        client, model = _llm_client(llm_model or "qwen-plus")
        workers = max(1, int(max_workers or 6))

        def _one(plan: dict) -> tuple[int, str, bool]:
            try:
                text = _llm_write_listing(
                    client,
                    model,
                    facts=plan["facts"],
                    hard_phrases=plan["hard_phrases"],
                    soft_phrases=plan["soft_phrases"],
                    soft_aspects=plan["aspects"],
                    soft_profiles=plan.get("soft_profiles") or [],
                )
                return plan["entity_id"], text, True
            except Exception as e:
                print(f"LLM fallback entity_id={plan['entity_id']}: {e}")
                return plan["entity_id"], plan["draft"], False

        texts: dict[int, str] = {}
        total_plans = len(plans)
        ckpt_jsonl, ckpt_meta = _checkpoint_paths(out_csv)
        fingerprint = _checkpoint_fingerprint(
            seed=seed,
            coverage=coverage,
            version=version,
            executor="llm",
            llm_model=llm_model or "qwen-plus",
            focus=focus,
            soft_per_text=f"{soft_lo}-{soft_hi}",
            focus_ratio=fr,
            hard_density=hard_density,
            pool_name=pool_path.name,
            n_cover=total_plans,
        )
        if resume:
            loaded, llm_ok, llm_fallback = _load_checkpoint(
                ckpt_jsonl, ckpt_meta, fingerprint
            )
            for eid, (text, _ok) in loaded.items():
                texts[eid] = text
            if loaded:
                print(
                    f"Resuming LLM text generation: {len(loaded)} / {total_plans} "
                    f"already checkpointed (ok={llm_ok} fallback={llm_fallback})",
                    flush=True,
                )
            elif ckpt_jsonl.is_file() or ckpt_meta.is_file():
                for p in (ckpt_jsonl, ckpt_meta):
                    try:
                        if p.is_file():
                            p.unlink()
                    except OSError:
                        pass
        else:
            for p in (ckpt_jsonl, ckpt_meta):
                if p.is_file():
                    p.unlink()

        pending = [p for p in plans if int(p["entity_id"]) not in texts]
        t0 = time.time()
        done = len(texts)
        ckpt_lock = threading.Lock()
        # Spaced "current / total" so preprocess_runners can parse progress.
        print(
            f"LLM text progress: {done} / {total_plans} "
            f"(ok={llm_ok} fallback={llm_fallback} eta_min=0.0)",
            flush=True,
        )
        if pending:
            _write_checkpoint_meta(
                ckpt_meta, fingerprint, done, total_plans, llm_ok, llm_fallback
            )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_one, p) for p in pending]
                newly = 0
                for fut in as_completed(futs):
                    eid, text, ok = fut.result()
                    texts[eid] = text
                    if ok:
                        llm_ok += 1
                    else:
                        llm_fallback += 1
                    done += 1
                    newly += 1
                    _append_checkpoint(ckpt_jsonl, ckpt_lock, eid, text, ok)
                    if done % 10 == 0 or done == total_plans:
                        _write_checkpoint_meta(
                            ckpt_meta,
                            fingerprint,
                            done,
                            total_plans,
                            llm_ok,
                            llm_fallback,
                        )
                        elapsed = max(time.time() - t0, 1e-6)
                        rate = newly / elapsed
                        remain = max(total_plans - done, 0)
                        eta_min = (remain / rate) / 60.0 if rate > 0 else 0.0
                        print(
                            f"LLM text progress: {done} / {total_plans} "
                            f"(ok={llm_ok} fallback={llm_fallback} "
                            f"eta_min={eta_min:.1f})",
                            flush=True,
                        )
        rows_out = []
        for plan in plans:
            eid = plan["entity_id"]
            rows_out.append(
                {
                    "entity_id": eid,
                    "description_text": texts.get(eid, plan["draft"]),
                    "aspects": "|".join(plan["aspects"]),
                    "aspect_sources": "|".join(plan["sources"]),
                    "listing_clues": "|".join(plan["clue_kinds"]),
                    "n_aspects": len(plan["aspects"]),
                    "n_listing_clues": len(plan["clue_kinds"]),
                    "has_text_description": True,
                    "generation_seed": seed,
                    "prompt_version": PROMPT_VERSION,
                    "executor": "llm",
                    "is_synthetic": True,
                    "note": note,
                }
            )
    else:
        rows_out = [
            {
                "entity_id": plan["entity_id"],
                "description_text": plan["draft"],
                "aspects": "|".join(plan["aspects"]),
                "aspect_sources": "|".join(plan["sources"]),
                "listing_clues": "|".join(plan["clue_kinds"]),
                "n_aspects": len(plan["aspects"]),
                "n_listing_clues": len(plan["clue_kinds"]),
                "has_text_description": True,
                "generation_seed": seed,
                "prompt_version": PROMPT_VERSION,
                "executor": "template",
                "is_synthetic": True,
                "note": note,
            }
            for plan in plans
        ]

    out_df = pd.DataFrame(rows_out).sort_values("entity_id").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    if executor == "llm":
        ckpt_jsonl, ckpt_meta = _checkpoint_paths(out_csv)
        for p in (ckpt_jsonl, ckpt_meta):
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass

    n_text = len(out_df)
    def _rate(counts: dict) -> dict:
        keys = list(dict.fromkeys(list(ASPECT_WEIGHTS.keys()) + list((counts or {}).keys())))
        return {
            a: round(counts.get(a, 0) / n_text, 4) if n_text else 0.0
            for a in keys
            if counts.get(a, 0) > 0
        }

    meta = {
        "dataset_prefix": prefix,
        "pool_file": str(pool_path.name),
        "output_file": str(out_csv.name),
        "prompt_version": PROMPT_VERSION,
        "executor": executor,
        "llm_model": (llm_model or "qwen-plus") if executor == "llm" else None,
        "llm_ok": llm_ok if executor == "llm" else None,
        "llm_fallback_template": llm_fallback if executor == "llm" else None,
        "generation_seed": seed,
        "coverage_target": coverage,
        "pool_rows": n,
        "text_rows": n_text,
        "coverage_actual": round(n_text / n, 4) if n else 0.0,
        "missing_text_rows": n - n_text,
        "focus_soft_clues": focus,
        "soft_clues_per_text": f"{soft_lo}-{soft_hi}",
        "focus_ratio": fr,
        "hard_clue_density": hard_density,
        "generation_mode": mode,
        "profile_hash": ctx.get("profile_hash") or "",
        "schema_fingerprint": ctx.get("schema_fingerprint") or "",
        "aspect_profiles": ctx.get("aspect_profiles") or [],
        "aspect_weights": ASPECT_WEIGHTS,
        "aspect_counts_among_text_rows": aspect_counts,
        "aspect_rate_among_text_rows": {
            a: round(aspect_counts[a] / n_text, 4) if n_text else 0.0 for a in aspect_counts
        },
        "actual_sampled_soft_clue_distribution": {
            "focus": _rate(focus_counts),
            "background": _rate(background_counts),
        },
        "listing_clue_probs": CLUE_PROBS if version != "v4" else None,
        "listing_clue_scheme": (
            {
                "strong": "must 1 of {mileage_band, price_band}, then +1 of {mileage, price, engine}",
                "aux": f"optional aux of {{tax_band, mpg_band, running_cost_level}} by hard_density={hard_density}",
                "bands": "fine mileage 10k / price £ bands",
                "soft_aspects": f"{soft_lo}-{soft_hi} focus+background focus_ratio={fr}",
            }
            if version == "v4"
            else {"max_per_text": CLUE_MAX, "probs": CLUE_PROBS, "soft_aspects": f"{soft_lo}-{soft_hi}"}
        ),
        "listing_clue_max_per_text": None if version == "v4" else CLUE_MAX,
        "listing_clue_counts_among_text_rows": clue_counts,
        "listing_clue_rate_among_text_rows": {
            k: round(clue_counts[k] / n_text, 4) if n_text else 0.0 for k in clue_counts
        },
        "method": (
            f"llm_field_conditioned_{version}"
            if executor == "llm"
            else f"template_listing_clues_{version}"
        ),
        "disclaimer": (
            "For demonstration, we generate synthetic listing-style vehicle descriptions "
            "from structured fields (coarse bands only) plus soft evaluation aspects. "
            "Clue selection is field-conditioned and seed-reproducible; surface wording "
            f"is produced by {'an LLM' if executor == 'llm' else 'template phrases'}. "
            "These are not real marketplace reviews; no entity_id is embedded."
        ),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Pool rows: {n}")
    print(f"Version: {version} ({PROMPT_VERSION}) executor={executor}")
    print(f"Focus: {focus or '(full pool)'} ratio={fr} soft={soft_lo}-{soft_hi} hard={hard_density}")
    print(f"Generated text rows: {n_text} ({meta['coverage_actual']*100:.1f}%)")
    if executor == "llm":
        print(f"LLM ok={llm_ok} fallback_template={llm_fallback} model={llm_model}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_meta}")
    for a, r in meta["aspect_rate_among_text_rows"].items():
        if aspect_counts[a]:
            print(f"  aspect {a}: {r:.1%} ({aspect_counts[a]})")
    for k, r in meta["listing_clue_rate_among_text_rows"].items():
        print(f"  clue {k}: {r:.1%} ({clue_counts[k]})")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", type=str, default=None)
    p.add_argument("--prefix", type=str, default="ukaudi")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--coverage", type=float, default=0.70)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--version", choices=["v3", "v4"], default="v4")
    p.add_argument(
        "--focus-aspects",
        type=str,
        default="",
        help="Comma-separated focus soft aspects (UI names ok: family, tech, ...)",
    )
    p.add_argument("--soft-per-text", type=str, default="1-4")
    p.add_argument(
        "--focus-ratio",
        type=float,
        default=0.8,
        help="Probability of sampling remaining soft slots from focus (1.0 = focus only)",
    )
    p.add_argument("--hard-density", choices=["low", "medium", "high"], default="medium")
    p.add_argument(
        "--executor",
        choices=["llm", "template"],
        default="llm",
        help="llm = DashScope/OpenAI wording; template = phrase concatenation fallback",
    )
    p.add_argument("--llm-model", type=str, default="qwen-plus")
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint next to --out and regenerate from scratch",
    )
    p.add_argument(
        "--dataset-context",
        type=str,
        default="",
        help="JSON object or path to JSON with label/entity_type/description/scenario",
    )
    p.add_argument(
        "--aspect-profiles",
        type=str,
        default="",
        help="Path to aspect_profiles.json ({profile_hash, profiles}) or raw profiles list",
    )
    args = p.parse_args()

    pool = Path(args.pool) if args.pool else DEFAULT_POOL
    if not pool.is_absolute():
        pool = HERE / pool
    if args.out:
        out_csv = Path(args.out)
    elif args.version == "v4":
        out_csv = HERE / f"{args.prefix}_text_generated_v4.csv"
    else:
        out_csv = HERE / f"{args.prefix}_text_generated.csv"
    if not out_csv.is_absolute():
        out_csv = HERE / out_csv
    out_meta = out_csv.with_name(out_csv.stem + "_meta.json")
    if not pool.is_file():
        raise FileNotFoundError(f"Missing pool: {pool}")
    dataset_context: dict = {}
    raw_ctx = str(args.dataset_context or "").strip()
    if raw_ctx:
        ctx_path = Path(raw_ctx)
        try:
            if ctx_path.is_file():
                dataset_context = json.loads(ctx_path.read_text(encoding="utf-8"))
            else:
                dataset_context = json.loads(raw_ctx)
        except Exception:
            dataset_context = {}
    aspect_profiles: list = []
    raw_prof = str(args.aspect_profiles or "").strip()
    if raw_prof:
        prof_path = Path(raw_prof)
        try:
            if prof_path.is_file():
                loaded = json.loads(prof_path.read_text(encoding="utf-8"))
            else:
                loaded = json.loads(raw_prof)
            if isinstance(loaded, dict):
                aspect_profiles = loaded.get("profiles") or loaded.get("aspect_profiles") or []
                if loaded.get("profile_hash"):
                    dataset_context["profile_hash"] = loaded["profile_hash"]
            elif isinstance(loaded, list):
                aspect_profiles = loaded
        except Exception:
            aspect_profiles = []
    if aspect_profiles and not dataset_context.get("aspect_profiles"):
        dataset_context["aspect_profiles"] = aspect_profiles
    run(
        pool,
        out_csv,
        out_meta,
        args.seed,
        args.coverage,
        args.limit,
        args.prefix,
        version=args.version,
        focus_aspects=normalize_focus_aspects(args.focus_aspects),
        soft_per_text=args.soft_per_text,
        focus_ratio=args.focus_ratio,
        hard_density=args.hard_density,
        executor=args.executor,
        llm_model=args.llm_model,
        max_workers=args.max_workers,
        dataset_context=dataset_context,
        aspect_profiles=aspect_profiles or None,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()