"""
Optional hard-constraint + bucket soft-rerank for UK Audi GLEAM pilot postprocess.

IMPORTANT (eval hygiene):
  - This module MUST NOT read gold_text.csv / ground_truth entity_id labels.
  - Signals are limited to left structured fields, regex-extractable right-text fields,
    candidate_rank, tfidf_score, and LLM confidence.
  - Gold is only for separate eval_report consumers.

Hard reject (only when a field is extractable from right text):
  - model conflict
  - fuelType / transmission conflict
  - year outside ±1 of left year

Soft only (never hard-reject): engineSize, mileage, price — used in bucket rerank.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

YEAR_TOL = 1

_FUEL_ALIASES = {
    "petrol": "petrol",
    "gasoline": "petrol",
    "diesel": "diesel",
    "hybrid": "hybrid",
    "plug-in hybrid": "hybrid",
    "electric": "electric",
    "ev": "electric",
}
_TRANS_ALIASES = {
    "manual": "manual",
    "automatic": "automatic",
    "semi-auto": "semi-auto",
    "semi auto": "semi-auto",
    "semiauto": "semi-auto",
}


def _norm_token(s: Any) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _norm_fuel(s: Any) -> str:
    t = _norm_token(s)
    return _FUEL_ALIASES.get(t, t)


def _norm_trans(s: Any) -> str:
    t = _norm_token(s)
    return _TRANS_ALIASES.get(t, t)


def _norm_model(s: Any) -> str:
    t = _norm_token(s)
    t = re.sub(r"^audi\s+", "", t)
    return t.strip()


_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_ENGINE_RE = re.compile(r"\b(\d(?:\.\d)?)\s*[lL]\b")
_MILES_BAND_RE = re.compile(
    r"(?:mileage|odometer|miles?)[^\d]{0,24}(\d{1,3})\s*k(?:\s*[–\-to]+\s*(\d{1,3})\s*k)?",
    re.I,
)
_PRICE_BAND_RE = re.compile(
    r"(?:£|budget-wise[^\d]{0,20}|priced[^\d]{0,20})"
    r"\s*(\d{1,3})(?:,(\d{3}))?\s*k?"
    r"(?:\s*[–\-to]+\s*£?\s*(\d{1,3})(?:,(\d{3}))?\s*k?)?",
    re.I,
)
_MODEL_HINTS = (
    "a1",
    "a2",
    "a3",
    "a4",
    "a5",
    "a6",
    "a7",
    "a8",
    "q2",
    "q3",
    "q5",
    "q7",
    "q8",
    "tt",
    "r8",
    "rs3",
    "rs4",
    "rs5",
    "rs6",
    "rs7",
    "s3",
    "s4",
    "s5",
    "sq5",
    "sq7",
)


def extract_right_fields(text: str) -> dict[str, Any]:
    """Best-effort coarse parse from listing-style description. Missing → None."""
    t = text or ""
    low = t.lower()
    out: dict[str, Any] = {
        "model": None,
        "year": None,
        "fuelType": None,
        "transmission": None,
        "engineSize": None,
        "mileage_mid": None,
        "price_mid": None,
    }
    for m in _MODEL_HINTS:
        if re.search(rf"\b{re.escape(m)}\b", low):
            out["model"] = m
            break
    ym = _YEAR_RE.search(t)
    if ym:
        out["year"] = int(ym.group(0))
    for raw, canon in _FUEL_ALIASES.items():
        if re.search(rf"\b{re.escape(raw)}\b", low):
            out["fuelType"] = canon
            break
    for raw, canon in _TRANS_ALIASES.items():
        if re.search(rf"\b{re.escape(raw)}\b", low):
            out["transmission"] = canon
            break
    em = _ENGINE_RE.search(t)
    if em:
        out["engineSize"] = float(em.group(1))
    mm = _MILES_BAND_RE.search(t)
    if mm:
        lo = int(mm.group(1)) * 1000
        hi = int(mm.group(2)) * 1000 if mm.group(2) else lo + 10000
        out["mileage_mid"] = 0.5 * (lo + hi)
    pm = _PRICE_BAND_RE.search(t)
    if pm:
        def _amt(a: str | None, b: str | None) -> int | None:
            if not a:
                return None
            if b:
                return int(a) * 1000 + int(b)
            v = int(a)
            # bare "27" after £ with optional k → thousands if small
            return v * 1000 if v < 1000 else v

        lo = _amt(pm.group(1), pm.group(2))
        hi = _amt(pm.group(3), pm.group(4))
        if lo is not None:
            out["price_mid"] = float(lo if hi is None else 0.5 * (lo + hi))
    return out


def hard_conflict(left: dict[str, Any], right_fields: dict[str, Any]) -> bool:
    """True if an extractable right field clearly conflicts with left."""
    lm = _norm_model(left.get("model"))
    rm = _norm_model(right_fields.get("model"))
    if lm and rm and lm != rm:
        return True

    lf = _norm_fuel(left.get("fuelType"))
    rf = _norm_fuel(right_fields.get("fuelType"))
    if lf and rf and lf != rf:
        return True

    lt = _norm_trans(left.get("transmission"))
    rt = _norm_trans(right_fields.get("transmission"))
    if lt and rt and lt != rt:
        return True

    ly = left.get("year")
    ry = right_fields.get("year")
    if ly is not None and ry is not None and not (isinstance(ly, float) and pd.isna(ly)):
        try:
            if abs(int(ly) - int(ry)) > YEAR_TOL:
                return True
        except (TypeError, ValueError):
            pass
    return False


def soft_agreement_score(left: dict[str, Any], right_fields: dict[str, Any]) -> float:
    """Higher is better; only soft signals (engine / mileage / price)."""
    score = 0.0
    le = pd.to_numeric(left.get("engineSize"), errors="coerce")
    re_ = right_fields.get("engineSize")
    if pd.notna(le) and re_ is not None:
        if abs(float(le) - float(re_)) <= 0.15:
            score += 1.0
        elif abs(float(le) - float(re_)) <= 0.35:
            score += 0.3
        else:
            score -= 0.5

    lm = pd.to_numeric(left.get("mileage"), errors="coerce")
    rm = right_fields.get("mileage_mid")
    if pd.notna(lm) and rm is not None:
        diff = abs(float(lm) - float(rm))
        if diff <= 8000:
            score += 0.8
        elif diff <= 15000:
            score += 0.3
        else:
            score -= 0.3

    lp = pd.to_numeric(left.get("price"), errors="coerce")
    rp = right_fields.get("price_mid")
    if pd.notna(lp) and rp is not None:
        diff = abs(float(lp) - float(rp))
        if diff <= 2000:
            score += 0.6
        elif diff <= 4000:
            score += 0.2
        else:
            score -= 0.2
    return score


def _left_row_dict(left_df: pd.DataFrame, lid: int) -> dict[str, Any]:
    if "id" in left_df.columns:
        hit = left_df[left_df["id"].astype(int) == int(lid)]
        if len(hit):
            return hit.iloc[0].to_dict()
    if 0 <= int(lid) < len(left_df):
        return left_df.iloc[int(lid)].to_dict()
    return {}


def annotate_pairs(
    pairs: pd.DataFrame,
    left_df: pd.DataFrame,
    right_texts: list[str] | pd.Series,
) -> pd.DataFrame:
    """
    Add constraint columns to positive (or all) pairs.
    Does not read gold. right_texts indexed by rtable_id.
    """
    out = pairs.copy()
    reject: list[bool] = []
    soft: list[float] = []
    for r in out.itertuples(index=False):
        lid = int(r.ltable_id)
        rid = int(r.rtable_id)
        left = _left_row_dict(left_df, lid)
        try:
            text = str(right_texts[rid])
        except Exception:
            text = ""
        fields = extract_right_fields(text)
        reject.append(hard_conflict(left, fields))
        soft.append(soft_agreement_score(left, fields))
    out["constraint_reject"] = reject
    out["soft_agree"] = soft
    return out


def filter_hard_constraints(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty or "constraint_reject" not in pairs.columns:
        return pairs.copy()
    return pairs[~pairs["constraint_reject"]].copy()


def bucket_rerank_key(row: pd.Series) -> tuple:
    """
    Soft bucket key after hard filter:
      soft_agree DESC, confidence DESC, tfidf DESC, rank ASC
    """
    soft = float(row["soft_agree"]) if pd.notna(row.get("soft_agree")) else -1e9
    conf = float(row["confidence"]) if pd.notna(row.get("confidence")) else -1.0
    tfidf = float(row["tfidf_score"]) if pd.notna(row.get("tfidf_score")) else -1.0
    rank = int(row["candidate_rank"]) if pd.notna(row.get("candidate_rank")) else 10**9
    return (soft, conf, tfidf, -rank)


def select_top1_bucket(pos: pd.DataFrame) -> pd.DataFrame:
    if pos.empty:
        return pos.copy()
    chosen: list[int] = []
    for _, grp in pos.groupby("ltable_id", sort=False):
        best_i = max(grp.index, key=lambda i: bucket_rerank_key(grp.loc[i]))
        chosen.append(int(best_i))
    return pos.loc[chosen].copy()


def load_right_texts(pilot_dir) -> list[str]:
    from pathlib import Path

    pilot_dir = Path(pilot_dir)
    right_txt = pilot_dir / "right.txt"
    if right_txt.exists():
        return right_txt.read_text(encoding="utf-8").splitlines()
    shuffled = pilot_dir / "text_no_id_shuffled.csv"
    if shuffled.exists():
        df = pd.read_csv(shuffled)
        return df["description_text"].astype(str).tolist()
    raise FileNotFoundError(f"no right texts under {pilot_dir}")


def load_left_structured(pilot_dir) -> pd.DataFrame:
    from pathlib import Path

    pilot_dir = Path(pilot_dir)
    path = pilot_dir / "structured.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)
