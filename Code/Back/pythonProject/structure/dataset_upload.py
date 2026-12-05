"""
Custom Dataset Upload V1 — local temp upload, parse, schema, assess, register.

Does not clean data. Registered datasets appear beside built-in ones via
dataset_profiles/*.json and user_datasets/<id>/raw/data.csv.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT = Path(__file__).resolve().parents[1]
_NEWINPUT = _PROJECT / "input" / "newInput"
PROFILE_DIR = _NEWINPUT / "dataset_profiles"

# Limits (overridable via env)
MAX_UPLOAD_BYTES = int(os.environ.get("DATASET_UPLOAD_MAX_BYTES", str(25 * 1024 * 1024)))
MAX_ROWS = int(os.environ.get("DATASET_UPLOAD_MAX_ROWS", "50000"))
MAX_COLS = int(os.environ.get("DATASET_UPLOAD_MAX_COLS", "80"))
MIN_NUMERIC_CANDIDATES = 4
NAME_MAX_LEN = 80
DESC_MAX_LEN = 2000

ALLOWED_EXT = {".csv", ".tsv", ".txt", ".xlsx"}
MAX_XLSX_UNCOMPRESSED = 80 * 1024 * 1024
MAX_XLSX_PARTS = 256
_XLSX_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XLSX_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_XLSX_BUILTIN_DATES = {14, 15, 16, 17, 18, 19, 20, 21, 22, 45, 46, 47}


def storage_root() -> Path:
    env = os.environ.get("DATASET_STORAGE_ROOT", "").strip()
    if env:
        root = Path(env)
    else:
        root = _NEWINPUT
    root.mkdir(parents=True, exist_ok=True)
    return root


def uploads_tmp_root() -> Path:
    d = storage_root() / "uploads_tmp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def user_datasets_root() -> Path:
    d = storage_root() / "user_datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


class LocalStorageBackend:
    """Minimal local filesystem backend for upload module only."""

    def __init__(self, root: Path | None = None):
        self.root = root or storage_root()

    def save(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def load(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def exists(self, rel: str) -> bool:
        return (self.root / rel).is_file()

    def delete(self, rel: str) -> None:
        path = self.root / rel
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _upload_dir(upload_id: str) -> Path:
    return uploads_tmp_root() / upload_id


def _meta_path(upload_id: str) -> Path:
    return _upload_dir(upload_id) / "upload_meta.json"


def _read_meta(upload_id: str) -> dict:
    path = _meta_path(upload_id)
    if not path.is_file():
        raise FileNotFoundError(f"upload not found: {upload_id}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(
            f"upload meta is empty or corrupted ({upload_id}); re-open from Resume or re-upload"
        )
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"upload meta is corrupted ({upload_id}): {e}; re-open from Resume or re-upload"
        ) from e
    if not isinstance(doc, dict):
        raise ValueError(f"upload meta is invalid ({upload_id})")
    return doc


_META_LOCKS: dict[str, threading.Lock] = {}
_META_LOCKS_GUARD = threading.Lock()


def _meta_lock(upload_id: str) -> threading.Lock:
    with _META_LOCKS_GUARD:
        lock = _META_LOCKS.get(upload_id)
        if lock is None:
            lock = threading.Lock()
            _META_LOCKS[upload_id] = lock
        return lock


def _replace_file(src: Path, dst: Path) -> None:
    """Replace dst with src. Retry when Windows still has dst open for reading."""
    delay = 0.05
    last: OSError | None = None
    for _ in range(20):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            # 32: sharing violation. 5: access denied. 13: EACCES.
            if winerror not in (5, 32) and exc.errno not in (13,):
                raise
            last = exc
            time.sleep(delay)
            delay = min(delay * 1.4, 0.35)
    if last is not None:
        raise last


def _write_meta(upload_id: str, meta: dict) -> dict:
    d = _upload_dir(upload_id)
    d.mkdir(parents=True, exist_ok=True)
    meta["updated_at"] = _now_iso()
    path = _meta_path(upload_id)
    payload = json.dumps(meta, ensure_ascii=False, indent=2)
    # Unique temp name: two requests must not share upload_meta.json.tmp.
    # Replace is retried because a concurrent read keeps the destination open
    # on Windows (WinError 32).
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with _meta_lock(upload_id):
        tmp.write_text(payload, encoding="utf-8")
        try:
            _replace_file(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    return meta


def _slim_transform_slot(slot: dict | None) -> dict:
    """Drop typed_values / bulky attempt rows from API payloads."""
    if not isinstance(slot, dict):
        return _empty_transform_slot()
    out = {
        "draft": slot.get("draft"),
        "review_hint": slot.get("review_hint"),
        "stale_reason": slot.get("stale_reason"),
        "attempts": [],
        "accepted": None,
    }
    for att in slot.get("attempts") or []:
        if not isinstance(att, dict):
            continue
        out["attempts"].append(
            {k: v for k, v in att.items() if k != "typed_values"}
        )
    accepted = slot.get("accepted")
    if isinstance(accepted, dict):
        out["accepted"] = {k: v for k, v in accepted.items() if k != "typed_values"}
    return out


def public_upload_view(meta: dict) -> dict:
    """Copy of upload meta safe for HTTP JSON (no per-row typed_values)."""
    if not isinstance(meta, dict):
        return {}
    view = dict(meta)
    transforms = meta.get("transforms")
    if isinstance(transforms, dict):
        view["transforms"] = {
            name: _slim_transform_slot(slot if isinstance(slot, dict) else None)
            for name, slot in transforms.items()
        }
    ders = meta.get("derivations")
    if isinstance(ders, dict):
        slim_ders = {}
        for der_id, der in ders.items():
            if not isinstance(der, dict):
                continue
            d = dict(der)
            if isinstance(d.get("transform"), dict):
                d["transform"] = _slim_transform_slot(d.get("transform"))
            slim_ders[der_id] = d
        view["derivations"] = slim_ders
    return view


def create_upload(filename: str, data: bytes) -> dict:
    if not data:
        raise ValueError("empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"file exceeds size limit ({MAX_UPLOAD_BYTES} bytes)")
    ext = Path(filename or "data.csv").suffix.lower()
    if ext == ".xls":
        raise ValueError("old .xls is not supported; save as .xlsx or CSV")
    if ext not in ALLOWED_EXT:
        raise ValueError(f"unsupported extension {ext}; allow CSV/TSV/XLSX")
    if ext == ".xlsx":
        if data[:2] != b"PK":
            raise ValueError("file is not a valid .xlsx workbook")
    elif data[:2] == b"PK":
        raise ValueError("compressed uploads are not accepted for CSV/TSV; use .xlsx or a text file")
    upload_id = "up_" + uuid.uuid4().hex[:12]
    d = _upload_dir(upload_id)
    d.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^\w.\-]+", "_", Path(filename).name)[:120] or "data.csv"
    raw_path = d / "original" / safe_name
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(data)
    digest = _sha256_bytes(data)
    meta = {
        "upload_id": upload_id,
        "status": "uploaded",
        "original_filename": safe_name,
        "original_path": str(raw_path.relative_to(storage_root())).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": len(data),
        "created_at": _now_iso(),
        "parse_config": None,
        "parse_result": None,
        "schema": None,
        "schema_revision": 0,
        "assessment": None,
        "assessment_revision": 0,
        "assessment_stale": True,
        "imported_dataset_id": None,
    }
    return _write_meta(upload_id, meta)


def _detect_delimiter(sample: str, default: str = ",") -> str:
    if sample.count("\t") > sample.count(",") and sample.count("\t") > sample.count(";"):
        return "\t"
    if sample.count(";") > sample.count(",") * 1.5:
        return ";"
    return default


def _xlsx_local(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[-1]
    return tag


def _xlsx_col_index(cell_ref: str) -> int:
    letters = []
    for ch in cell_ref:
        if ch.isalpha():
            letters.append(ch.upper())
        else:
            break
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _xlsx_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    parts = []
    if _xlsx_local(node.tag) == "t" and node.text:
        parts.append(node.text)
    for child in node.iter():
        if child is node:
            continue
        if _xlsx_local(child.tag) == "t" and child.text:
            parts.append(child.text)
    return "".join(parts)


def _xlsx_is_date_format(code: str) -> bool:
    raw = code or ""
    cleaned = re.sub(r'"[^"]*"', "", raw).lower()
    if not cleaned:
        return False
    has_day = "d" in cleaned
    has_year = "y" in cleaned
    has_month = "m" in cleaned
    has_hour = "h" in cleaned
    if has_hour and not has_year and not has_day:
        return False
    return (has_year or has_day) and (has_month or has_day or has_year)


def _xlsx_date_string(value: float, date1904: bool) -> str:
    base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    days = int(value)
    seconds = int(round((value - days) * 86400))
    stamp = base + timedelta(days=days, seconds=seconds)
    if seconds:
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    return stamp.strftime("%Y-%m-%d")


def _xlsx_number_string(value: float, as_date: bool, date1904: bool) -> str:
    if as_date:
        try:
            return _xlsx_date_string(value, date1904)
        except (OverflowError, ValueError, OSError):
            pass
    if abs(value) < 1e15 and float(value).is_integer():
        return str(int(value))
    return format(value, ".15g")


def _xlsx_date_style_ids(zf: zipfile.ZipFile) -> set[int]:
    if "xl/styles.xml" not in zf.namelist():
        return set()
    root = ET.fromstring(zf.read("xl/styles.xml"))
    custom: dict[int, bool] = {}
    for child in root.iter():
        if _xlsx_local(child.tag) != "numFmt":
            continue
        fmt_id = child.attrib.get("numFmtId")
        if fmt_id is None:
            continue
        custom[int(fmt_id)] = _xlsx_is_date_format(child.attrib.get("formatCode") or "")
    date_xf: set[int] = set()
    xfs = None
    for child in root.iter():
        if _xlsx_local(child.tag) == "cellXfs":
            xfs = child
            break
    if xfs is None:
        return set()
    for idx, xf in enumerate(list(xfs)):
        if _xlsx_local(xf.tag) != "xf":
            continue
        fmt_id = int(xf.attrib.get("numFmtId") or 0)
        if fmt_id in _XLSX_BUILTIN_DATES or custom.get(fmt_id):
            date_xf.add(idx)
    return date_xf


def _xlsx_sheet_targets(zf: zipfile.ZipFile) -> tuple[list[tuple[str, str]], bool]:
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    date1904 = False
    sheets: list[tuple[str, str]] = []
    for child in workbook.iter():
        local = _xlsx_local(child.tag)
        if local == "workbookPr" and child.attrib.get("date1904") in ("1", "true"):
            date1904 = True
        if local == "sheet":
            name = child.attrib.get("name") or "Sheet"
            rel = child.attrib.get(f"{{{_XLSX_REL}}}id") or ""
            sheets.append((name, rel))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    targets = {}
    for rel in rels:
        if _xlsx_local(rel.tag) != "Relationship":
            continue
        targets[rel.attrib.get("Id") or ""] = rel.attrib.get("Target") or ""
    ordered = []
    for name, rel_id in sheets:
        target = (targets.get(rel_id) or "").lstrip("/")
        if target.startswith("xl/"):
            path = target
        else:
            path = "xl/" + target
        ordered.append((name, path))
    return ordered, date1904


def _xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    out = []
    for child in list(root):
        if _xlsx_local(child.tag) == "si":
            out.append(_xlsx_text(child))
    return out


def _xlsx_sheet_rows(
    zf: zipfile.ZipFile,
    sheet_path: str,
    shared: list[str],
    date_styles: set[int],
    date1904: bool,
) -> list[list[str]]:
    if sheet_path not in zf.namelist():
        raise ValueError(f"worksheet missing inside xlsx: {sheet_path}")
    rows: list[list[str]] = []
    # Stream so a large sheet stops at the row cap instead of building the whole file.
    with zf.open(sheet_path) as handle:
        context = ET.iterparse(handle, events=("end",))
        for _event, elem in context:
            if _xlsx_local(elem.tag) != "row":
                continue
            if len(rows) > MAX_ROWS:
                elem.clear()
                raise ValueError(f"too many rows (>{MAX_ROWS})")
            width = 0
            cells: dict[int, str] = {}
            for cell in list(elem):
                if _xlsx_local(cell.tag) != "c":
                    continue
                idx = _xlsx_col_index(cell.attrib.get("r") or "")
                if idx >= MAX_COLS:
                    elem.clear()
                    raise ValueError(f"too many columns (>{MAX_COLS})")
                kind = cell.attrib.get("t") or ""
                style = int(cell.attrib.get("s") or 0)
                value_node = None
                for node in list(cell):
                    if _xlsx_local(node.tag) == "v":
                        value_node = node
                        break
                text = ""
                if kind == "inlineStr":
                    text = _xlsx_text(cell)
                elif kind == "s" and value_node is not None and value_node.text:
                    try:
                        text = shared[int(value_node.text)]
                    except (ValueError, IndexError):
                        text = ""
                elif kind == "b" and value_node is not None and value_node.text:
                    text = "1" if value_node.text.strip() in ("1", "true") else "0"
                elif kind in ("e", "str") and (value_node is None or not (value_node.text or "").strip()):
                    text = ""
                elif value_node is not None and value_node.text not in (None, ""):
                    raw = value_node.text.strip()
                    try:
                        number = float(raw)
                    except ValueError:
                        text = raw
                    else:
                        text = _xlsx_number_string(number, style in date_styles, date1904)
                if text.startswith("="):
                    text = ""
                if idx >= 0:
                    cells[idx] = text
                    width = max(width, idx + 1)
            row = [cells.get(i, "") for i in range(width)]
            if any(cell.strip() for cell in row):
                rows.append(row)
            elem.clear()
    return rows


def _dataframe_from_xlsx(path: Path, *, header_row: bool) -> tuple[pd.DataFrame, dict]:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise ValueError("file is not a valid .xlsx workbook") from e
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_XLSX_PARTS:
            raise ValueError("xlsx contains too many internal files")
        expanded = sum(info.file_size for info in infos)
        if expanded > MAX_XLSX_UNCOMPRESSED:
            raise ValueError("xlsx expands beyond the size limit")
        if "xl/workbook.xml" not in zf.namelist():
            raise ValueError("file is not a valid .xlsx workbook")
        sheets, date1904 = _xlsx_sheet_targets(zf)
        if not sheets:
            raise ValueError("xlsx has no worksheets")
        shared = _xlsx_shared_strings(zf)
        date_styles = _xlsx_date_style_ids(zf)
        chosen_name = None
        chosen_rows: list[list[str]] | None = None
        other_nonempty: list[str] = []
        for name, sheet_path in sheets:
            rows = _xlsx_sheet_rows(zf, sheet_path, shared, date_styles, date1904)
            if not rows:
                continue
            if chosen_rows is None:
                chosen_name = name
                chosen_rows = rows
            else:
                other_nonempty.append(name)
        if not chosen_rows or not chosen_name:
            raise ValueError(
                "xlsx worksheet is empty. If cells contain only formulas, "
                "save the workbook in Excel so values are cached, or export CSV."
            )
    width = max(len(row) for row in chosen_rows)
    padded = [row + [""] * (width - len(row)) for row in chosen_rows]
    if header_row:
        header = padded[0]
        body = padded[1:]
        names = []
        for i, cell in enumerate(header):
            label = cell.strip() or f"col_{i+1}"
            names.append(label)
        df = pd.DataFrame(body, columns=names)
    else:
        df = pd.DataFrame(padded, columns=[f"col_{i+1}" for i in range(width)])
    df = df.replace("", pd.NA)
    info = {
        "sheet": chosen_name,
        "other_sheets": other_nonempty,
    }
    return df, info


def parse_upload(
    upload_id: str,
    *,
    encoding: str | None = None,
    delimiter: str | None = None,
    header_row: bool = True,
) -> dict:
    meta = _read_meta(upload_id)
    rel = meta.get("original_path")
    path = storage_root() / rel
    if not path.is_file():
        raise FileNotFoundError("original upload file missing")

    encodings = []
    if encoding:
        encodings.append(encoding)
    encodings.extend(["utf-8-sig", "utf-8", "latin-1", "cp1252"])

    last_err = None
    df = None
    used_enc = None
    used_delim = delimiter
    xlsx_info = None
    if path.suffix.lower() == ".xlsx":
        df, xlsx_info = _dataframe_from_xlsx(path, header_row=header_row)
        used_enc = None
        used_delim = None
    raw_bytes = b"" if xlsx_info is not None else path.read_bytes()
    for enc in encodings:
        if xlsx_info is not None:
            break
        try:
            text = raw_bytes.decode(enc)
            if used_delim is None:
                used_delim = _detect_delimiter(text[:8192])
            from io import StringIO

            df = pd.read_csv(
                StringIO(text),
                sep=used_delim or ",",
                header=0 if header_row else None,
                dtype=str,
                keep_default_na=False,
                na_values=["", "NA", "N/A", "null", "NULL", "NaN", "nan"],
            )
            if not header_row:
                df.columns = [f"col_{i+1}" for i in range(len(df.columns))]
            used_enc = enc
            break
        except Exception as e:
            last_err = e
            df = None
            continue
    if df is None:
        raise ValueError(f"failed to parse file: {last_err}")
    if xlsx_info is not None and not header_row:
        df.columns = [f"col_{i+1}" for i in range(len(df.columns))]

    # Normalize column names: strip, disallow empty/dup
    cols = [str(c).strip() for c in df.columns]
    if any(not c for c in cols):
        raise ValueError("empty column name(s); fix header row")
    if len(cols) != len(set(cols)):
        raise ValueError("duplicate column names")
    df.columns = cols

    if df.shape[0] == 0:
        raise ValueError("no data rows")
    if df.shape[1] == 0:
        raise ValueError("no columns")
    if df.shape[0] > MAX_ROWS:
        raise ValueError(f"too many rows ({df.shape[0]} > {MAX_ROWS})")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"too many columns ({df.shape[1]} > {MAX_COLS})")

    parsed_path = _upload_dir(upload_id) / "parsed.csv"
    df.to_csv(parsed_path, index=False)

    columns = []
    for name in df.columns:
        series = df[name]
        missing = float(series.isna().mean()) if len(series) else 1.0
        samples = [
            None if (isinstance(v, float) and np.isnan(v)) else (None if pd.isna(v) else str(v))
            for v in series.head(5).tolist()
        ]
        role, detected, semantic = _infer_role_and_type(name, series)
        columns.append(
            {
                "name": name,
                "detected_type": detected,
                "semantic_type": semantic,
                "role": role,
                "missing_pct": round(missing * 100, 2),
                "sample_values": samples,
                "description": "",
                "unit": "",
                "description_source": "",
            }
        )

    parse_result = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "preview_rows": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }
    if xlsx_info is not None:
        parse_result["xlsx_sheet"] = xlsx_info["sheet"]
        parse_result["xlsx_other_sheets"] = xlsx_info["other_sheets"]
    meta["status"] = "parsed"
    meta["parse_config"] = {
        "format": "xlsx" if xlsx_info is not None else ("tsv" if used_delim == "\t" else "csv"),
        "encoding": used_enc,
        "delimiter": used_delim,
        "header_row": 1 if header_row else 0,
        "sheet": None if xlsx_info is None else xlsx_info["sheet"],
    }
    meta["parse_result"] = parse_result
    meta["assessment"] = None
    meta["assessment_stale"] = True
    meta["schema_revision"] = int(meta.get("schema_revision") or 0)
    # Seed schema from parse if empty
    if not meta.get("schema"):
        meta["schema"] = {
            "display_name": "",
            "description": "",
            "entity_type": "other",
            "id_strategy": {"kind": "generate_internal"},
            "columns": [
                {
                    "name": c["name"],
                    "role": c["role"],
                    "detected_type": c["detected_type"],
                    "semantic_type": c.get("semantic_type") or "",
                    "description": "",
                    "unit": "",
                }
                for c in columns
            ],
        }
    else:
        # Mark stale assessment when re-parse
        meta["assessment_stale"] = True
    return _write_meta(upload_id, meta)


SEMANTIC_TYPES = (
    "numeric",
    "binary",
    "ordinal",
    "nominal",
    "free_text",
    "datetime",
    "identifier",
)
# Role is derived from semantic type. Ignore is an exclude flag, not a semantic type.
ROLE_FOR_SEMANTIC = {
    "numeric": "preference_candidate",
    "binary": "preference_candidate",
    "ordinal": "preference_candidate",
    "nominal": "filter_only",
    "free_text": "description",
    "datetime": "metadata",
    "identifier": "entity_key",
    "continuous_numeric": "preference_candidate",
    "discrete_numeric": "preference_candidate",
    "text": "description",
}
CORE4_READY_SEMANTICS = {"numeric", "binary", "continuous_numeric", "discrete_numeric"}
PREFERENCE_ROLES = {"preference_candidate", "numeric_attribute"}
_BOOLISH = {"yes", "no", "true", "false", "y", "n"}


def normalize_semantic(value: str | None, fallback: str = "nominal") -> str:
    raw = str(value or "").strip()
    if raw in ("continuous_numeric", "discrete_numeric"):
        return "numeric"
    if raw in ("text", "text_description"):
        return "free_text"
    if raw in ("categorical", "categorical_attribute"):
        return "nominal"
    if raw in SEMANTIC_TYPES:
        return raw
    fb = str(fallback or "nominal")
    if fb in ("continuous_numeric", "discrete_numeric"):
        return "numeric"
    if fb == "text":
        return "free_text"
    return fb if fb in SEMANTIC_TYPES else "nominal"


def role_for_column(semantic: str, excluded: bool) -> str:
    if excluded:
        return "ignore"
    return ROLE_FOR_SEMANTIC.get(semantic, "filter_only")


def _infer_role_and_type(name: str, series: pd.Series) -> tuple[str, str, str]:
    """Return role, physical data type, semantic type.

    Physical type is how the cells are stored. Semantic type is the meaning.
    Role is derived from the semantic type.
    """
    low = str(name).strip().lower()
    if low in ("id", "entity_id", "listing_id", "row_id", "source_row") or low.endswith("_id"):
        return "entity_key", "string", "identifier"
    coerced = pd.to_numeric(series, errors="coerce")
    non_null = int(series.notna().sum())
    if non_null and coerced.notna().sum() / max(non_null, 1) >= 0.85:
        vals = coerced.dropna()
        nunique = int(vals.nunique())
        semantic = "binary" if nunique <= 2 else "numeric"
        return role_for_column(semantic, False), "numeric", semantic
    sample = series.dropna().astype(str).head(40)
    labels = {v.strip().lower() for v in sample.tolist() if str(v).strip()}
    if labels and labels <= _BOOLISH and len(labels) <= 2:
        return "preference_candidate", "string", "binary"
    if len(sample) and sample.str.len().mean() > 40:
        return "description", "string", "free_text"
    if any(k in low for k in ("date", "time", "timestamp")):
        return "metadata", "datetime", "datetime"
    return "filter_only", "string", "nominal"


def update_schema(upload_id: str, body: dict) -> dict:
    meta = _read_meta(upload_id)
    if not meta.get("parse_result"):
        raise ValueError("parse the upload before saving schema")
    name = str(body.get("display_name") or body.get("name") or "").strip()
    desc = str(body.get("description") or "").strip()
    if not name:
        raise ValueError("display_name is required")
    if len(name) > NAME_MAX_LEN:
        raise ValueError(f"display_name too long (max {NAME_MAX_LEN})")
    if not desc:
        raise ValueError("description is required")
    if len(desc) > DESC_MAX_LEN:
        raise ValueError(f"description too long (max {DESC_MAX_LEN})")

    entity_type = str(body.get("entity_type") or "other").strip() or "other"
    id_strategy = body.get("id_strategy") or {"kind": "generate_internal"}
    if not isinstance(id_strategy, dict):
        raise ValueError("id_strategy must be an object")
    kind = id_strategy.get("kind") or "generate_internal"
    if kind not in ("generate_internal", "source_column"):
        raise ValueError("id_strategy.kind must be generate_internal or source_column")

    parsed_cols = {c["name"]: c for c in (meta["parse_result"] or {}).get("columns") or []}
    prev_cols = {c["name"]: c for c in ((meta.get("schema") or {}).get("columns") or [])}
    transforms = meta.setdefault("transforms", {})
    incoming = body.get("columns")
    if incoming is None:
        columns = (meta.get("schema") or {}).get("columns") or [
            {
                "name": c["name"],
                "role": c["role"],
                "detected_type": c["detected_type"],
                "semantic_type": c.get("semantic_type") or "",
                "description": "",
                "unit": "",
            }
            for c in parsed_cols.values()
        ]
    else:
        columns = []
        for item in incoming:
            n = str(item.get("name") or "").strip()
            if n not in parsed_cols:
                raise ValueError(f"unknown column: {n}")
            semantic = normalize_semantic(
                item.get("semantic_type"),
                parsed_cols[n].get("semantic_type") or "nominal",
            )
            if "included" in item:
                included = bool(item.get("included"))
                excluded = not included
            else:
                excluded = bool(item.get("excluded")) or str(item.get("role") or "") == "ignore"
                included = not excluded
            role = role_for_column(semantic, excluded)
            unit = str(item.get("unit") or "")[:40] if semantic == "numeric" else ""
            previous = prev_cols.get(n) or {}
            prev_desc = str(previous.get("description") or "")
            prev_unit = str(previous.get("unit") or "")
            new_desc = str(item.get("description") or "")[:500]
            slot = transforms.setdefault(n, _empty_transform_slot())
            accepted = slot.get("accepted")
            if accepted and previous.get("semantic_type") != semantic:
                slot["accepted"] = None
                slot["review_hint"] = None
                slot["stale_reason"] = "semantic_type_changed"
            elif accepted and (prev_desc != new_desc or prev_unit != unit):
                slot["review_hint"] = (
                    "Column description or unit changed. Review whether the accepted "
                    "transform still matches the field meaning. Re-run only if the rule "
                    "or target semantics changed."
                )
            accepted = slot.get("accepted")
            columns.append(
                {
                    "name": n,
                    "role": role,
                    "excluded": excluded,
                    "included": included,
                    "detected_type": item.get("detected_type") or parsed_cols[n]["detected_type"],
                    "semantic_type": semantic,
                    "description": new_desc,
                    "unit": unit,
                    "description_source": "user" if new_desc.strip() else "",
                    "transform_status": _transform_status_for_column(n, semantic, slot, previous),
                    "transform_hash": (accepted or {}).get("rule_hash") or "",
                }
            )

    if kind == "source_column":
        col = str(id_strategy.get("column") or "").strip()
        if col not in parsed_cols:
            raise ValueError("id_strategy.column must be an existing column")
        df = pd.read_csv(_upload_dir(upload_id) / "parsed.csv")
        s = df[col]
        if s.isna().any() or (s.astype(str).str.strip() == "").any():
            raise ValueError(f"entity id column '{col}' has empty values")
        if int(s.nunique(dropna=False)) != len(s):
            raise ValueError(f"entity id column '{col}' is not unique")

    schema = {
        "display_name": name,
        "description": desc,
        "entity_type": entity_type,
        "id_strategy": {"kind": kind, **({"column": id_strategy.get("column")} if kind == "source_column" else {})},
        "columns": columns,
    }
    prev = meta.get("schema")
    meta["schema"] = schema
    meta["schema_revision"] = int(meta.get("schema_revision") or 0) + 1
    if prev != schema:
        meta["assessment_stale"] = True

    # Persist Include flags for derived attributes (same save as source columns).
    # Without this, Step2 checkbox state can race / stay only in the browser and
    # assess / Next would still see stale included values on disk.
    incoming_ders = body.get("derivations")
    if isinstance(incoming_ders, list):
        ders = meta.setdefault("derivations", {})
        for item in incoming_ders:
            if not isinstance(item, dict):
                continue
            der_id = str(item.get("derivation_id") or item.get("attribute_id") or "").strip()
            if not der_id or der_id not in ders:
                continue
            if "included" in item:
                ders[der_id]["included"] = bool(item.get("included"))
                meta["assessment_stale"] = True

    meta["status"] = "schema_draft"
    return _write_meta(upload_id, meta)


def _empty_transform_slot() -> dict:
    return {"draft": None, "attempts": [], "accepted": None, "review_hint": None, "stale_reason": None}


def _transform_status_for_column(name: str, semantic: str, slot: dict, previous: dict | None = None) -> str:
    from structure.dataset_transform import TRANSFORM_SEMANTICS

    accepted = slot.get("accepted")
    if accepted:
        return "accepted"
    if slot.get("stale_reason"):
        return "stale"
    if slot.get("attempts"):
        return "reported"
    if slot.get("draft"):
        return "draft"
    if semantic in TRANSFORM_SEMANTICS:
        # Already finite numeric/binary cells can skip a rule.
        if semantic in CORE4_READY_SEMANTICS and (previous or {}).get("detected_type") == "numeric":
            return "ready_raw"
        return "needs_conversion"
    return "not_applicable"


def _coerce_typed_cell(value):
    """Keep Accept numeric scores as float; preserve non-numeric labels."""
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null", "<na>"):
        return float("nan")
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def _typed_series_from_accepted(accepted: dict | None, length: int) -> pd.Series | None:
    if not accepted:
        return None
    values = accepted.get("typed_values")
    if not isinstance(values, list) or len(values) != length:
        return None
    out = []
    for item in values:
        if not isinstance(item, dict) or item.get("status") != "success":
            out.append(float("nan"))
        else:
            out.append(_coerce_typed_cell(item.get("value")))
    return pd.Series(out, dtype=object)


_TYPED_CHART_SEMANTICS = {
    "numeric",
    "binary",
    "ordinal",
    "continuous_numeric",
    "discrete_numeric",
}


def _chart_series_from_slot(
    raw: pd.Series,
    slot: dict | None,
    semantic: str,
) -> tuple[pd.Series, str, str, pd.Series | None]:
    """Prefer accepted typed values for quality charts.

    Returns (series, value_source, chart_semantic, source_text_or_none).
    When typed values exist, binary/ordinal are charted as numeric scores
    (the Accept output), not the raw source strings.
    """
    sem = normalize_semantic(semantic, "nominal")
    accepted = (slot or {}).get("accepted") if isinstance(slot, dict) else None
    typed = _typed_series_from_accepted(accepted, len(raw)) if accepted else None
    if typed is not None and sem in _TYPED_CHART_SEMANTICS:
        # Scores from Accept — do not fall back to raw composite text for bars.
        chart_sem = "numeric" if sem in ("binary", "ordinal") else sem
        return typed, "accepted_transform", chart_sem, None
    return raw, "raw", sem, raw


def _level_order_from_slot(slot: dict | None) -> tuple[list[str], str]:
    """Confirmed ordinal labels (accepted rule, else draft) and extract mode."""
    if not isinstance(slot, dict):
        return [], "none"
    rule = ((slot.get("accepted") or {}).get("rule")) or slot.get("draft") or {}
    if not isinstance(rule, dict) or rule.get("op") != "ordinal_map":
        return [], "none"
    params = rule.get("params") or {}
    labels = []
    for item in params.get("levels") or []:
        if isinstance(item, dict) and str(item.get("label") or "").strip():
            labels.append(str(item["label"]).strip())
    extract = str(params.get("extract") or "none")
    if extract not in ("none", "before_paren"):
        extract = "none"
    return labels, extract


def _text_before_paren(text: str) -> str:
    match = re.match(r"^(.+?)\s*[（(]", str(text or "").strip())
    return match.group(1).strip() if match else str(text or "").strip()


def _nonempty_text(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=object)
    mask = series.notna()
    text = series.where(mask).astype(str).str.strip()
    blank = text.eq("") | text.str.lower().isin(["nan", "none", "null", "<na>"])
    return text.where(mask & ~blank)


def _bar_items(pairs: list[tuple[str, int]], total: int) -> list[dict]:
    denom = max(int(total), 1)
    return [
        {"label": str(label), "count": int(count), "share": round(int(count) / denom, 4)}
        for label, count in pairs
        if str(label) != ""
    ]


def _outlier_marks(values: np.ndarray) -> list[dict]:
    """Aggregate outlier observations so a large cloud stays readable.

    The returned count on each mark is the full count in that value or bin.
    outlier_count on the box plot remains the unsampled total.
    """
    if values is None or len(values) == 0:
        return []
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return []
    if np.all(np.isclose(arr, np.round(arr), atol=1e-6)):
        keys = np.round(arr).astype(np.int64)
        vc = pd.Series(keys).value_counts().sort_index()
        if len(vc) <= 40:
            return [{"value": float(k), "count": int(v)} for k, v in vc.items()]
    else:
        keys = np.round(arr, 2)
        vc = pd.Series(keys).value_counts().sort_index()
        if len(vc) <= 40:
            return [{"value": float(k), "count": int(v)} for k, v in vc.items()]
    counts, edges = np.histogram(arr, bins=28)
    marks = []
    for i, count in enumerate(counts):
        n = int(count)
        if n <= 0:
            continue
        marks.append(
            {
                "value": float((edges[i] + edges[i + 1]) / 2.0),
                "count": n,
                "lo": round(float(edges[i]), 4),
                "hi": round(float(edges[i + 1]), 4),
            }
        )
    return marks


def _boxplot_payload(arr: np.ndarray) -> dict:
    finite = np.asarray(arr, dtype=float)
    finite = finite[np.isfinite(finite)]
    q1 = float(np.quantile(finite, 0.25))
    median = float(np.quantile(finite, 0.5))
    q3 = float(np.quantile(finite, 0.75))
    iqr = q3 - q1
    fence_lo = q1 - 1.5 * iqr
    fence_hi = q3 + 1.5 * iqr
    inside = finite[(finite >= fence_lo) & (finite <= fence_hi)]
    # Whiskers stop at the furthest actual observation inside the fences.
    whisker_lo = float(inside.min()) if len(inside) else q1
    whisker_hi = float(inside.max()) if len(inside) else q3
    outliers = finite[(finite < fence_lo) | (finite > fence_hi)]
    return {
        "rule": "1.5 IQR",
        "min": float(finite.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "fence_lo": float(fence_lo),
        "fence_hi": float(fence_hi),
        "whisker_lo": whisker_lo,
        "whisker_hi": whisker_hi,
        "outlier_count": int(len(outliers)),
        "outlier_marks": _outlier_marks(outliers),
    }


def _histogram_payload(arr: np.ndarray) -> dict:
    finite = arr[np.isfinite(arr)].astype(float)
    vmin = float(finite.min())
    vmax = float(finite.max())
    p1 = float(np.quantile(finite, 0.01))
    p99 = float(np.quantile(finite, 0.99))
    span = max(vmax - vmin, 0.0)
    body_span = max(p99 - p1, 0.0)
    prefer_body = span > 0 and body_span / span < 0.6 and (p1 > vmin or p99 < vmax)

    def _hist(lo: float, hi: float) -> dict:
        if hi <= lo:
            hi = lo + 1.0
        counts, edges = np.histogram(finite, bins=12, range=(lo, hi))
        return {
            "counts": [int(x) for x in counts.tolist()],
            "edges": [round(float(x), 4) for x in edges.tolist()],
        }

    body = _hist(p1, p99)
    body["hidden_low"] = int((finite < p1).sum())
    body["hidden_high"] = int((finite > p99).sum())
    body["lo"] = round(p1, 4)
    body["hi"] = round(p99, 4)
    full = _hist(vmin, vmax)
    full["hidden_low"] = 0
    full["hidden_high"] = 0
    full["lo"] = round(vmin, 4)
    full["hi"] = round(vmax, 4)
    return {"body": body, "full": full, "prefer_body": bool(prefer_body)}


def _attribute_distribution(
    name: str,
    *,
    kind: str,
    semantic: str,
    series: pd.Series,
    missing_pct: float,
    level_order: list[str] | None = None,
    ordinal_extract: str = "none",
    source_text: pd.Series | None = None,
    unit: str = "",
) -> dict | None:
    """One Included attribute → one chart chosen by semantic type. Does not drop rows."""
    sem = normalize_semantic(semantic, "nominal")
    n_rows = int(len(series)) if series is not None else 0
    base = {
        "name": name,
        "kind": kind,
        "semantic_type": sem,
        "n_rows": n_rows,
        "missing_pct": round(float(missing_pct), 2),
        "unit": str(unit or "")[:40],
    }
    text = _nonempty_text(source_text if source_text is not None else series)
    n_valid_text = int(text.notna().sum())

    if sem == "identifier":
        n_unique = int(text.nunique(dropna=True)) if n_valid_text else 0
        dup = max(n_valid_text - n_unique, 0)
        return {
            **base,
            "chart": "identifier",
            "n": n_valid_text,
            "stats": {
                "n_unique": n_unique,
                "duplicate_count": dup,
                "duplicate_rate": round(dup / n_valid_text, 4) if n_valid_text else 0.0,
            },
        }

    if sem in ("free_text", "text"):
        lengths = text.dropna().astype(str).str.len()
        if len(lengths) < 1:
            return {**base, "chart": "text_length", "n": 0, "stats": {"mean_length": 0}}
        hist = _histogram_payload(lengths.to_numpy(dtype=float))
        return {
            **base,
            "chart": "text_length",
            "n": int(len(lengths)),
            "stats": {
                "mean_length": round(float(lengths.mean()), 2),
                "median_length": round(float(lengths.median()), 2),
                "min_length": int(lengths.min()),
                "max_length": int(lengths.max()),
            },
            "histogram": hist,
        }

    if sem == "datetime":
        parsed = pd.to_datetime(text.dropna(), errors="coerce")
        ok = parsed.dropna()
        if len(ok) < 2 or len(ok) / max(n_valid_text, 1) < 0.5:
            # Fall through to nominal-style categories when timestamps do not parse.
            sem = "nominal"
        else:
            days = (
                (ok - pd.Timestamp("1970-01-01"))
                .dt.total_seconds()
                .to_numpy(dtype=float)
                / 86400.0
            )
            hist = _histogram_payload(days)
            for view in ("body", "full"):
                labels = []
                for edge in hist[view]["edges"]:
                    try:
                        labels.append(
                            (pd.Timestamp("1970-01-01") + pd.Timedelta(days=float(edge))).strftime(
                                "%Y-%m-%d"
                            )
                        )
                    except Exception:
                        labels.append(str(edge))
                hist[view]["edge_labels"] = labels
            return {
                **base,
                "chart": "datetime",
                "n": int(len(ok)),
                "stats": {
                    "earliest": ok.min().strftime("%Y-%m-%d"),
                    "latest": ok.max().strftime("%Y-%m-%d"),
                },
                "histogram": hist,
            }

    if sem == "binary":
        # Prefer typed 0/1 scores when the caller passed a numeric series.
        numeric = pd.to_numeric(series, errors="coerce")
        finite = numeric.to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) >= max(1, int(0.5 * max(len(series), 1))):
            rounded = np.round(finite)
            vc = pd.Series(rounded).value_counts().sort_index()
            pairs = [(str(int(k)) if float(k).is_integer() else str(k), int(v)) for k, v in vc.items()]
            return {
                **base,
                "chart": "frequency",
                "numeric_kind": "discrete",
                "n": int(len(finite)),
                "stats": {
                    "n_values": int(len(pairs)),
                    "min": float(finite.min()),
                    "max": float(finite.max()),
                    "mean": round(float(finite.mean()), 4),
                },
                "bars": _bar_items(pairs, int(len(finite))),
                "boxplot": _boxplot_payload(finite),
            }
        labels = text.dropna().astype(str)
        counts = labels.value_counts()
        pairs = [(str(k), int(v)) for k, v in counts.items()]
        pairs.sort(key=lambda kv: -kv[1])
        return {
            **base,
            "chart": "categorical",
            "n": int(len(labels)),
            "stats": {"n_categories": len(pairs)},
            "bars": _bar_items(pairs[:8], int(len(labels))),
        }

    if sem == "ordinal":
        numeric = pd.to_numeric(series, errors="coerce")
        finite = numeric.to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) >= max(1, int(0.5 * max(len(series), 1))):
            rounded = np.round(finite)
            is_int = bool(np.all(np.isclose(finite, rounded, atol=1e-6)))
            if is_int:
                vc = pd.Series(rounded.astype(np.int64)).value_counts().sort_index()
                pairs = [(str(int(k)), int(v)) for k, v in vc.items()]
            else:
                vc = pd.Series(np.round(finite, 4)).value_counts().sort_index()
                pairs = [(str(k), int(v)) for k, v in vc.items()]
            box = _boxplot_payload(finite)
            return {
                **base,
                "chart": "frequency",
                "numeric_kind": "discrete",
                "n": int(len(finite)),
                "stats": {
                    "min": float(finite.min()),
                    "q1": box["q1"],
                    "median": box["median"],
                    "q3": box["q3"],
                    "mean": round(float(finite.mean()), 4),
                    "max": float(finite.max()),
                    "n_values": int(len(pairs)),
                    "order": "accepted_scores",
                },
                "bars": _bar_items(pairs[:24], int(len(finite))),
                "boxplot": box,
            }
        raw_labels = text.dropna().astype(str)
        if ordinal_extract == "before_paren":
            raw_labels = raw_labels.map(_text_before_paren)
        counts = raw_labels.value_counts().to_dict()
        order = [lab for lab in (level_order or []) if lab]
        if not order:
            order = sorted(counts.keys(), key=lambda s: (len(s), s))
        pairs = [(lab, int(counts.pop(lab, 0))) for lab in order]
        extras = sorted(counts.items(), key=lambda kv: -kv[1])
        pairs.extend((str(k), int(v)) for k, v in extras if int(v) > 0)
        return {
            **base,
            "chart": "categorical",
            "n": int(len(raw_labels)),
            "stats": {
                "n_levels": len([p for p in pairs if p[1] > 0]),
                "order": "confirmed" if level_order else "alpha",
            },
            "bars": _bar_items(pairs[:20], int(len(raw_labels))),
        }

    if sem == "nominal":
        labels = text.dropna().astype(str)
        counts = labels.value_counts()
        pairs = [(str(k), int(v)) for k, v in counts.items()]
        head = pairs[:8]
        other = sum(v for _, v in pairs[8:])
        if other:
            head.append(("Others", other))
        shown = pairs[:200]
        return {
            **base,
            "chart": "categorical",
            "n": int(len(labels)),
            "stats": {
                "n_categories": int(counts.shape[0]),
                "top_k": min(8, int(counts.shape[0])),
                "others_count": int(other),
                "others_share": round(other / max(int(len(labels)), 1), 4),
            },
            "bars": _bar_items(head, int(len(labels))),
            "bars_all": _bar_items(shown, int(len(labels))) if int(counts.shape[0]) > 8 else [],
        }

    # Numeric (and anything left that is mostly numeric).
    numeric = pd.to_numeric(series, errors="coerce")
    arr = numeric.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    if len(finite) < 2:
        return {**base, "chart": "categorical", "n": int(len(finite)), "bars": [], "stats": {}}
    rounded = np.round(finite)
    is_int = bool(np.all(np.isclose(finite, rounded, atol=1e-6)))
    nunique = int(pd.Series(rounded.astype(np.int64)).nunique()) if is_int else int(pd.Series(finite).nunique())
    if is_int and nunique <= 24:
        vc = pd.Series(rounded.astype(np.int64)).value_counts().sort_index()
        pairs = [(str(int(k)), int(v)) for k, v in vc.items()]
        box = _boxplot_payload(finite)
        return {
            **base,
            "chart": "frequency",
            "numeric_kind": "discrete",
            "n": int(len(finite)),
            "stats": {
                "min": int(rounded.min()),
                "q1": box["q1"],
                "median": box["median"],
                "q3": box["q3"],
                "mean": round(float(rounded.mean()), 2),
                "max": int(rounded.max()),
                "n_values": nunique,
            },
            "bars": _bar_items(pairs, int(len(finite))),
            "boxplot": box,
        }
    return {
        **base,
        "chart": "histogram",
        "numeric_kind": "continuous",
        "n": int(len(finite)),
        "stats": {
            "min": float(finite.min()),
            "q1": float(np.quantile(finite, 0.25)),
            "median": float(np.median(finite)),
            "q3": float(np.quantile(finite, 0.75)),
            "max": float(finite.max()),
            "mean": round(float(finite.mean()), 4),
        },
        "histogram": _histogram_payload(finite),
        "boxplot": _boxplot_payload(finite),
    }


def _series_for_candidate(
    raw_series: pd.Series,
    column_meta: dict,
    transforms: dict | None,
) -> tuple[pd.Series, str | None]:
    """Return values used for Core eligibility plus a note about the source."""
    name = column_meta.get("name")
    semantic = normalize_semantic(column_meta.get("semantic_type"), "")
    slot = (transforms or {}).get(name) or {}
    accepted = slot.get("accepted")
    if accepted and not slot.get("stale_reason"):
        typed = _typed_series_from_accepted(accepted, len(raw_series))
        if typed is not None:
            return typed, "accepted_transform"
    if semantic in CORE4_READY_SEMANTICS:
        return raw_series, "raw"
    return raw_series, None


def _series_passes_core4_thresholds(series: pd.Series, *, source: str) -> bool:
    coerced = pd.to_numeric(series, errors="coerce")
    total = len(series)
    valid = int(coerced.notna().sum())
    if total == 0 or valid / max(total, 1) < 0.7:
        return False
    return int(coerced.dropna().nunique()) > 1


def _numeric_candidate_mask(
    df: pd.DataFrame,
    columns_meta: list[dict],
    transforms: dict | None = None,
    derivations: dict | None = None,
) -> list[str]:
    by_name = {c["name"]: c for c in columns_meta}
    out = []
    for name in df.columns:
        meta = by_name.get(name) or {}
        if not bool(meta.get("included", not meta.get("excluded", False))):
            continue
        role = str(meta.get("role") or "")
        semantic = normalize_semantic(meta.get("semantic_type"), "")
        if role and role not in PREFERENCE_ROLES:
            continue
        series, source = _series_for_candidate(df[name], meta, transforms)
        if source is None:
            continue
        if source == "raw" and semantic not in CORE4_READY_SEMANTICS:
            continue
        # Ordinal / string binary become eligible only through an accepted transform.
        if semantic == "ordinal" and source != "accepted_transform":
            continue
        if not _series_passes_core4_thresholds(series, source=source):
            continue
        out.append(name)
    for der_id, der in (derivations or {}).items():
        if not isinstance(der, dict) or not der.get("included", True):
            continue
        slot = der.get("transform") or {}
        accepted = slot.get("accepted")
        if not accepted or slot.get("stale_reason"):
            continue
        semantic = normalize_semantic(der.get("semantic_type"), "numeric")
        if semantic not in CORE4_READY_SEMANTICS and semantic != "ordinal":
            # ordinal eligible only via accepted typed values (always true here)
            if semantic not in ("ordinal", "binary", "numeric"):
                continue
        if semantic == "ordinal":
            pass  # accepted typed path below
        elif semantic not in CORE4_READY_SEMANTICS and semantic != "binary":
            continue
        typed = _typed_series_from_accepted(accepted, len(df))
        if typed is None:
            continue
        if not _series_passes_core4_thresholds(typed, source="accepted_transform"):
            continue
        out.append(str(der.get("name") or der_id))
    return out


def assess_upload(upload_id: str) -> dict:
    meta = _read_meta(upload_id)
    if not meta.get("parse_result"):
        raise ValueError("parse required before assess")
    schema = meta.get("schema") or {}
    if not str(schema.get("display_name") or "").strip() or not str(schema.get("description") or "").strip():
        raise ValueError("save schema (name + description) before assess")

    df = pd.read_csv(_upload_dir(upload_id) / "parsed.csv")
    columns_meta = schema.get("columns") or meta["parse_result"]["columns"]
    issues: list[dict] = []
    errors = 0
    warnings = 0

    # Structure already validated at parse; re-check empty
    if df.shape[0] == 0 or df.shape[1] == 0:
        issues.append(
            {
                "severity": "error",
                "code": "empty_table",
                "message": "No usable rows or columns",
                "fields": [],
                "examples": [],
            }
        )
        errors += 1

    other_sheets = (meta.get("parse_result") or {}).get("xlsx_other_sheets") or []
    if other_sheets:
        issues.append(
            {
                "severity": "warning",
                "code": "xlsx_extra_sheets",
                "message": (
                    "Only the first non-empty worksheet was imported ("
                    + str((meta.get("parse_result") or {}).get("xlsx_sheet") or "")
                    + "). Other sheets were not used: "
                    + ", ".join(str(name) for name in other_sheets)
                ),
                "fields": [],
                "examples": [],
            }
        )
        warnings += 1

    id_strategy = schema.get("id_strategy") or {}
    if id_strategy.get("kind") == "source_column":
        col = id_strategy.get("column")
        if col not in df.columns:
            issues.append(
                {
                    "severity": "error",
                    "code": "bad_entity_id",
                    "message": f"Entity ID column '{col}' missing",
                    "fields": [col],
                    "examples": [],
                }
            )
            errors += 1

    transforms = meta.get("transforms") or {}
    derivations = meta.get("derivations") or {}
    candidates = _numeric_candidate_mask(df, columns_meta, transforms, derivations)
    # Surface columns that transformed successfully but still lack Core diversity.
    for name, slot in transforms.items():
        accepted = slot.get("accepted") or {}
        summary = accepted.get("summary") or {}
        if accepted and summary.get("transform_success") and not summary.get("core4_value_ok"):
            issues.append(
                {
                    "severity": "info",
                    "code": "transform_success_not_core4_eligible",
                    "message": (
                        f"Column '{name}' transformed successfully but does not meet "
                        "Core eligibility (need enough finite values and at least two distinct values)."
                    ),
                    "fields": [name],
                    "examples": [],
                }
            )
    readiness_blockers: list[dict] = []
    if len(candidates) < MIN_NUMERIC_CANDIDATES:
        blocker = {
            "severity": "info",
            "code": "insufficient_numeric_candidates",
            "message": (
                f"Fewer than {MIN_NUMERIC_CANDIDATES} monotonic numeric candidates "
                f"(found {len(candidates)}: {candidates}). "
                "The dataset can be imported, but Core cannot start until four "
                "continuous, discrete, or binary numeric columns are available. "
                "Accepted transforms with only one distinct value do not count."
            ),
            "fields": candidates,
            "examples": [],
        }
        readiness_blockers.append(blocker)
        issues.append(blocker)

    for name in df.columns:
        series = df[name]
        miss = float(series.isna().mean())
        if miss >= 0.4:
            issues.append(
                {
                    "severity": "warning",
                    "code": "high_missing",
                    "message": f"Column '{name}' missing rate {miss*100:.1f}%",
                    "fields": [name],
                    "examples": [int(i) for i in series[series.isna()].index[:5]],
                }
            )
            warnings += 1
        coerced = pd.to_numeric(series, errors="coerce")
        non_null = int(series.notna().sum())
        if non_null and role_is_numeric(columns_meta, name):
            fail_rate = 1.0 - coerced.notna().sum() / max(non_null, 1)
            if fail_rate >= 0.15:
                bad_idx = series.index[series.notna() & coerced.isna()][:5]
                issues.append(
                    {
                        "severity": "warning",
                        "code": "numeric_parse_fail",
                        "message": f"Column '{name}' has {fail_rate*100:.1f}% non-numeric values",
                        "fields": [name],
                        "examples": [int(i) for i in bad_idx],
                    }
                )
                warnings += 1
            vals = coerced.dropna()
            if len(vals) >= 8 and vals.nunique() > 1:
                q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    mask = (coerced < lo) | (coerced > hi)
                    n_out = int(mask.fillna(False).sum())
                    if n_out:
                        issues.append(
                            {
                                "severity": "warning",
                                "code": "iqr_outliers",
                                "message": f"Column '{name}' has {n_out} IQR outlier(s)",
                                "fields": [name],
                                "examples": [int(i) for i in df.index[mask.fillna(False)][:5]],
                            }
                        )
                        warnings += 1
            if vals.nunique() <= 1 and non_null >= 5:
                issues.append(
                    {
                        "severity": "warning",
                        "code": "constant_column",
                        "message": f"Column '{name}' is constant among non-missing values",
                        "fields": [name],
                        "examples": [],
                    }
                )
                warnings += 1

    # Exact duplicate rows
    dup = int(df.duplicated().sum())
    if dup:
        issues.append(
            {
                "severity": "warning",
                "code": "duplicate_rows",
                "message": f"{dup} exact duplicate row(s)",
                "fields": [],
                "examples": [int(i) for i in df.index[df.duplicated()][:5]],
            }
        )
        warnings += 1

    if errors:
        validation_status = "rejected"
    elif warnings:
        validation_status = "passed_with_warnings"
    else:
        validation_status = "passed"
    core4_readiness = "ready" if len(candidates) >= MIN_NUMERIC_CANDIDATES else "not_ready"

    # Missing rate + one chart per Included attribute. Chart type follows
    # semantic type (continuous histogram+box, discrete frequency, category bars).
    # Extreme values stay in the stats; the histogram body view only changes the axis.
    col_by_name = {str(c.get("name") or ""): c for c in (columns_meta or []) if isinstance(c, dict)}
    n_rows = max(int(df.shape[0]), 1)
    missing_overview = []
    distributions = []

    def _raw_missing_pct(series: pd.Series) -> float:
        if series is None or len(series) == 0:
            return 100.0
        text = series.astype(str).str.strip()
        blank = series.isna() | text.eq("") | text.str.lower().isin(["nan", "none", "null"])
        return round(float(blank.mean()) * 100, 2)

    def _typed_missing_pct(series: pd.Series) -> float:
        if series is None or len(series) == 0:
            return 100.0
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        return round(float((~np.isfinite(arr)).mean()) * 100, 2)

    # Sources that already have included derived attrs: charts belong on the
    # derived typed outputs, not the raw composite cells.
    split_sources_with_ders = {
        str(der.get("source_column") or "")
        for der in (derivations or {}).values()
        if isinstance(der, dict) and der.get("included", True) and der.get("source_column")
    }

    for name in df.columns:
        cmeta = col_by_name.get(str(name)) or {}
        included = bool(cmeta.get("included", not cmeta.get("excluded", False))) if cmeta else True
        if not included:
            continue
        raw = df[name]
        slot = transforms.get(name) or {}
        semantic = normalize_semantic(cmeta.get("semantic_type"), "nominal")
        levels, extract = _level_order_from_slot(slot if isinstance(slot, dict) else None)
        series, value_source, chart_sem, source_text = _chart_series_from_slot(
            raw, slot if isinstance(slot, dict) else None, semantic
        )
        miss_pct = (
            _typed_missing_pct(series)
            if value_source == "accepted_transform"
            else _raw_missing_pct(raw)
        )
        missing_overview.append(
            {
                "name": str(name),
                "kind": "source",
                "missing_pct": miss_pct,
                "included": True,
                "semantic_type": semantic,
                "value_source": value_source,
            }
        )
        # Composite split sources: keep missing rate, skip raw-cell distribution.
        if str(name) in split_sources_with_ders and _is_suggest_split_source(meta, str(name)):
            continue
        try:
            dist = _attribute_distribution(
                str(name),
                kind="source",
                semantic=chart_sem,
                series=series,
                missing_pct=miss_pct,
                level_order=levels,
                ordinal_extract=extract,
                source_text=source_text,
                unit=str(cmeta.get("unit") or ""),
            )
        except Exception:
            dist = None
        if dist:
            dist["value_source"] = value_source
            dist["display_semantic"] = semantic
            distributions.append(dist)

    for der_id, der in (derivations or {}).items():
        if not isinstance(der, dict) or not der.get("included", True):
            continue
        attr_name = str(der.get("name") or der_id)
        slot = der.get("transform") or {}
        src = str(der.get("source_column") or "")
        raw = df[src] if src in df.columns else pd.Series([np.nan] * n_rows)
        semantic = normalize_semantic(der.get("semantic_type"), "numeric")
        levels, extract = _level_order_from_slot(slot)
        series, value_source, chart_sem, source_text = _chart_series_from_slot(
            raw, slot if isinstance(slot, dict) else None, semantic
        )
        miss_pct = (
            _typed_missing_pct(series)
            if value_source == "accepted_transform"
            else _raw_missing_pct(raw)
        )
        missing_overview.append(
            {
                "name": attr_name,
                "kind": "derived",
                "source_column": der.get("source_column"),
                "missing_pct": miss_pct,
                "included": True,
                "accepted": value_source == "accepted_transform",
                "semantic_type": semantic,
                "value_source": value_source,
            }
        )
        try:
            dist = _attribute_distribution(
                attr_name,
                kind="derived",
                semantic=chart_sem,
                series=series,
                missing_pct=miss_pct,
                level_order=levels,
                ordinal_extract=extract,
                source_text=source_text if source_text is not None else raw,
                unit=str(der.get("unit") or ""),
            )
        except Exception:
            dist = None
        if dist:
            dist["value_source"] = value_source
            dist["display_semantic"] = semantic
            distributions.append(dist)

    missing_overview.sort(key=lambda x: -x["missing_pct"])

    assessment = {
        "status": validation_status,
        "validation_status": validation_status,
        "core4_readiness": core4_readiness,
        "readiness_blockers": readiness_blockers,
        "errors": errors,
        "warnings": warnings,
        "issues": issues,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "included_attribute_count": len(missing_overview),
        "potential_core4_candidates": candidates,
        "missing_overview": missing_overview[:40],
        "distributions": distributions[:40],
        "distribution_version": 3,
        "raw_data_diagnosis": True,
        "assessed_at": _now_iso(),
    }
    meta["assessment"] = assessment
    meta["assessment_revision"] = int(meta.get("assessment_revision") or 0) + 1
    meta["assessment_stale"] = False
    meta["status"] = "assessed"
    meta["schema_revision_at_assess"] = meta.get("schema_revision")
    return _write_meta(upload_id, meta)


def role_is_numeric(columns_meta: list[dict], name: str) -> bool:
    for c in columns_meta:
        if c.get("name") == name:
            semantic = normalize_semantic(c.get("semantic_type"), "")
            role = str(c.get("role") or "")
            return (
                role in PREFERENCE_ROLES
                and semantic in CORE4_READY_SEMANTICS
                and c.get("detected_type") == "numeric"
            )
    return False


def get_upload(upload_id: str) -> dict:
    return _read_meta(upload_id)


def set_upload_ui_step(upload_id: str, step: int) -> dict:
    meta = _read_meta(upload_id)
    meta["ui_step"] = max(1, min(4, int(step or 1)))
    meta["updated_at"] = _now_iso()
    return _write_meta(upload_id, meta)


def list_upload_drafts(*, limit: int = 20) -> dict:
    """Recent unfinished upload drafts so the user can resume Step 2 progress.

    Only include directories that are still readable/deletable. Broken folders
    (no meta, bad id, or meta that cannot be loaded) are skipped so the UI never
    offers a Resume/Delete that would return \"upload not found\".
    """
    root = uploads_tmp_root()
    items: list[dict] = []
    if not root.is_dir():
        return {"ok": True, "drafts": []}
    dirs = [p for p in root.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs:
        # Directory name is the source of truth for delete/resume routes.
        if not re.fullmatch(r"up_[0-9a-f]{12}", d.name):
            continue
        meta_path = d / "upload_meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        # Skip orphans whose meta points at a different id (would 404 on delete).
        mid = str(meta.get("upload_id") or d.name)
        if mid != d.name:
            continue
        resolved = d.resolve()
        if resolved.parent != root.resolve() or not (resolved / "upload_meta.json").is_file():
            continue
        try:
            # Same check Resume / Delete use: meta must be loadable by id.
            _read_meta(d.name)
        except FileNotFoundError:
            continue
        schema = meta.get("schema") or {}
        ders = meta.get("derivations") or {}
        accepted_n = 0
        for der in ders.values():
            if isinstance(der, dict) and (der.get("transform") or {}).get("accepted"):
                accepted_n += 1
        items.append(
            {
                "upload_id": d.name,
                "display_name": schema.get("display_name")
                or meta.get("original_filename")
                or d.name,
                "original_filename": meta.get("original_filename") or "",
                "status": meta.get("status") or "",
                "ui_step": int(meta.get("ui_step") or 1),
                "imported_dataset_id": meta.get("imported_dataset_id"),
                "row_count": (meta.get("parse_result") or {}).get("row_count"),
                "column_count": (meta.get("parse_result") or {}).get("column_count"),
                "derivation_count": len(ders),
                "accepted_derivation_count": accepted_n,
                "has_schema_analysis": bool(meta.get("schema_analysis")),
                "has_assessment": bool(meta.get("assessment")),
                "updated_at": meta.get("updated_at") or meta.get("created_at") or "",
                "created_at": meta.get("created_at") or "",
            }
        )
        if len(items) >= max(1, min(int(limit or 20), 50)):
            break
    return {"ok": True, "drafts": items}


def delete_upload_draft(upload_id: str) -> dict:
    """Remove one unfinished upload directory. Does not touch imported datasets."""
    uid = str(upload_id or "")
    if not re.fullmatch(r"up_[0-9a-f]{12}", uid):
        raise ValueError("invalid upload id")
    root = uploads_tmp_root().resolve()
    target = (root / uid).resolve()
    if target.parent != root:
        raise ValueError("invalid upload path")
    if not target.is_dir() or not (target / "upload_meta.json").is_file():
        # Already gone or never a readable draft. Callers should drop the row.
        return {"ok": True, "upload_id": uid, "missing": True}
    shutil.rmtree(target)
    return {"ok": True, "upload_id": uid}


def import_upload(upload_id: str, *, force_warnings_ack: bool = False) -> dict:
    meta = _read_meta(upload_id)
    # Idempotent: already imported — still refresh typed/working so overview re-renders.
    if meta.get("imported_dataset_id"):
        dsid = meta["imported_dataset_id"]
        refresh_imported_working_view(dsid, upload_id)
        return {
            "ok": True,
            "idempotent": True,
            "dataset_id": dsid,
            "profile": _load_profile(dsid),
            "working_refreshed": True,
        }

    if not meta.get("parse_result"):
        raise ValueError("parse required")
    schema = meta.get("schema") or {}
    if not str(schema.get("display_name") or "").strip():
        raise ValueError("schema required")

    assessment = meta.get("assessment")
    if not assessment or meta.get("assessment_stale"):
        # Auto-run assess if missing (Phase A convenience) then re-check
        meta = assess_upload(upload_id)
        assessment = meta.get("assessment")
        schema = meta.get("schema") or schema
    if not assessment:
        raise ValueError("assessment required before import")
    if meta.get("schema_revision_at_assess") != meta.get("schema_revision"):
        raise ValueError("schema changed after assessment; re-run assess")
    validation_status = assessment.get("validation_status") or assessment.get("status")
    if validation_status == "rejected":
        raise ValueError("cannot import rejected assessment")
    if assessment.get("status") == "passed_with_warnings" and not force_warnings_ack:
        raise ValueError("acknowledge warnings before import (force_warnings_ack=true)")

    # Same file, schema execution identity, and accepted transforms reuse the dataset.
    digest = meta.get("sha256")
    fingerprint = schema_fingerprint(
        schema, meta.get("transforms") or {}, meta.get("derivations") or {}
    )
    existing = _find_dataset_by_identity(digest, fingerprint)
    if existing:
        meta["imported_dataset_id"] = existing
        meta["status"] = "imported"
        _write_meta(upload_id, meta)
        refresh_imported_working_view(existing, upload_id)
        return {
            "ok": True,
            "idempotent": True,
            "dataset_id": existing,
            "profile": _load_profile(existing),
            "note": "same file and schema already registered",
            "working_refreshed": True,
        }

    dataset_id = "ds_" + uuid.uuid4().hex[:10]
    ds_dir = user_datasets_root() / dataset_id
    raw_dir = ds_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parsed = _upload_dir(upload_id) / "parsed.csv"
    raw_out = raw_dir / "data.csv"
    shutil.copy2(parsed, raw_out)

    # Optional internal row id column for generate_internal strategy
    id_strategy = schema.get("id_strategy") or {}
    df = pd.read_csv(raw_out)
    if id_strategy.get("kind") == "generate_internal" and "_upload_row_id" not in df.columns:
        df.insert(0, "_upload_row_id", [f"{dataset_id}_r{i}" for i in range(len(df))])
        df.to_csv(raw_out, index=False)

    schema_path = ds_dir / "schema_profile.json"
    quality_path = ds_dir / "quality_report.json"
    meta_path = ds_dir / "meta.json"
    accepted_transforms = collect_accepted_transforms_from_meta(meta)
    write_typed_payloads(dataset_id, accepted_transforms)
    schema_doc = {
        "schema_profile_version_id": f"spv_{dataset_id}",
        "dataset_id": dataset_id,
        **schema,
        "accepted_transforms": {
            k: {kk: vv for kk, vv in v.items() if kk != "typed_values"}
            for k, v in accepted_transforms.items()
        },
    }
    schema_path.write_text(json.dumps(schema_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    quality_path.write_text(json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8")

    profile = {
        "dataset_id": dataset_id,
        "label": schema.get("display_name"),
        "description": schema.get("description"),
        "entity_type": schema.get("entity_type") or "other",
        "available": True,
        "source_type": "user_upload",
        "source": "User upload",
        "raw_table": f"user_datasets/{dataset_id}/raw/data.csv",
        "raw_path": str(raw_out.relative_to(_NEWINPUT)).replace("\\", "/"),
        "sha256": digest,
        "row_count": assessment.get("row_count"),
        "column_count": assessment.get("column_count"),
        "id_strategy": id_strategy,
        "schema_profile_version_id": schema_doc["schema_profile_version_id"],
        "quality_report_id": f"qr_{dataset_id}",
        "quality_status": validation_status,
        "validation_status": validation_status,
        "core4_readiness": assessment.get("core4_readiness") or "not_ready",
        "readiness_blockers": assessment.get("readiness_blockers") or [],
        "schema_fingerprint": fingerprint,
        "potential_core4_candidates": assessment.get("potential_core4_candidates") or [],
        "columns": schema.get("columns") or [],
        "derivations": {
            der_id: {
                "derivation_id": der_id,
                "name": der.get("name"),
                "source_column": der.get("source_column"),
                "extract_target_key": der.get("extract_target_key"),
                "semantic_type": der.get("semantic_type"),
                "unit": der.get("unit") or "",
                "description": der.get("description") or "",
                "included": bool(der.get("included", True)),
            }
            for der_id, der in (meta.get("derivations") or {}).items()
            if isinstance(der, dict)
        },
        "accepted_transforms": {
            k: {kk: vv for kk, vv in v.items() if kk != "typed_values"}
            for k, v in accepted_transforms.items()
        },
        "created_at": _now_iso(),
        "import_status": "registered",
    }
    _save_profile(dataset_id, profile)
    # Rebuild working CSV after profile exists (drops split sources, overlays typed).
    try:
        materialize_working_csv(dataset_id)
    except Exception:
        pass

    meta["imported_dataset_id"] = dataset_id
    meta["status"] = "imported"
    _write_meta(upload_id, meta)
    return {"ok": True, "idempotent": False, "dataset_id": dataset_id, "profile": profile}


def _load_profile(dataset_id: str) -> dict | None:
    path = PROFILE_DIR / f"{dataset_id}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save_profile(dataset_id: str, profile: dict) -> None:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile, ensure_ascii=False, indent=2)
    (PROFILE_DIR / f"{dataset_id}.json").write_text(text, encoding="utf-8")
    meta_path = user_datasets_root() / dataset_id / "meta.json"
    if meta_path.parent.is_dir():
        meta_path.write_text(text, encoding="utf-8")


def schema_fingerprint(
    schema: dict | None,
    transforms: dict | None = None,
    derivations: dict | None = None,
) -> str:
    """Execution identity: included source cols + accepted included derivations.

    Description and unit are schema metadata and are not part of this fingerprint.
    Changing them alone does not create a new dataset identity.
    """
    transforms = transforms or {}
    derivations = derivations or {}
    cols = []
    for c in (schema or {}).get("columns") or []:
        name = str(c.get("name") or "")
        included = bool(c.get("included", not c.get("excluded", False)))
        accepted = (transforms.get(name) or {}).get("accepted") or {}
        cols.append(
            {
                "kind": "source",
                "name": name,
                "included": included,
                "role": str(c.get("role") or ""),
                "semantic_type": str(c.get("semantic_type") or ""),
                "transform_hash": str(accepted.get("rule_hash") or c.get("transform_hash") or ""),
            }
        )
    for der_id, der in derivations.items():
        if not isinstance(der, dict):
            continue
        slot = der.get("transform") or {}
        accepted = slot.get("accepted") or {}
        cols.append(
            {
                "kind": "derived",
                "id": str(der_id),
                "name": str(der.get("name") or ""),
                "source_column": str(der.get("source_column") or ""),
                "extract_target_key": str(der.get("extract_target_key") or ""),
                "included": bool(der.get("included", True)),
                "semantic_type": str(der.get("semantic_type") or ""),
                "transform_hash": str(accepted.get("rule_hash") or ""),
            }
        )
    cols.sort(key=lambda x: (x.get("kind") or "", x.get("name") or "", x.get("id") or ""))
    raw = json.dumps(cols, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _find_dataset_by_identity(digest: str | None, fingerprint: str | None) -> str | None:
    if not digest or not fingerprint or not PROFILE_DIR.is_dir():
        return None
    for p in PROFILE_DIR.glob("*.json"):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            doc.get("source_type") == "user_upload"
            and doc.get("sha256") == digest
            and doc.get("schema_fingerprint") == fingerprint
        ):
            return doc.get("dataset_id")
    return None


def load_dataset_profile(dataset_id: str) -> dict | None:
    return _load_profile(dataset_id)


def resolve_raw_csv_path(dataset_id: str) -> Path | None:
    """Resolve raw CSV for built-in or user-uploaded datasets."""
    if dataset_id == "ukaudi":
        p = _NEWINPUT / "audi.csv"
        return p if p.is_file() else None
    profile = _load_profile(dataset_id)
    if not profile:
        return None
    rel = profile.get("raw_path") or profile.get("raw_table")
    if not rel:
        # convention
        cand = user_datasets_root() / dataset_id / "raw" / "data.csv"
        return cand if cand.is_file() else None
    # Prefer paths relative to newInput
    for base in (_NEWINPUT, storage_root()):
        path = base / rel
        if path.is_file():
            return path
    cand = user_datasets_root() / dataset_id / "raw" / "data.csv"
    return cand if cand.is_file() else None


def column_descriptions_map(dataset_id: str) -> dict[str, str]:
    profile = _load_profile(dataset_id) or {}
    out = {}
    for c in profile.get("columns") or []:
        desc = str(c.get("description") or "").strip()
        if desc:
            out[str(c.get("name"))] = desc
    # Also try schema_profile on disk
    if not out and profile.get("source_type") == "user_upload":
        sp = user_datasets_root() / dataset_id / "schema_profile.json"
        if sp.is_file():
            try:
                doc = json.loads(sp.read_text(encoding="utf-8"))
                for c in doc.get("columns") or []:
                    desc = str(c.get("description") or "").strip()
                    if desc:
                        out[str(c.get("name"))] = desc
            except Exception:
                pass
    return out


def _column_schema(meta: dict, column: str) -> dict:
    for c in ((meta.get("schema") or {}).get("columns") or []):
        if c.get("name") == column:
            return c
    raise ValueError(f"unknown column: {column}")


def _transform_slot(meta: dict, column: str) -> dict:
    transforms = meta.setdefault("transforms", {})
    return transforms.setdefault(column, _empty_transform_slot())


def _raw_samples(meta: dict, column: str, limit: int = 12) -> list[str]:
    df = pd.read_csv(_upload_dir(meta["upload_id"]) / "parsed.csv")
    if column not in df.columns:
        raise ValueError(f"unknown column: {column}")
    out = []
    for v in df[column].tolist():
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        text = str(v).strip()
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def column_transform_summary(meta: dict, column: str, derivation_id: str | None = None) -> dict:
    slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    if derivation_id:
        semantic = normalize_semantic(owner.get("semantic_type"), "numeric")
        status = owner.get("transform_status") or _transform_status_for_column(
            source_column, semantic, slot, owner
        )
    else:
        col = owner
        semantic = col.get("semantic_type")
        status = col.get("transform_status") or _transform_status_for_column(
            source_column, semantic or "", slot, col
        )
    accepted = slot.get("accepted")
    latest = slot["attempts"][-1] if slot.get("attempts") else None
    return {
        "column": source_column,
        "derivation_id": derivation_id,
        "attribute_name": (owner.get("name") if derivation_id else source_column),
        "semantic_type": semantic,
        "status": status,
        "draft": slot.get("draft"),
        "review_hint": slot.get("review_hint"),
        "stale_reason": slot.get("stale_reason"),
        "accepted": None
        if not accepted
        else {
            "attempt_id": accepted.get("attempt_id"),
            "rule_version": accepted.get("rule_version"),
            "rule_hash": accepted.get("rule_hash"),
            "rule": accepted.get("rule"),
            "summary": accepted.get("summary"),
        },
        "latest_attempt": None
        if not latest
        else {
            "attempt_id": latest.get("attempt_id"),
            "rule_version": latest.get("rule_version"),
            "rule_hash": latest.get("rule_hash"),
            "summary": latest.get("summary"),
        },
        "attempt_count": len(slot.get("attempts") or []),
    }


def _strip_before_paren(text: str) -> str:
    match = re.match(r"^(.+?)\s*[（(]", str(text or "").strip())
    return match.group(1).strip() if match else str(text or "").strip()


def _infer_extract_mode_from_examples(examples: list) -> str:
    """Infer how extract-target values relate to the raw cell (for Levels)."""
    usable = [ex for ex in (examples or []) if isinstance(ex, dict)]
    if not usable:
        return "none"
    before_paren_hits = 0
    for ex in usable:
        raw = str(ex.get("raw") or "").strip()
        expected = str(ex.get("expected") or "").strip()
        if raw and expected and _strip_before_paren(raw) == expected:
            before_paren_hits += 1
    if before_paren_hits >= max(1, (len(usable) + 1) // 2):
        return "before_paren"
    return "none"


def _apply_extract_mode(text: str, mode: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if mode == "before_paren":
        return _strip_before_paren(raw)
    return raw


def _distinct_extracted_from_series(series, *, mode: str, limit: int = 500) -> list[str]:
    """Scan the full column and collect every distinct extracted category."""
    out: list[str] = []
    seen: set[str] = set()
    cap = max(2, min(int(limit or 500), 2000))
    for raw in series.tolist():
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            continue
        text = str(raw).strip()
        if not text:
            continue
        value = _apply_extract_mode(text, mode)
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
        if len(out) >= cap:
            break
    return out


def column_unique_labels(upload_id: str, column: str, *, limit: int = 500) -> dict:
    """Distinct non-empty string labels from the immutable parsed column.

    For composite extract targets, also returns the full set of distinct
    *extracted* categories (scanned over the whole column), so Levels is not
    limited to the few LLM preview examples.
    """
    meta = _read_meta(upload_id)
    _column_schema(meta, column)
    df = pd.read_csv(_upload_dir(upload_id) / "parsed.csv")
    if column not in df.columns:
        raise ValueError(f"unknown column: {column}")
    series = df[column]
    raw_cap = max(1, min(int(limit or 500), 2000))
    labels: list[str] = []
    seen: set[str] = set()
    total_nonempty = 0
    for raw in series.tolist():
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            continue
        text = str(raw).strip()
        if not text:
            continue
        total_nonempty += 1
        if text in seen:
            continue
        seen.add(text)
        if len(labels) < raw_cap:
            labels.append(text)
    analysis_col = ((meta.get("schema_analysis") or {}).get("columns") or {}).get(column) or {}
    extract_targets = analysis_col.get("extract_targets") if analysis_col.get("is_composite") else None
    target_payloads = []
    for t in extract_targets or []:
        examples = t.get("examples") or []
        mode = _infer_extract_mode_from_examples(examples)
        semantic = str(t.get("semantic_type") or "numeric")
        # Ordinal / binary Levels need every distinct extracted category from
        # the full column — never only the LLM preview examples.
        extracted_labels: list[str] = []
        if semantic in ("ordinal", "binary", "nominal") or mode == "before_paren":
            if mode == "before_paren":
                extracted_labels = _distinct_extracted_from_series(
                    series, mode="before_paren", limit=500
                )
            elif semantic == "ordinal":
                stripped = _distinct_extracted_from_series(
                    series, mode="before_paren", limit=500
                )
                # Prefer before_paren when it collapses compound cells into a
                # small ordinal vocabulary (e.g. 中层（共19层） → 中层).
                if len(stripped) >= 2 and len(stripped) < max(len(seen), 2):
                    mode = "before_paren"
                    extracted_labels = stripped
                else:
                    extracted_labels = _distinct_extracted_from_series(
                        series, mode="none", limit=500
                    )
            else:
                extracted_labels = _distinct_extracted_from_series(
                    series, mode="none", limit=500
                )
        target_payloads.append(
            {
                "id": t.get("key"),
                "key": t.get("key"),
                "title": t.get("label") or t.get("key"),
                "label": t.get("label"),
                "semantic_type": t.get("semantic_type"),
                "unit": t.get("unit") or "",
                "description": t.get("description") or "",
                "how": t.get("how") or "",
                "extract_mode": mode,
                "extracted_labels": extracted_labels,
                "preview": [
                    {
                        "original": (ex or {}).get("raw"),
                        "extracted": (ex or {}).get("expected"),
                    }
                    for ex in examples[:4]
                ],
            }
        )
    return {
        "ok": True,
        "column": column,
        "labels": labels,
        "truncated": len(seen) > len(labels),
        "total_distinct": len(seen),
        "total_distinct_capped": len(labels),
        "total_nonempty": total_nonempty,
        "extract_targets": {
            "kind": "llm_schema_analysis",
            "message": analysis_col.get("reason")
            or "AI identified multiple independent facts in this column. Choose one target per run.",
            "targets": target_payloads,
        }
        if extract_targets
        else None,
        "is_composite": bool(analysis_col.get("is_composite")),
        "analysis_reason": analysis_col.get("reason") or "",
    }


def _extract_target_from_meta(meta: dict, column: str, target_key: str | None) -> dict | None:
    if not target_key:
        return None
    analysis_col = ((meta.get("schema_analysis") or {}).get("columns") or {}).get(column) or {}
    for item in analysis_col.get("extract_targets") or []:
        if str(item.get("key")) == str(target_key):
            return item
    der = (meta.get("derivations") or {}).get(target_key)
    if isinstance(der, dict) and der.get("source_column") == column:
        return {
            "key": der.get("extract_target_key") or der.get("name"),
            "label": der.get("label") or der.get("name"),
            "semantic_type": der.get("semantic_type"),
            "unit": der.get("unit") or "",
            "description": der.get("description") or "",
            "examples": [],
        }
    return None


def _is_suggest_split_source(meta: dict, column: str) -> bool:
    analysis = ((meta.get("schema_analysis") or {}).get("columns") or {}).get(column) or {}
    if not isinstance(analysis, dict):
        return False
    return (
        analysis.get("suggestion") == "split"
        or bool(analysis.get("is_composite"))
        or bool(analysis.get("extract_targets"))
    )


def _sync_source_split_transform_status(meta: dict, source_column: str) -> str | None:
    """For AI-suggest-split sources: has_split_attributes iff ≥1 accepted derivation.

    When every derivation for the source is removed (or none are accepted), restore
    needs_conversion so Configure stays the clear next step.
    """
    if not source_column or not _is_suggest_split_source(meta, source_column):
        return None
    has_accepted = False
    for der in (meta.get("derivations") or {}).values():
        if not isinstance(der, dict) or der.get("source_column") != source_column:
            continue
        slot = der.get("transform") if isinstance(der.get("transform"), dict) else {}
        if slot.get("accepted") or der.get("transform_status") == "accepted":
            has_accepted = True
            break
    status = "has_split_attributes" if has_accepted else "needs_conversion"
    for c in (meta.get("schema") or {}).get("columns") or []:
        if c.get("name") == source_column:
            c["transform_status"] = status
            break
    return status


def _resolve_slot(meta: dict, column: str, derivation_id: str | None = None) -> tuple[dict, str, dict]:
    """Return (slot, source_column, owner_meta) where owner is column schema or derivation."""
    if derivation_id:
        der = (meta.get("derivations") or {}).get(derivation_id)
        if not isinstance(der, dict):
            raise ValueError(f"unknown derivation: {derivation_id}")
        source = str(der.get("source_column") or "")
        _column_schema(meta, source)
        slot = der.setdefault("transform", _empty_transform_slot())
        return slot, source, der
    _column_schema(meta, column)
    return _transform_slot(meta, column), column, _column_schema(meta, column)


def suggest_column_transform(
    upload_id: str,
    column: str,
    target: str | None = None,
    derivation_id: str | None = None,
) -> dict:
    from structure import dataset_transform as dt

    meta = _read_meta(upload_id)
    slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    col = _column_schema(meta, source_column)
    samples = _raw_samples(meta, source_column)
    labels_doc: dict = {}
    try:
        labels_doc = column_unique_labels(upload_id, source_column, limit=500)
        labels = labels_doc.get("labels") or samples
    except Exception:
        labels = samples
    extract_target = None
    if derivation_id and isinstance(owner, dict):
        extract_target = {
            "key": owner.get("extract_target_key") or owner.get("name"),
            "label": owner.get("label") or owner.get("name"),
            "semantic_type": owner.get("semantic_type"),
            "unit": owner.get("unit") or "",
            "description": owner.get("description") or "",
            "examples": [],
        }
        # Prefer examples from schema analysis when available.
        from_analysis = _extract_target_from_meta(
            meta, source_column, owner.get("extract_target_key")
        )
        if from_analysis:
            extract_target = {**extract_target, **{k: v for k, v in from_analysis.items() if v}}
    elif target:
        extract_target = _extract_target_from_meta(meta, source_column, target)
    # Attach full extracted category list so Suggest does not refill Levels
    # from raw composite cell text.
    if extract_target:
        key = str(extract_target.get("key") or "")
        for item in ((labels_doc.get("extract_targets") or {}).get("targets") or []):
            if str(item.get("key") or item.get("id") or "") != key:
                continue
            if item.get("extracted_labels"):
                extract_target["extracted_labels"] = list(item.get("extracted_labels") or [])
            if item.get("extract_mode"):
                extract_target["extract_mode"] = item.get("extract_mode")
            break
    semantic = normalize_semantic(
        (extract_target or {}).get("semantic_type") or col.get("semantic_type"),
        "nominal",
    )
    suggest_labels = (
        list(extract_target.get("extracted_labels") or [])
        if extract_target and extract_target.get("extracted_labels")
        else labels
    )
    # Keep Configure / user ordinal level order across Suggest (Suggest only
    # fills extract/op like other semantics; Levels were LLM-ordered on open).
    prior_levels = None
    prior_draft = slot.get("draft") if isinstance(slot.get("draft"), dict) else None
    if (
        prior_draft
        and prior_draft.get("op") == "ordinal_map"
        and isinstance((prior_draft.get("params") or {}).get("levels"), list)
    ):
        prior_levels = list((prior_draft.get("params") or {}).get("levels") or [])
    # Tokens decided by AI Schema Analysis from the full column scan. The rule
    # suggestion keeps them instead of falling back to generic word lists.
    analysis_col = ((meta.get("schema_analysis") or {}).get("columns") or {}).get(
        source_column
    ) or {}
    analysis_tokens = None
    if isinstance(analysis_col.get("missing_tokens"), list) and isinstance(
        analysis_col.get("review_tokens"), list
    ):
        analysis_tokens = {
            "missing": [str(x) for x in analysis_col["missing_tokens"]],
            "review": [str(x) for x in analysis_col["review_tokens"]],
        }
    result = dt.suggest_rule(
        column=source_column,
        semantic_type=semantic,
        unit=str((extract_target or {}).get("unit") or col.get("unit") or ""),
        description=str((extract_target or {}).get("description") or col.get("description") or ""),
        dataset_description=str((meta.get("schema") or {}).get("description") or ""),
        samples=samples,
        labels=suggest_labels,
        extract_target=extract_target,
        analysis_tokens=analysis_tokens,
    )
    if result.get("ok") and result.get("rule"):
        rule = result["rule"]
        if (
            prior_levels
            and isinstance(rule, dict)
            and rule.get("op") == "ordinal_map"
        ):
            params = dict(rule.get("params") or {})
            universe = [
                str(x.get("label") or "").strip()
                for x in (params.get("levels") or [])
                if isinstance(x, dict) and str(x.get("label") or "").strip()
            ]
            if not universe:
                universe = [
                    str(x.get("label") or "").strip()
                    for x in prior_levels
                    if isinstance(x, dict) and str(x.get("label") or "").strip()
                ]
            preferred = [
                str(x.get("label") or "").strip()
                for x in prior_levels
                if isinstance(x, dict) and str(x.get("label") or "").strip()
            ]
            universe_set = set(universe)
            ordered: list[str] = []
            seen: set[str] = set()
            for label in preferred:
                if label in universe_set and label not in seen:
                    seen.add(label)
                    ordered.append(label)
            for label in universe:
                if label not in seen:
                    ordered.append(label)
            if len(ordered) >= 2:
                n = len(ordered)
                params["levels"] = [
                    {"label": label, "score": float(n - i)} for i, label in enumerate(ordered)
                ]
                rule = {**rule, "params": params}
                result = {**result, "rule": rule}
        slot["draft"] = rule
        slot["stale_reason"] = None
        if derivation_id:
            owner["transform_status"] = "draft"
        else:
            for c in (meta.get("schema") or {}).get("columns") or []:
                if c.get("name") == source_column:
                    c["transform_status"] = "draft"
        _write_meta(upload_id, meta)
    return {
        **result,
        "column": source_column,
        "derivation_id": derivation_id,
        "samples": samples,
        "transform": column_transform_summary(meta, source_column, derivation_id=derivation_id),
    }


def order_column_ordinal_levels(
    upload_id: str,
    column: str,
    *,
    labels: list | None = None,
    target: str | None = None,
    derivation_id: str | None = None,
) -> dict:
    """LLM default order for Configure Levels. Does not write draft / transform status."""
    from structure import dataset_transform as dt

    meta = _read_meta(upload_id)
    _slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    col = _column_schema(meta, source_column)
    extract_target = None
    if derivation_id and isinstance(owner, dict):
        extract_target = {
            "key": owner.get("extract_target_key") or owner.get("name"),
            "label": owner.get("label") or owner.get("name"),
            "description": owner.get("description") or "",
        }
        from_analysis = _extract_target_from_meta(
            meta, source_column, owner.get("extract_target_key")
        )
        if from_analysis:
            extract_target = {**extract_target, **{k: v for k, v in from_analysis.items() if v}}
    elif target:
        extract_target = _extract_target_from_meta(meta, source_column, target)
    incoming = [str(x).strip() for x in (labels or []) if str(x).strip()]
    if not incoming and extract_target and extract_target.get("extracted_labels"):
        incoming = [str(x).strip() for x in (extract_target.get("extracted_labels") or []) if str(x).strip()]
    if not incoming:
        try:
            incoming = list(
                (column_unique_labels(upload_id, source_column, limit=500).get("labels") or [])
            )
        except Exception:
            incoming = _raw_samples(meta, source_column)
    result = dt.order_ordinal_labels(
        labels=incoming,
        column=source_column,
        description=str(
            (extract_target or {}).get("description") or col.get("description") or ""
        ),
        dataset_description=str((meta.get("schema") or {}).get("description") or ""),
        extract_target=extract_target,
    )
    return {
        **result,
        "column": source_column,
        "derivation_id": derivation_id,
        "labels": incoming,
    }


def save_column_transform_draft(
    upload_id: str, column: str, rule: dict, derivation_id: str | None = None
) -> dict:
    from structure import dataset_transform as dt

    meta = _read_meta(upload_id)
    slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    checked = dt.validate_rule(rule)
    slot["draft"] = checked
    if derivation_id:
        owner["transform_status"] = "draft"
    else:
        for c in (meta.get("schema") or {}).get("columns") or []:
            if c.get("name") == source_column:
                c["transform_status"] = "draft"
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "rule": checked,
        "transform": column_transform_summary(meta, source_column, derivation_id=derivation_id),
    }


def run_column_transform(
    upload_id: str,
    column: str,
    rule: dict | None = None,
    derivation_id: str | None = None,
) -> dict:
    from structure import dataset_transform as dt

    meta = _read_meta(upload_id)
    slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    if derivation_id:
        semantic = normalize_semantic(owner.get("semantic_type"), "numeric")
    else:
        semantic = normalize_semantic(owner.get("semantic_type"), "nominal")
    source_rule = rule if rule is not None else slot.get("draft")
    if source_rule is None:
        raise ValueError("provide a rule or save a draft before running")
    checked = dt.validate_rule(source_rule)
    slot["draft"] = checked

    df = pd.read_csv(_upload_dir(upload_id) / "parsed.csv")
    if source_column not in df.columns:
        raise ValueError(f"unknown column: {source_column}")
    rows = dt.execute_series(df[source_column], checked)
    summary = dt.summarize(rows)
    attempt_id = dt.new_attempt_id()
    rule_version = len(slot.get("attempts") or []) + 1
    rhash = dt.rule_hash(checked)
    exec_fp = dt.execution_fingerprint(
        column=f"{source_column}::{derivation_id or source_column}",
        semantic_type=semantic,
        rule=checked,
        raw_sha256=meta.get("sha256"),
    )
    attempt = {
        "attempt_id": attempt_id,
        "rule_version": rule_version,
        "rule_hash": rhash,
        "execution_fingerprint": exec_fp,
        "rule": checked,
        "created_at": _now_iso(),
        "summary": {
            "counts": summary["counts"],
            "samples": summary["samples"],
            "failed_rows": summary["failed_rows"],
            "success_distinct": summary["success_distinct"],
            "transform_success": summary["transform_success"],
            "core4_value_ok": summary["core4_value_ok"],
        },
        "typed_values": [
            {
                "row_index": r["row_index"],
                "raw": r.get("raw"),
                "value": r.get("value"),
                "status": r.get("status"),
                "reason": r.get("reason") or "",
            }
            for r in rows
        ],
    }
    slot.setdefault("attempts", []).append(attempt)
    for old in slot["attempts"][:-3]:
        old.pop("typed_values", None)
        if old.get("summary"):
            old["summary"].pop("failed_rows", None)
    slot["stale_reason"] = None
    if derivation_id:
        owner["transform_status"] = "reported"
    else:
        for c in (meta.get("schema") or {}).get("columns") or []:
            if c.get("name") == source_column:
                c["transform_status"] = "reported"
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "attempt_id": attempt_id,
        "rule_version": rule_version,
        "rule_hash": rhash,
        "rule": checked,
        "summary": attempt["summary"],
        "derivation_id": derivation_id,
        "transform": column_transform_summary(meta, source_column, derivation_id=derivation_id),
    }


def get_column_transform_attempt(
    upload_id: str,
    column: str,
    attempt_id: str,
    *,
    offset: int = 0,
    limit: int = 50,
    status: str | None = None,
    derivation_id: str | None = None,
) -> dict:
    meta = _read_meta(upload_id)
    slot, source_column, _owner = _resolve_slot(meta, column, derivation_id)
    for attempt in slot.get("attempts") or []:
        if attempt.get("attempt_id") != attempt_id:
            continue
        rows = attempt.get("typed_values") or []
        status_key = str(status or "all").strip().lower()
        if status_key in ("", "all", "total"):
            filtered = rows
        elif status_key in ("failed_review", "failed_or_review"):
            filtered = [r for r in rows if (r or {}).get("status") in ("failed", "needs_review")]
        else:
            filtered = [r for r in rows if (r or {}).get("status") == status_key]
        start = max(0, int(offset or 0))
        page_size = max(1, min(int(limit or 50), 200))
        page = filtered[start : start + page_size]
        return {
            "ok": True,
            "column": source_column,
            "derivation_id": derivation_id,
            "attempt": {
                "attempt_id": attempt.get("attempt_id"),
                "rule_version": attempt.get("rule_version"),
                "rule_hash": attempt.get("rule_hash"),
                "rule": attempt.get("rule"),
                "created_at": attempt.get("created_at"),
                "summary": attempt.get("summary"),
                "typed_values": None,
                "rows": page,
            },
            "page": {
                "offset": start,
                "limit": page_size,
                "returned": len(page),
                "total": len(filtered),
                "has_more": start + page_size < len(filtered),
                "status": status_key or "all",
            },
            "transform": column_transform_summary(meta, source_column, derivation_id=derivation_id),
        }
    raise FileNotFoundError(f"attempt not found: {attempt_id}")


def accept_column_transform(
    upload_id: str, column: str, attempt_id: str, derivation_id: str | None = None
) -> dict:
    meta = _read_meta(upload_id)
    slot, source_column, owner = _resolve_slot(meta, column, derivation_id)
    chosen = None
    for attempt in slot.get("attempts") or []:
        if attempt.get("attempt_id") == attempt_id:
            chosen = attempt
            break
    if chosen is None:
        raise FileNotFoundError(f"attempt not found: {attempt_id}")
    if "typed_values" not in chosen:
        raise ValueError("this attempt no longer has full typed values; re-run the transform")
    slot["accepted"] = {
        "attempt_id": chosen["attempt_id"],
        "rule_version": chosen["rule_version"],
        "rule_hash": chosen["rule_hash"],
        "execution_fingerprint": chosen["execution_fingerprint"],
        "rule": chosen["rule"],
        "summary": chosen["summary"],
        "typed_values": chosen["typed_values"],
        "accepted_at": _now_iso(),
    }
    slot["draft"] = chosen["rule"]
    slot["stale_reason"] = None
    slot["review_hint"] = None
    source_status = None
    if derivation_id:
        owner["transform_status"] = "accepted"
        owner["transform_hash"] = chosen["rule_hash"]
        source_status = _sync_source_split_transform_status(meta, source_column)
    else:
        for c in (meta.get("schema") or {}).get("columns") or []:
            if c.get("name") == source_column:
                c["transform_status"] = "accepted"
                c["transform_hash"] = chosen["rule_hash"]
    meta["assessment_stale"] = True
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "column": source_column,
        "derivation_id": derivation_id,
        "accepted": {
            "attempt_id": chosen["attempt_id"],
            "rule_version": chosen["rule_version"],
            "rule_hash": chosen["rule_hash"],
            "summary": chosen["summary"],
            "rule": chosen["rule"],
        },
        "transform": column_transform_summary(meta, source_column, derivation_id=derivation_id),
        "source_transform_status": source_status,
        "core4_value_ok": bool((chosen.get("summary") or {}).get("core4_value_ok")),
        "note": (
            None
            if (chosen.get("summary") or {}).get("core4_value_ok")
            else "Accepted for storage, but this attribute is not Core-eligible until values have enough diversity."
        ),
    }


def load_accepted_typed_series(dataset_id: str, column: str) -> pd.Series | None:
    """Load accepted typed values for a registered user-upload dataset column."""
    typed_path = user_datasets_root() / dataset_id / "typed" / f"{column}.json"
    if not typed_path.is_file():
        return None
    try:
        doc = json.loads(typed_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    values = doc.get("typed_values") or []
    out = []
    for item in values:
        if not isinstance(item, dict) or item.get("status") != "success":
            out.append(float("nan"))
            continue
        out.append(_coerce_typed_cell(item.get("value")))
    return pd.Series(out, dtype=object)


def collect_accepted_transforms_from_meta(meta: dict) -> dict:
    """Build typed payloads from the current upload draft (Accept state)."""
    transforms = meta.get("transforms") or {}
    accepted_transforms: dict = {}
    for col_name, slot in transforms.items():
        if not isinstance(slot, dict):
            continue
        accepted = slot.get("accepted")
        if not accepted or slot.get("stale_reason"):
            continue
        accepted_transforms[col_name] = {
            "attempt_id": accepted.get("attempt_id"),
            "rule_version": accepted.get("rule_version"),
            "rule_hash": accepted.get("rule_hash"),
            "rule": accepted.get("rule"),
            "execution_fingerprint": accepted.get("execution_fingerprint"),
            "summary": accepted.get("summary"),
            "typed_values": accepted.get("typed_values"),
            "kind": "source",
            "source_column": col_name,
        }
    for der_id, der in (meta.get("derivations") or {}).items():
        if not isinstance(der, dict) or not der.get("included", True):
            continue
        slot = der.get("transform") or {}
        accepted = slot.get("accepted")
        if not accepted or slot.get("stale_reason"):
            continue
        attr_name = str(der.get("name") or der_id)
        accepted_transforms[attr_name] = {
            "attempt_id": accepted.get("attempt_id"),
            "rule_version": accepted.get("rule_version"),
            "rule_hash": accepted.get("rule_hash"),
            "rule": accepted.get("rule"),
            "execution_fingerprint": accepted.get("execution_fingerprint"),
            "summary": accepted.get("summary"),
            "typed_values": accepted.get("typed_values"),
            "kind": "derived",
            "derivation_id": der_id,
            "source_column": der.get("source_column"),
            "extract_target_key": der.get("extract_target_key"),
            "semantic_type": der.get("semantic_type"),
            "unit": der.get("unit") or "",
            "description": der.get("description") or "",
        }
    return accepted_transforms


def write_typed_payloads(dataset_id: str, accepted_transforms: dict) -> int:
    """Rewrite typed/*.json from Accept payloads (clears stale files first)."""
    typed_dir = user_datasets_root() / dataset_id / "typed"
    typed_dir.mkdir(parents=True, exist_ok=True)
    for old in typed_dir.glob("*.json"):
        try:
            old.unlink()
        except Exception:
            pass
    written = 0
    for col_name, payload in accepted_transforms.items():
        if not col_name:
            continue
        (typed_dir / f"{col_name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        written += 1
    return written


def refresh_imported_working_view(dataset_id: str, upload_id: str | None = None) -> dict:
    """Re-sync typed/ + working/data.csv from the draft that imported this dataset.

    Called on every Import (including idempotent reuse) so Prepare Data Step 1
    always re-renders the latest Accepted values — never a stale snapshot.
    """
    meta = None
    if upload_id:
        try:
            meta = _read_meta(upload_id)
        except Exception:
            meta = None
    if meta is None:
        # Find any draft that points at this dataset.
        for d in uploads_tmp_root().iterdir() if uploads_tmp_root().is_dir() else []:
            if not d.is_dir():
                continue
            try:
                cand = _read_meta(d.name)
            except Exception:
                continue
            if cand.get("imported_dataset_id") == dataset_id:
                meta = cand
                upload_id = d.name
                break
    out = {"dataset_id": dataset_id, "typed_files": 0, "working_csv": None}
    if meta:
        accepted = collect_accepted_transforms_from_meta(meta)
        out["typed_files"] = write_typed_payloads(dataset_id, accepted)
        # Keep profile derivations / columns in sync with the draft used for import.
        profile = _load_profile(dataset_id) or {}
        schema = meta.get("schema") or {}
        if schema.get("columns"):
            profile["columns"] = schema.get("columns")
        profile["derivations"] = {
            der_id: {
                "derivation_id": der_id,
                "name": der.get("name"),
                "source_column": der.get("source_column"),
                "extract_target_key": der.get("extract_target_key"),
                "semantic_type": der.get("semantic_type"),
                "unit": der.get("unit") or "",
                "description": der.get("description") or "",
                "included": bool(der.get("included", True)),
            }
            for der_id, der in (meta.get("derivations") or {}).items()
            if isinstance(der, dict)
        }
        profile["accepted_transforms"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "typed_values"}
            for k, v in accepted.items()
        }
        _save_profile(dataset_id, profile)
    path = materialize_working_csv(dataset_id)
    out["working_csv"] = str(path) if path else None
    return out


def load_working_dataframe(dataset_id: str) -> pd.DataFrame | None:
    """Rebuild overview frame from immutable raw + every typed/*.json.

    Not a static snapshot: each call re-reads typed Accept payloads so Import /
    Prepare Data Step 1 always matches the latest Step-2 Accept results.
    Split source columns that already have included derived attrs are omitted
    (their raw composite cells are not the working value).
    """
    raw_path = resolve_raw_csv_path(dataset_id)
    if raw_path is None or not raw_path.is_file():
        return None
    df = pd.read_csv(raw_path)
    n = len(df)
    profile = _load_profile(dataset_id) or {}
    col_meta = {c.get("name"): c for c in (profile.get("columns") or []) if c.get("name")}
    ders = {
        der_id: der
        for der_id, der in (profile.get("derivations") or {}).items()
        if isinstance(der, dict)
    }
    # Sources that were split into included derived attributes.
    split_sources = {
        str(der.get("source_column") or "")
        for der in ders.values()
        if der.get("included", True) and der.get("source_column")
    }

    typed_dir = user_datasets_root() / dataset_id / "typed"
    typed_names: list[str] = []
    if typed_dir.is_dir():
        typed_names = sorted(p.stem for p in typed_dir.glob("*.json") if p.is_file())

    # Overlay / inject every accepted typed series (source or derived name).
    applied = 0
    for col_name in typed_names:
        typed = load_accepted_typed_series(dataset_id, col_name)
        if typed is None or len(typed) != n:
            continue
        df[col_name] = typed.to_numpy()
        applied += 1

    # Also ensure included derivations appear even if typed file naming drifted.
    for der_id, der in ders.items():
        if not der.get("included", True):
            continue
        name = str(der.get("name") or der_id)
        if not name or name in df.columns:
            continue
        typed = load_accepted_typed_series(dataset_id, name)
        if typed is not None and len(typed) == n:
            df[name] = typed.to_numpy()
            applied += 1

    keep: list[str] = []
    for col in df.columns:
        if col == "_upload_row_id":
            keep.append(col)
            continue
        # Drop raw composite sources once their derived attrs exist.
        if col in split_sources and col in col_meta:
            continue
        meta_c = col_meta.get(col)
        if meta_c is not None:
            included = bool(meta_c.get("included", not meta_c.get("excluded", False)))
            if not included:
                continue
        else:
            # Derived / typed-only column: keep if included derivation or any typed file.
            der_hit = next(
                (
                    d
                    for d in ders.values()
                    if str(d.get("name") or "") == col
                ),
                None,
            )
            if der_hit is not None and not der_hit.get("included", True):
                continue
        keep.append(col)
    if keep:
        df = df.loc[:, keep]
    # Coerce pure-numeric object columns (Accept scores) back to float for charts.
    for col in list(df.columns):
        if col == "_upload_row_id":
            continue
        series = df[col]
        if series.dtype != object:
            continue
        numeric_ok = True
        coerced = []
        for v in series.tolist():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                coerced.append(float("nan"))
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                coerced.append(float(v))
                continue
            if isinstance(v, str):
                text = v.strip()
                if not text or text.lower() in ("nan", "none", "null", "<na>"):
                    coerced.append(float("nan"))
                    continue
                try:
                    coerced.append(float(text))
                    continue
                except ValueError:
                    numeric_ok = False
                    break
            else:
                numeric_ok = False
                break
        if numeric_ok:
            df[col] = pd.Series(coerced, index=df.index, dtype=float)
    # Annotate for callers: whether any Accept overlay was applied.
    df.attrs["working_applied_typed"] = applied
    df.attrs["working_has_typed_files"] = bool(typed_names)
    return df


def materialize_working_csv(dataset_id: str) -> Path | None:
    """Write user_datasets/<id>/working/data.csv from the live working frame."""
    df = load_working_dataframe(dataset_id)
    if df is None:
        return None
    work_dir = user_datasets_root() / dataset_id / "working"
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "data.csv"
    df.to_csv(out, index=False)
    return out


def load_accepted_transform_meta(dataset_id: str, column: str) -> dict | None:
    profile = _load_profile(dataset_id) or {}
    accepted = (profile.get("accepted_transforms") or {}).get(column)
    if accepted:
        return accepted
    typed_path = user_datasets_root() / dataset_id / "typed" / f"{column}.json"
    if typed_path.is_file():
        try:
            doc = json.loads(typed_path.read_text(encoding="utf-8"))
            return {k: v for k, v in doc.items() if k != "typed_values"}
        except Exception:
            return None
    return None


def run_schema_analysis(upload_id: str, *, force: bool = False) -> dict:
    from structure import schema_analysis as sa

    meta = _read_meta(upload_id)
    if not meta.get("parse_result"):
        raise ValueError("parse required before schema analysis")
    schema = meta.get("schema") or {}
    columns = schema.get("columns") or []
    if not columns:
        raise ValueError("save schema columns before analysis")
    # One read of the parsed file feeds both the preview samples and the
    # full-column token scan (missing placeholders, hedge words next to numbers).
    # Keep literal placeholders such as "N/A" instead of turning them into NaN.
    df = pd.read_csv(
        _upload_dir(upload_id) / "parsed.csv",
        dtype=str,
        keep_default_na=False,
    )
    samples: dict[str, list[str]] = {}
    for c in columns:
        name = c.get("name")
        if not name or name not in df.columns:
            if name:
                samples[name] = []
            continue
        picked: list[str] = []
        for v in df[name].tolist():
            if v is None or (isinstance(v, float) and pd.isna(v)):
                continue
            text = str(v).strip()
            if text and text not in picked:
                picked.append(text)
            if len(picked) >= 10:
                break
        samples[name] = picked
    cache_key = sa.analysis_cache_key(
        file_sha256=str(meta.get("sha256") or ""),
        dataset_description=str(schema.get("description") or ""),
        columns=columns,
        samples_by_column=samples,
    )
    cached = meta.get("schema_analysis") or {}
    if not force and cached.get("cache_key") == cache_key and cached.get("columns"):
        return {"ok": True, "cached": True, "schema_analysis": cached}
    evidence = {
        c.get("name"): sa.column_token_evidence(df[c.get("name")].tolist())
        for c in columns
        if c.get("name") in df.columns
    }
    result = sa.analyze_schema(
        dataset_description=str(schema.get("description") or ""),
        columns=columns,
        samples_by_column=samples,
        evidence_by_column=evidence,
    )
    doc = {
        "cache_key": cache_key,
        "version": sa.ANALYSIS_VERSION,
        "analyzed_at": _now_iso(),
        "llm_unavailable": bool(result.get("llm_unavailable")),
        "explanation": result.get("explanation") or "",
        "summary": result.get("summary") or "",
        "domain": result.get("domain") or "",
        "columns": result.get("columns") or {},
    }
    meta["schema_analysis"] = doc
    _write_meta(upload_id, meta)
    return {"ok": True, "cached": False, "schema_analysis": doc}


def get_schema_analysis(upload_id: str) -> dict:
    meta = _read_meta(upload_id)
    return {"ok": True, "schema_analysis": meta.get("schema_analysis")}


def _slim_derivation_for_api(der_id: str, der: dict) -> dict:
    """Schema-table payload without typed_values / attempt row dumps."""
    if not isinstance(der, dict):
        return {"derivation_id": der_id, "attribute_id": der_id, "kind": "derived"}
    slot = der.get("transform") if isinstance(der.get("transform"), dict) else {}
    status = der.get("transform_status") or _transform_status_for_column(
        der.get("source_column") or "",
        der.get("semantic_type") or "numeric",
        slot,
        der,
    )
    return {
        "derivation_id": der_id,
        "attribute_id": der_id,
        "kind": "derived",
        "name": der.get("name"),
        "label": der.get("label") or der.get("name"),
        "source_column": der.get("source_column"),
        "extract_target_key": der.get("extract_target_key"),
        "semantic_type": der.get("semantic_type"),
        "unit": der.get("unit") or "",
        "description": der.get("description") or "",
        "included": bool(der.get("included", True)),
        "transform_status": status,
        "transform_hash": der.get("transform_hash")
        or ((slot.get("accepted") or {}).get("rule_hash") if isinstance(slot, dict) else "")
        or "",
    }


def list_attributes(upload_id: str) -> dict:
    meta = _read_meta(upload_id)
    attrs = []
    for c in (meta.get("schema") or {}).get("columns") or []:
        name = c.get("name")
        analysis = ((meta.get("schema_analysis") or {}).get("columns") or {}).get(name) or {}
        attrs.append(
            {
                "attribute_id": name,
                "kind": "source",
                "name": name,
                "source_column": name,
                "semantic_type": c.get("semantic_type"),
                "unit": c.get("unit") or "",
                "description": c.get("description") or "",
                "included": bool(c.get("included", not c.get("excluded", False))),
                "role": c.get("role"),
                "transform_status": c.get("transform_status"),
                "is_composite": bool(analysis.get("is_composite")),
                "extract_targets": analysis.get("extract_targets") or [],
                "analysis_reason": analysis.get("reason") or "",
            }
        )
    for der_id, der in (meta.get("derivations") or {}).items():
        if not isinstance(der, dict):
            continue
        attrs.append(_slim_derivation_for_api(der_id, der))
    return {"ok": True, "attributes": attrs, "schema_analysis": meta.get("schema_analysis")}


def create_derivation(upload_id: str, body: dict) -> dict:
    meta = _read_meta(upload_id)
    source = str(body.get("source_column") or "").strip()
    _column_schema(meta, source)
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(body.get("name") or "").strip()).strip("_")
    if not name:
        raise ValueError("derived attribute name is required")
    label = str(body.get("label") or name).strip()[:80]
    semantic = normalize_semantic(body.get("semantic_type"), "numeric")
    if semantic not in ("numeric", "binary", "ordinal"):
        raise ValueError("derived semantic_type must be numeric, binary, or ordinal")
    target_key = str(body.get("extract_target_key") or name).strip()
    # Deterministic uniqueness
    for c in (meta.get("schema") or {}).get("columns") or []:
        if str(c.get("name") or "").lower() == name.lower():
            raise ValueError(f"name '{name}' conflicts with a source column")
    for der_id, der in (meta.get("derivations") or {}).items():
        if str(der.get("name") or "").lower() == name.lower():
            raise ValueError(f"derived attribute '{name}' already exists")
        if (
            der.get("source_column") == source
            and str(der.get("extract_target_key") or "") == target_key
        ):
            raise ValueError("this extract target already has a derivation on the source column")
    der_id = "der_" + uuid.uuid4().hex[:10]
    meta.setdefault("derivations", {})[der_id] = {
        "derivation_id": der_id,
        "kind": "derived",
        "source_column": source,
        "name": name,
        "label": label,
        "semantic_type": semantic,
        "unit": str(body.get("unit") or "")[:40],
        "description": str(body.get("description") or "")[:500],
        "included": bool(body.get("included", True)),
        "extract_target_key": target_key,
        "transform": _empty_transform_slot(),
        "transform_status": "needs_conversion",
        "created_at": _now_iso(),
    }
    meta["assessment_stale"] = True
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "derivation": _slim_derivation_for_api(der_id, meta["derivations"][der_id]),
        **list_attributes(upload_id),
    }


def update_derivation(upload_id: str, derivation_id: str, body: dict) -> dict:
    meta = _read_meta(upload_id)
    der = (meta.get("derivations") or {}).get(derivation_id)
    if not isinstance(der, dict):
        raise ValueError(f"unknown derivation: {derivation_id}")
    if "name" in body:
        name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(body.get("name") or "").strip()).strip("_")
        if not name:
            raise ValueError("name cannot be empty")
        for c in (meta.get("schema") or {}).get("columns") or []:
            if str(c.get("name") or "").lower() == name.lower():
                raise ValueError(f"name '{name}' conflicts with a source column")
        for other_id, other in (meta.get("derivations") or {}).items():
            if other_id != derivation_id and str(other.get("name") or "").lower() == name.lower():
                raise ValueError(f"derived attribute '{name}' already exists")
        der["name"] = name
    if "label" in body:
        der["label"] = str(body.get("label") or der.get("name"))[:80]
    if "description" in body:
        der["description"] = str(body.get("description") or "")[:500]
    if "unit" in body:
        der["unit"] = str(body.get("unit") or "")[:40]
    if "included" in body:
        der["included"] = bool(body.get("included"))
    if "semantic_type" in body:
        semantic = normalize_semantic(body.get("semantic_type"), der.get("semantic_type") or "numeric")
        if semantic != der.get("semantic_type"):
            slot = der.setdefault("transform", _empty_transform_slot())
            if slot.get("accepted"):
                slot["accepted"] = None
                slot["stale_reason"] = "semantic_type_changed"
            der["semantic_type"] = semantic
    meta["assessment_stale"] = True
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "derivation": _slim_derivation_for_api(derivation_id, der),
        **list_attributes(upload_id),
    }


def delete_derivation(upload_id: str, derivation_id: str) -> dict:
    meta = _read_meta(upload_id)
    ders = meta.setdefault("derivations", {})
    if derivation_id not in ders:
        raise ValueError(f"unknown derivation: {derivation_id}")
    removed = ders.pop(derivation_id, None) or {}
    source = str(removed.get("source_column") or "")
    source_status = _sync_source_split_transform_status(meta, source) if source else None
    meta["assessment_stale"] = True
    _write_meta(upload_id, meta)
    return {
        "ok": True,
        "source_column": source or None,
        "source_transform_status": source_status,
        **list_attributes(upload_id),
    }


def run_duplicate_check(upload_id: str, *, force: bool = False, ack_warnings: bool = False) -> dict:
    from structure import schema_analysis as sa

    meta = _read_meta(upload_id)
    attrs_doc = list_attributes(upload_id)
    attributes = attrs_doc.get("attributes") or []
    cache_key = sa.duplicate_check_cache_key(attributes)
    cached = meta.get("duplicate_check") or {}
    if (
        not force
        and cached.get("cache_key") == cache_key
        and cached.get("result")
        and (ack_warnings or cached.get("result", {}).get("can_proceed"))
    ):
        result = cached["result"]
        if result.get("blocking"):
            result = {**result, "can_proceed": False}
        elif result.get("warnings") and not ack_warnings and not cached.get("warnings_acked"):
            result = {**result, "can_proceed": False, "needs_warning_ack": True}
        return {"ok": True, "cached": True, "duplicate_check": result}

    hard = sa.deterministic_duplicate_conflicts(attributes)
    llm = sa.check_semantic_duplicates(
        attributes=attributes,
        dataset_description=str((meta.get("schema") or {}).get("description") or ""),
    )
    blocking = list(hard) + list(llm.get("blocking") or [])
    # Avoid double-counting deterministic items already inside llm.blocking
    seen = set()
    uniq_blocking = []
    for item in blocking:
        key = (item.get("code"), tuple(item.get("attribute_ids") or []))
        if key in seen:
            continue
        seen.add(key)
        uniq_blocking.append(item)
    result = {
        "ok": True,
        "llm_unavailable": bool(llm.get("llm_unavailable")),
        "explanation": llm.get("explanation") or "",
        "summary": llm.get("summary") or "",
        "blocking": uniq_blocking,
        "warnings": llm.get("warnings") or [],
        "can_proceed": len(uniq_blocking) == 0 and (
            ack_warnings or not (llm.get("warnings") or [])
        ),
        "needs_warning_ack": bool(llm.get("warnings")) and not ack_warnings and len(uniq_blocking) == 0,
    }
    meta["duplicate_check"] = {
        "cache_key": cache_key,
        "checked_at": _now_iso(),
        "warnings_acked": bool(ack_warnings),
        "result": result,
    }
    _write_meta(upload_id, meta)
    return {"ok": True, "cached": False, "duplicate_check": result}

