"""
HTTP API for Prepare Data workspace (Flask, default port 8001).

Started as a daemon thread from main.py so WebSocket training/inference
on :8000 stays unchanged.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request

from structure import data_lineage as dl
from structure import preprocess_tasks as pt
from structure import run_registry as rr
from structure.preprocess_runners import dispatch

NEWINPUT = Path(__file__).resolve().parent / "input" / "newInput"
PROFILE_DIR = NEWINPUT / "dataset_profiles"
HTTP_PORT = 8001

app = Flask(__name__)

_cc_mod = None


def _core_cleaning():
    """Load input/newInput/core_cleaning.py (folder is not a Python package)."""
    global _cc_mod
    if _cc_mod is not None:
        return _cc_mod
    path = NEWINPUT / "core_cleaning.py"
    spec = importlib.util.spec_from_file_location("core_cleaning", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _cc_mod = mod
    return mod


@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    return resp


@app.route("/preprocess/<path:_any>", methods=["OPTIONS"])
@app.route("/preprocess", methods=["OPTIONS"])
@app.route("/training/<path:_any>", methods=["OPTIONS"])
@app.route("/training", methods=["OPTIONS"])
@app.route("/comparison/<path:_any>", methods=["OPTIONS"])
@app.route("/comparison", methods=["OPTIONS"])
def _options(_any=None):
    return ("", 204)


def _json_error(msg: str, code: int = 400):
    return jsonify({"ok": False, "error": msg}), code


@app.get("/preprocess/health")
def health():
    return jsonify({"ok": True, "service": "preprocess_api", "port": HTTP_PORT})


_ACTIVE_RUN_STATUSES = (rr.STATUS_RUNNING, rr.STATUS_PENDING)


def _finish_orphan_run(rd, meta: dict, status: str, message: str) -> dict:
    fields = {}
    if meta.get("run_type") == rr.RUN_TYPE_TEXT:
        ckpt = rr.text_checkpoint_info(rd)
        if status == rr.STATUS_CANCELLED:
            word = "cancelled"
        else:
            status = rr.STATUS_INTERRUPTED
            word = "interrupted"
            if ckpt.get("resumable"):
                fields["text_count"] = ckpt.get("checkpoint_done")
                done = ckpt.get("checkpoint_done") or 0
                total = ckpt.get("checkpoint_total") or "?"
                message = (
                    f"interrupted; checkpoint {done}/{total} texts saved — "
                    "click Continue generation to resume"
                )
            else:
                message = (
                    message
                    or "interrupted (no checkpoint) — Continue generation restarts this run from 0"
                )
        if meta.get("generation_status") in ("running", "pending", None):
            fields["generation_status"] = word
        if meta.get("extraction_status") in ("running", "pending"):
            fields["extraction_status"] = word
    return rr.set_status(rd, status, message=message, **fields)


def _reconcile_run_with_task(meta: dict) -> dict:
    """A run left running/pending whose task already ended (cancel, crash, restart)."""
    if meta.get("status") not in _ACTIVE_RUN_STATUSES:
        return meta
    tid = meta.get("task_id") or (meta.get("params") or {}).get("task_id")
    task = pt.get_task(tid) if tid else None
    if not task:
        return meta
    tst = task.get("status")
    if tst == pt.STATUS_CANCELLED:
        new_status, msg = rr.STATUS_CANCELLED, "cancelled by user"
    elif tst == pt.STATUS_FAILED:
        new_status, msg = rr.STATUS_FAILED, task.get("error") or "task failed"
    else:
        return meta
    rd = rr.find_run(meta["run_id"], dataset_id=meta.get("dataset_id"), run_type=meta.get("run_type"))
    if rd is None:
        return meta
    updated = _finish_orphan_run(rd, meta, new_status, msg)
    return {**meta, **updated}


@app.get("/preprocess/runs")
def runs_list():
    dataset_id = request.args.get("dataset_id")
    run_type = request.args.get("run_type")
    status = request.args.get("status")
    try:
        if dataset_id:
            rr.ensure_dataset_dirs(dataset_id)
        items = [
            _reconcile_run_with_task(m)
            for m in rr.list_runs(dataset_id=dataset_id, run_type=run_type)
        ]
        if status:
            items = [m for m in items if m.get("status") == status]
        state_by_ds: dict = {}
        rows = []
        for m in items:
            ds = m.get("dataset_id") or dataset_id or "ukaudi"
            if ds not in state_by_ds:
                try:
                    state_by_ds[ds] = dl.core4_state(ds)
                except Exception:
                    state_by_ds[ds] = {}
            if m.get("run_type") == rr.RUN_TYPE_TEXT:
                rd = rr.find_run(m["run_id"], dataset_id=ds, run_type=rr.RUN_TYPE_TEXT)
                row = rr.summarize_text_run(m, rd)
            else:
                row = rr.public_run_row(m)
            rows.append(dl.annotate_row(row, m, state=state_by_ds.get(ds)))
        state = state_by_ds.get(dataset_id or "") or {}
        return jsonify(
            {
                "ok": True,
                "dataset_id": dataset_id,
                "runs": rows,
                "data_version": {
                    k: state.get(k)
                    for k in (
                        "core4_pool_hash",
                        "working_dataset_hash",
                        "pool_stale",
                        "stale_reason",
                    )
                },
            }
        )
    except Exception as e:
        return _json_error(str(e), 500)


@app.get("/preprocess/runs/<run_id>")
def runs_get(run_id: str):
    dataset_id = request.args.get("dataset_id")
    run_type = request.args.get("run_type")
    rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=run_type)
    if rd is None:
        return _json_error("run not found", 404)
    meta = rr.read_meta(rd)
    if not meta:
        return _json_error("run meta missing", 404)
    if meta.get("run_type") == rr.RUN_TYPE_TEXT:
        row = rr.summarize_text_run(meta, rd)
    else:
        row = rr.public_run_row({**meta, "_path": str(rd.relative_to(NEWINPUT)).replace("\\", "/")})
    row = dl.annotate_row(row, meta)
    extras = {}
    for name in (
        "generation_meta.json",
        "deid_shuffle_meta.json",
        "matching_run_meta.json",
        "enrich_meta.json",
        "text_attribute_extraction_report.json",
        "generation_verification_report.json",
        "confidence_distribution.json",
        "wrong_examples.json",
    ):
        p = rd / name
        if p.is_file():
            try:
                extras[name.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return jsonify({"ok": True, "run": row, "meta": meta, "extras": extras, "path": str(rd)})


@app.get("/preprocess/runs/<run_id>/logs")
def runs_logs(run_id: str):
    dataset_id = request.args.get("dataset_id")
    run_type = request.args.get("run_type")
    tail = request.args.get("tail", 200, type=int)
    rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=run_type)
    if rd is None:
        return _json_error("run not found", 404)
    return jsonify(
        {
            "ok": True,
            "run_id": run_id,
            "lines": rr.read_logs(rd, tail=tail or 200),
        }
    )


@app.delete("/preprocess/runs/<run_id>")
def runs_delete(run_id: str):
    dataset_id = request.args.get("dataset_id")
    run_type = request.args.get("run_type") or rr.RUN_TYPE_TEXT
    force = request.args.get("force", "0") in ("1", "true", "True")
    try:
        result = rr.delete_run(
            run_id, dataset_id=dataset_id, run_type=run_type, force=force
        )
        return jsonify({"ok": True, **result})
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except RuntimeError as e:
        return _json_error(str(e), 409)
    except Exception as e:
        return _json_error(str(e), 500)


@app.patch("/preprocess/runs/<run_id>")
def runs_patch(run_id: str):
    """Update display_name / archive / cancel a run."""
    dataset_id = request.args.get("dataset_id")
    run_type = request.args.get("run_type") or rr.RUN_TYPE_TEXT
    body = request.get_json(silent=True) or {}
    rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=run_type)
    if rd is None:
        return _json_error("run not found", 404)
    meta = rr.read_meta(rd) or {}
    action = str(body.get("action") or "").lower()
    try:
        if action == "archive":
            if meta.get("status") == rr.STATUS_RUNNING:
                return _json_error("cannot archive a running run", 409)
            meta = rr.set_status(rd, rr.STATUS_ARCHIVED, message="archived by user")
        elif action == "cancel":
            if meta.get("status") not in (rr.STATUS_RUNNING, rr.STATUS_PENDING, rr.STATUS_PARTIAL):
                return _json_error("only pending/running/partial runs can be cancelled", 409)
            meta = rr.set_status(
                rd,
                rr.STATUS_CANCELLED,
                generation_status="cancelled",
                extraction_status=meta.get("extraction_status") or "cancelled",
                message="cancelled by user",
            )
            # best-effort: mark linked task cancelled
            tid = meta.get("task_id") or (meta.get("params") or {}).get("task_id")
            if tid and pt.get_task(tid):
                pt.set_status(tid, pt.STATUS_CANCELLED, error="cancelled by user")
        elif action == "rename" or "display_name" in body:
            name = str(body.get("display_name") or "").strip()
            if not name:
                return _json_error("display_name required", 400)
            meta = rr.update_meta(rd, display_name=name)
            # keep generation_meta in sync when present
            gm = rd / "generation_meta.json"
            if gm.is_file():
                try:
                    g = json.loads(gm.read_text(encoding="utf-8"))
                    g["display_name"] = name
                    gm.write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass
        else:
            return _json_error("unknown action; use archive|cancel|rename", 400)
        row = (
            rr.summarize_text_run(meta, rd)
            if meta.get("run_type") == rr.RUN_TYPE_TEXT
            else rr.public_run_row(meta)
        )
        return jsonify({"ok": True, "run": row, "meta": meta})
    except Exception as e:
        return _json_error(str(e), 500)


@app.get("/preprocess/tasks")
def tasks_list():
    return jsonify({"ok": True, "tasks": pt.list_tasks()})


@app.get("/preprocess/tasks/<task_id>")
def tasks_get(task_id: str):
    t = pt.get_task(task_id)
    if not t:
        return _json_error("task not found", 404)
    return jsonify({"ok": True, "task": t})


@app.post("/preprocess/tasks/<task_id>/cancel")
def tasks_cancel(task_id: str):
    """User-initiated cancel: mark task (+ linked matching run) as cancelled."""
    t = pt.get_task(task_id)
    if not t:
        return _json_error("task not found", 404)
    try:
        cancelled = pt.cancel_task(task_id, reason="cancelled by user")
    except ValueError as e:
        return _json_error(str(e), 409)
    except KeyError:
        return _json_error("task not found", 404)
    # Best-effort: mark linked matching / other run cancelled
    run_id = (
        cancelled.get("matching_run_id")
        or cancelled.get("run_id")
        or (cancelled.get("params") or {}).get("matching_run_id")
    )
    dataset_id = cancelled.get("dataset_id") or "ukaudi"
    kind = cancelled.get("kind")
    run_type = None
    if kind == pt.KIND_MATCH:
        run_type = rr.RUN_TYPE_MATCH
    elif kind in (pt.KIND_TEXT, pt.KIND_TEXT_EXTRACT):
        run_type = rr.RUN_TYPE_TEXT
    elif kind == pt.KIND_DEID:
        run_type = rr.RUN_TYPE_DEID
    elif kind == pt.KIND_ENRICH:
        run_type = rr.RUN_TYPE_ENHANCED
    rd = None
    if run_type:
        if run_id:
            rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=run_type)
        if rd is None:
            for m in rr.list_runs(dataset_id=dataset_id, run_type=run_type):
                if m.get("task_id") == task_id and m.get("run_id"):
                    rd = rr.find_run(m["run_id"], dataset_id=dataset_id, run_type=run_type)
                    break
    if rd is not None:
        meta = rr.read_meta(rd) or {}
        if meta.get("status") in _ACTIVE_RUN_STATUSES:
            _finish_orphan_run(rd, meta, rr.STATUS_CANCELLED, "cancelled by user")
    return jsonify({"ok": True, "task": cancelled})


@app.get("/preprocess/tasks/<task_id>/logs")
def tasks_logs(task_id: str):
    if not pt.get_task(task_id):
        return _json_error("task not found", 404)
    tail = request.args.get("tail", 200, type=int)
    return jsonify({"ok": True, "task_id": task_id, "lines": pt.read_logs(task_id, tail=tail)})


@app.post("/preprocess/tasks")
def tasks_create():
    body = request.get_json(silent=True) or {}
    kind = body.get("kind")
    params = body.get("params") or {}
    dataset_id = body.get("dataset_id") or "ukaudi"
    try:
        task = pt.create_task(kind, params=params, dataset_id=dataset_id)
    except ValueError as e:
        return _json_error(str(e), 400)
    pt.start_worker(task["task_id"], dispatch)
    return jsonify({"ok": True, "task": pt.get_task(task["task_id"])}), 201


@app.get("/preprocess/datasets")
def datasets():
    profiles = []
    if PROFILE_DIR.is_dir():
        for p in sorted(PROFILE_DIR.glob("*.json")):
            try:
                profiles.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
    ids = {str(p.get("dataset_id")) for p in profiles}
    if "ukaudi" not in ids:
        profiles.insert(
            0,
            {
                "dataset_id": "ukaudi",
                "label": "UK Audi used cars",
                "entity_type": "vehicle",
                "available": True,
                "source_type": "builtin",
            },
        )
    if not profiles:
        profiles = [
            {
                "dataset_id": "ukaudi",
                "label": "UK Audi used cars",
                "entity_type": "vehicle",
                "available": True,
                "source_type": "builtin",
            }
        ]
    return jsonify({"ok": True, "datasets": profiles})


@app.get("/preprocess/datasets/<dataset_id>/profile")
def dataset_profile(dataset_id: str):
    path = PROFILE_DIR / f"{dataset_id}.json"
    if path.is_file():
        return jsonify({"ok": True, "profile": json.loads(path.read_text(encoding="utf-8"))})
    if dataset_id == "ukaudi":
        return jsonify({"ok": True, "profile": _default_ukaudi_profile()})
    return _json_error("profile not found", 404)


# —— Custom Dataset Upload V1 ——


@app.get("/preprocess/datasets/uploads")
def dataset_upload_list():
    """List recent upload drafts for resume."""
    from structure import dataset_upload as du

    try:
        limit = int(request.args.get("limit") or 20)
    except (TypeError, ValueError):
        limit = 20
    try:
        result = du.list_upload_drafts(limit=limit)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads")
def dataset_upload_create():
    from structure import dataset_upload as du

    if "file" not in request.files:
        return _json_error("multipart field 'file' required")
    f = request.files["file"]
    if not f or not f.filename:
        return _json_error("empty filename")
    data = f.read()
    try:
        meta = du.create_upload(f.filename, data)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "upload": du.public_upload_view(meta)}), 201


@app.delete("/preprocess/datasets/uploads/<upload_id>")
def dataset_upload_delete(upload_id: str):
    """Delete one upload draft directory. Imported datasets are left in place."""
    from structure import dataset_upload as du

    try:
        result = du.delete_upload_draft(upload_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get("/preprocess/datasets/uploads/<upload_id>")
def dataset_upload_get(upload_id: str):
    from structure import dataset_upload as du

    try:
        meta = du.get_upload(upload_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, "upload": du.public_upload_view(meta)})


@app.patch("/preprocess/datasets/uploads/<upload_id>/ui-step")
def dataset_upload_ui_step(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        meta = du.set_upload_ui_step(upload_id, body.get("step") or 1)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "upload": du.public_upload_view(meta)})


@app.post("/preprocess/datasets/uploads/<upload_id>/parse")
def dataset_upload_parse(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        meta = du.parse_upload(
            upload_id,
            encoding=body.get("encoding"),
            delimiter=body.get("delimiter"),
            header_row=bool(body.get("header_row", True)),
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "upload": du.public_upload_view(meta)})


@app.put("/preprocess/datasets/uploads/<upload_id>/schema")
def dataset_upload_schema(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        meta = du.update_schema(upload_id, body)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "upload": du.public_upload_view(meta)})


@app.post("/preprocess/datasets/uploads/<upload_id>/assess")
def dataset_upload_assess(upload_id: str):
    from structure import dataset_upload as du

    try:
        meta = du.assess_upload(upload_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    view = du.public_upload_view(meta)
    return jsonify({"ok": True, "upload": view, "assessment": view.get("assessment")})


@app.post("/preprocess/datasets/uploads/<upload_id>/import")
def dataset_upload_import(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.import_upload(
            upload_id, force_warnings_ack=bool(body.get("force_warnings_ack"))
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/transform")
def dataset_upload_column_transform_get(upload_id: str, column: str):
    from structure import dataset_upload as du

    try:
        meta = du.get_upload(upload_id)
        summary = du.column_transform_summary(meta, column)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, "transform": summary})


@app.get("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/labels")
def dataset_upload_column_labels(upload_id: str, column: str):
    from structure import dataset_upload as du

    try:
        result = du.column_unique_labels(
            upload_id, column, limit=int(request.args.get("limit") or 500)
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/schema-analysis")
def dataset_upload_schema_analysis(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.run_schema_analysis(upload_id, force=bool(body.get("force")))
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get("/preprocess/datasets/uploads/<upload_id>/schema-analysis")
def dataset_upload_schema_analysis_get(upload_id: str):
    from structure import dataset_upload as du

    try:
        result = du.get_schema_analysis(upload_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get("/preprocess/datasets/uploads/<upload_id>/attributes")
def dataset_upload_attributes(upload_id: str):
    from structure import dataset_upload as du

    try:
        result = du.list_attributes(upload_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/derivations")
def dataset_upload_derivation_create(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.create_derivation(upload_id, body)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.patch("/preprocess/datasets/uploads/<upload_id>/derivations/<derivation_id>")
def dataset_upload_derivation_patch(upload_id: str, derivation_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.update_derivation(upload_id, derivation_id, body)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.delete("/preprocess/datasets/uploads/<upload_id>/derivations/<derivation_id>")
def dataset_upload_derivation_delete(upload_id: str, derivation_id: str):
    from structure import dataset_upload as du

    try:
        result = du.delete_derivation(upload_id, derivation_id)
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/duplicate-check")
def dataset_upload_duplicate_check(upload_id: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.run_duplicate_check(
            upload_id,
            force=bool(body.get("force")),
            ack_warnings=bool(body.get("ack_warnings")),
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/suggest")
def dataset_upload_column_suggest(upload_id: str, column: str):
    from structure import dataset_upload as du

    try:
        body = request.get_json(silent=True) or {}
        target = body.get("target") or body.get("extract_target_key")
        derivation_id = body.get("derivation_id")
        result = du.suggest_column_transform(
            upload_id,
            column,
            target=str(target) if target else None,
            derivation_id=str(derivation_id) if derivation_id else None,
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/order-levels")
def dataset_upload_column_order_levels(upload_id: str, column: str):
    """LLM default order for ordinal Levels when Configure opens."""
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.order_column_ordinal_levels(
            upload_id,
            column,
            labels=body.get("labels"),
            target=str(body.get("target") or body.get("extract_target_key") or "") or None,
            derivation_id=str(body.get("derivation_id") or "") or None,
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.put("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/draft")
def dataset_upload_column_draft(upload_id: str, column: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.save_column_transform_draft(
            upload_id,
            column,
            body.get("rule") or body,
            derivation_id=body.get("derivation_id"),
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/run")
def dataset_upload_column_run(upload_id: str, column: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    try:
        result = du.run_column_transform(
            upload_id,
            column,
            body.get("rule"),
            derivation_id=body.get("derivation_id"),
        )
    except FileNotFoundError:
        return _json_error("upload not found", 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get(
    "/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/attempts/<attempt_id>"
)
def dataset_upload_column_attempt(upload_id: str, column: str, attempt_id: str):
    from structure import dataset_upload as du

    try:
        result = du.get_column_transform_attempt(
            upload_id,
            column,
            attempt_id,
            offset=int(request.args.get("offset") or 0),
            limit=int(request.args.get("limit") or 50),
            status=request.args.get("status"),
            derivation_id=request.args.get("derivation_id"),
        )
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.post("/preprocess/datasets/uploads/<upload_id>/columns/<path:column>/accept")
def dataset_upload_column_accept(upload_id: str, column: str):
    from structure import dataset_upload as du

    body = request.get_json(silent=True) or {}
    attempt_id = body.get("attempt_id")
    if not attempt_id:
        return _json_error("attempt_id required")
    try:
        result = du.accept_column_transform(
            upload_id,
            column,
            str(attempt_id),
            derivation_id=body.get("derivation_id"),
        )
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(result)


@app.get("/preprocess/datasets/<dataset_id>/raw_overview")
def raw_overview(dataset_id: str):
    # Built-in datasets: true raw CSV. User uploads: working view overlays
    # Accepted Step-2 transforms / derived attributes onto immutable raw.
    try:
        from structure.dataset_upload import (
            column_descriptions_map,
            load_dataset_profile,
            load_working_dataframe,
            materialize_working_csv,
            resolve_raw_csv_path,
        )

        raw = resolve_raw_csv_path(dataset_id)
        profile = load_dataset_profile(dataset_id) or {}
    except Exception:
        raw = (NEWINPUT / "audi.csv") if dataset_id == "ukaudi" else None
        profile = {}
    if raw is None or not raw.is_file():
        return _json_error(f"raw dataset not found for {dataset_id}", 404)
    try:
        working_df = None
        if profile.get("source_type") == "user_upload":
            try:
                # Always rebuild from typed/*.json so each Import re-renders.
                materialize_working_csv(dataset_id)
                working_df = load_working_dataframe(dataset_id)
            except Exception:
                working_df = None
        if working_df is not None:
            display_fields = [c for c in working_df.columns if c != "entity_id"]
            overview = _profile_dataframe(
                working_df, pool_file="working/data.csv", display_fields=display_fields
            )
            overview["is_raw"] = False
            overview["is_working_view"] = True
            applied = int(getattr(working_df, "attrs", {}).get("working_applied_typed") or 0)
            overview["accepted_overlay_count"] = applied
            overview["rendered_at"] = datetime.utcnow().isoformat() + "Z"
            overview["note"] = (
                "Working view re-rendered from Accepted transforms / derived attributes "
                f"({applied} typed overlay(s)). Immutable raw CSV is unchanged."
            )
        else:
            overview = _build_raw_overview(raw)
            overview["is_raw"] = True
            overview["note"] = (
                "Raw overview only. Core cleaning happens in Step 2 after you select attributes."
            )
        try:
            descs = column_descriptions_map(dataset_id)
            if descs and overview.get("columns"):
                for col in overview["columns"]:
                    name = col.get("name") or col.get("field")
                    if name and descs.get(name):
                        col["user_description"] = descs[name]
        except Exception:
            pass
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "overview": overview})


@app.get("/preprocess/datasets/<dataset_id>/attribute_analysis")
def attribute_analysis(dataset_id: str):
    try:
        cc = _core_cleaning()
        profile = cc.analyze_attributes(dataset_id)
        cc.attach_direction_meanings(profile)
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "analysis": profile})


@app.post("/preprocess/datasets/<dataset_id>/suggest_soft_aspects")
def suggest_soft_aspects(dataset_id: str):
    """LLM soft-clue catalog for Step 3 (name + short description)."""
    from structure.soft_aspects import build_dataset_context, suggest_soft_aspects as _suggest

    body = request.get_json(silent=True) or {}
    try:
        ctx = build_dataset_context(dataset_id)
    except Exception as e:
        return _json_error(str(e), 500)
    if not ctx.get("columns") and dataset_id != "ukaudi":
        # Still allow ukaudi / empty via helper; otherwise require context.
        pass
    exclude = body.get("exclude_aspects")
    if not isinstance(exclude, list):
        exclude = []
    try:
        result = _suggest(
            dataset_id=dataset_id,
            context=ctx,
            exclude_aspects=[str(x) for x in exclude if x],
        )
    except Exception as e:
        return _json_error(str(e), 500)
    result["dataset_context"] = {
        "generation_mode": ctx.get("generation_mode"),
        "label": ctx.get("label"),
        "entity_type": ctx.get("entity_type"),
        "column_count": len(ctx.get("columns") or []),
        "schema_fingerprint": ctx.get("schema_fingerprint"),
    }
    return jsonify({"ok": True, **result})


@app.post("/preprocess/datasets/<dataset_id>/profile_soft_aspects")
def profile_soft_aspects(dataset_id: str):
    """Fill evidence / generation_mode / instructions for selected soft aspects."""
    from structure.soft_aspects import build_dataset_context, profile_soft_aspects as _profile

    body = request.get_json(silent=True) or {}
    names = body.get("aspects") or body.get("soft_aspects") or []
    if not isinstance(names, list) or not names:
        return _json_error("aspects list required")
    prior = body.get("descriptions") or body.get("description_by_name") or {}
    if not isinstance(prior, dict):
        prior = {}
    try:
        ctx = build_dataset_context(dataset_id)
        result = _profile(
            dataset_id=dataset_id,
            aspect_names=[str(x) for x in names],
            prior_descriptions={str(k): str(v) for k, v in prior.items()},
            context=ctx,
        )
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, **result})


def _matching_profile_text_dir(dataset_id: str, text_run_id: str | None):
    if not text_run_id:
        return None
    return rr.find_run(text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)


@app.get("/preprocess/datasets/<dataset_id>/matching_profile")
def get_matching_profile(dataset_id: str):
    """Cached Step 5 matching profile for the current Core pool (never builds)."""
    from structure import matching_profile_service as mps

    try:
        prof = mps.cached_profile(dataset_id)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "profile": mps.summarize(prof)})


@app.post("/preprocess/datasets/<dataset_id>/matching_profile")
def build_matching_profile(dataset_id: str):
    """LLM-suggested + statistics-validated matching profile (cached per schema + pool)."""
    from structure import matching_profile_service as mps

    body = request.get_json(silent=True) or {}
    try:
        prof = mps.get_profile(
            dataset_id,
            text_run_dir=_matching_profile_text_dir(dataset_id, body.get("text_run_id")),
            use_llm=bool(body.get("use_llm", True)),
            force=bool(body.get("force")),
        )
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "profile": mps.summarize(prof), "cache_hit": bool(prof.get("cache_hit"))})


@app.post("/preprocess/datasets/<dataset_id>/infer_directions")
def infer_directions(dataset_id: str):
    body = request.get_json(silent=True) or {}
    names = body.get("attributes")
    try:
        cc = _core_cleaning()
        result = cc.infer_directions(dataset_id, names)
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, **result})


@app.post("/preprocess/datasets/<dataset_id>/direction_hint")
def direction_hint(dataset_id: str):
    body = request.get_json(silent=True) or {}
    attr = body.get("attribute")
    direction = body.get("direction")
    if not attr or not direction:
        return _json_error("attribute and direction required")
    try:
        cc = _core_cleaning()
        hint = cc.direction_change_hint(str(attr), str(direction))
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "hint": hint})


@app.post("/preprocess/datasets/<dataset_id>/core4/apply")
def core4_apply(dataset_id: str):
    body = request.get_json(silent=True) or {}
    selected = body.get("selected_core_attributes") or body.get("core4") or []
    directions = body.get("preference_directions") or {}
    sources = body.get("direction_source") or {}
    try:
        cc = _core_cleaning()
        result = cc.apply_core4_cleaning(
            dataset_id,
            list(selected),
            dict(directions),
            dict(sources) if sources else None,
        )
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except ValueError as e:
        return _json_error(str(e), 400)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, **result})


@app.get("/preprocess/datasets/<dataset_id>/core4/report")
def core4_report(dataset_id: str):
    try:
        cc = _core_cleaning()
        report = cc.load_core4_report(dataset_id)
        config = cc.load_core4_config(dataset_id)
    except Exception as e:
        return _json_error(str(e), 500)
    if not report and not config:
        return _json_error("core4 not applied yet", 404)
    try:
        version = dl.core4_state(dataset_id)
    except Exception as e:
        version = {"error": str(e)}
    return jsonify(
        {"ok": True, "report": report, "core4_config": config, "data_version": version}
    )


@app.get("/preprocess/datasets/<dataset_id>/stage_summary")
def stage_summary(dataset_id: str):
    pool_name = request.args.get("pool")
    enh = NEWINPUT / pool_name if pool_name else None
    if enh is None or not enh.is_file():
        for cand in [
            NEWINPUT / "ukaudi_entity_pool_enriched_matched_n1000_v4.csv",
            NEWINPUT / "ukaudi_entity_pool_enriched_matched.csv",
        ]:
            if cand.is_file():
                enh = cand
                break
    try:
        cc = _core_cleaning()
        summary = cc.stage_summary(dataset_id, enh)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify({"ok": True, "summary": summary})


@app.get("/preprocess/datasets/<dataset_id>/enhanced_overview")
def enhanced_overview(dataset_id: str):
    """
    Step 6 overview. Prefer enhanced_run bound to selected matching_run.
    Do NOT default to legacy canonical n1000_v4 (99.4%) as current result.
    Works for any registered dataset that has an enhanced_run (ukaudi or custom).
    """
    enhanced_run_id = request.args.get("enhanced_run_id") or request.args.get("run_id")
    matching_run_id = request.args.get("matching_run_id")
    legacy_pool = request.args.get("pool")  # only for archived/legacy explicit request
    allow_legacy = request.args.get("allow_legacy") in ("1", "true", "yes")

    path = None
    catalog_path = None
    erd = None
    selected_enhanced_id = None
    enrich_meta = {}
    matching_run_dir = None
    source = None

    def _pick_enhanced_run(run_id: str | None = None, match_id: str | None = None):
        if run_id:
            rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_ENHANCED)
            if rd is not None and (rd / "enhanced_pool.csv").is_file():
                return rd, run_id
        if match_id:
            runs = rr.list_runs(
                dataset_id=dataset_id,
                run_type=rr.RUN_TYPE_ENHANCED,
                status=rr.STATUS_COMPLETED,
            )
            for m in runs:
                lin = m.get("lineage") or {}
                if lin.get("matching_run_id") == match_id or m.get("matching_run_id") == match_id:
                    rd = rr.find_run(
                        m["run_id"], dataset_id=dataset_id, run_type=rr.RUN_TYPE_ENHANCED
                    )
                    if rd is not None and (rd / "enhanced_pool.csv").is_file():
                        return rd, m["run_id"]
        # latest completed enhanced run
        runs = rr.list_runs(
            dataset_id=dataset_id,
            run_type=rr.RUN_TYPE_ENHANCED,
            status=rr.STATUS_COMPLETED,
        )
        if runs and not match_id:
            m = runs[0]
            rd = rr.find_run(m["run_id"], dataset_id=dataset_id, run_type=rr.RUN_TYPE_ENHANCED)
            if rd is not None and (rd / "enhanced_pool.csv").is_file():
                return rd, m["run_id"]
        return None, None

    erd, selected_enhanced_id = _pick_enhanced_run(enhanced_run_id, matching_run_id)
    if erd is not None:
        path = erd / "enhanced_pool.csv"
        catalog_path = erd / "attribute_catalog.json"
        source = "enhanced_run"
        emp = erd / "enrich_meta.json"
        if emp.is_file():
            try:
                enrich_meta = json.loads(emp.read_text(encoding="utf-8"))
            except Exception:
                enrich_meta = {}
        mid = matching_run_id or enrich_meta.get("matching_run_id")
        if mid:
            matching_run_dir = rr.find_run(
                mid, dataset_id=dataset_id, run_type=rr.RUN_TYPE_MATCH
            )

    # Explicit legacy only when requested (Technical Details / archived)
    if path is None and legacy_pool and allow_legacy:
        cand = NEWINPUT / legacy_pool
        if cand.is_file():
            path = cand
            source = "legacy_explicit"
            cat_name = request.args.get("catalog") or "attribute_catalog_n1000_v4.json"
            catalog_path = NEWINPUT / cat_name
            if not catalog_path.is_file():
                catalog_path = NEWINPUT / "attribute_catalog.json"

    if path is None or not path.is_file():
        return jsonify(
            {
                "ok": True,
                "overview": None,
                "needs_build": True,
                "message": (
                    "No enhanced_run found for the selected matching run. "
                    "Click Build Enhanced Pool to create one from adjusted matched_pairs_final.csv."
                ),
                "matching_run_id": matching_run_id,
            }
        )

    try:
        overview = _build_enhanced_overview(
            path,
            catalog_path if catalog_path and catalog_path.is_file() else None,
            dataset_id=dataset_id,
            enrich_meta=enrich_meta,
            matching_run_dir=matching_run_dir,
            enhanced_run_id=selected_enhanced_id,
            source=source,
        )
        cc = _core_cleaning()
        overview["stage_summary"] = cc.stage_summary(dataset_id, path)
        overview["core4_config"] = cc.load_core4_config(dataset_id)
        overview["core_cleaning_report"] = cc.load_core4_report(dataset_id)
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(
        {
            "ok": True,
            "overview": overview,
            "enhanced_run_id": selected_enhanced_id,
            "matching_run_id": matching_run_id or enrich_meta.get("matching_run_id"),
            "needs_build": False,
        }
    )


@app.get("/preprocess/datasets/<dataset_id>/text_generation/preview")
def text_generation_preview(dataset_id: str):
    """Step 3: sample generated texts + sparse matrix preview + aspect coverage."""
    try:
        import numpy as np
        import pandas as pd
    except Exception as e:
        return _json_error(str(e), 500)

    run_id = request.args.get("run_id")
    text_path = None
    matrix_path = None
    report_path = None
    gen_meta_path = None
    selected_run_id = None

    if run_id:
        rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
        if rd is None:
            return _json_error(f"text run not found: {run_id}", 404)
        selected_run_id = run_id
        text_path = rd / "text_pool.csv"
        matrix_path = rd / "text_attribute_matrix_sparse.csv"
        report_path = rd / "text_attribute_extraction_report.json"
        gen_meta_path = rd / "generation_meta.json"
    else:
        # prefer latest completed text_run from registry
        runs = rr.list_runs(
            dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT, status=rr.STATUS_COMPLETED
        )
        if not runs:
            runs = rr.list_runs(dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
        if runs:
            selected_run_id = runs[0]["run_id"]
            rd = rr.find_run(selected_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
            if rd is not None:
                text_path = rd / "text_pool.csv"
                matrix_path = rd / "text_attribute_matrix_sparse.csv"
                report_path = rd / "text_attribute_extraction_report.json"
                gen_meta_path = rd / "generation_meta.json"

    # legacy fallback (built-in UK Audi only — never borrow its files for other datasets)
    if (text_path is None or not text_path.is_file()) and dataset_id != "ukaudi":
        return _json_error(f"no text run available for {dataset_id}", 404)
    if text_path is None or not text_path.is_file():
        candidates = sorted(
            NEWINPUT.glob("ukaudi_text_generated*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for c in candidates:
            if c.is_file():
                text_path = c
                break
        legacy_dir = NEWINPUT / "preprocess_runs" / dataset_id
        if matrix_path is None or not matrix_path.is_file():
            matrix_path = NEWINPUT / "text_attribute_matrix_sparse.csv"
            if not matrix_path.is_file():
                matrix_path = legacy_dir / "text_attribute_matrix_sparse.csv"
        if report_path is None or not report_path.is_file():
            report_path = NEWINPUT / "text_attribute_extraction_report.json"
            if not report_path.is_file():
                report_path = legacy_dir / "text_attribute_extraction_report.json"
        if gen_meta_path is None or not gen_meta_path.is_file():
            gen_meta_path = NEWINPUT / "generation_meta.json"
            if not gen_meta_path.is_file():
                gen_meta_path = legacy_dir / "generation_meta.json"

    if text_path is None or not text_path.is_file():
        return _json_error("text pool not found — run Generate & Extract first", 404)

    try:
        tdf = pd.read_csv(text_path)
        if "description_text" in tdf.columns and "generated_text" not in tdf.columns:
            tdf = tdf.rename(columns={"generated_text": "description_text"})
        sample = tdf.head(8).replace({np.nan: None}).to_dict(orient="records")
        for row in sample:
            if "description_text" in row and "generated_text" not in row:
                row["generated_text"] = row["description_text"]
            row["hard_clues_used"] = row.get("listing_clues")
            row["soft_clues_used"] = row.get("aspects")

        matrix_sample = []
        if matrix_path is not None and matrix_path.is_file():
            mdf = pd.read_csv(matrix_path)
            keep = [
                c
                for c in mdf.columns
                if c in ("entity_id", "text_id")
                or c.endswith("_score")
                or c.endswith("_observed")
            ]
            matrix_sample = mdf[keep].head(8).replace({np.nan: None}).to_dict(orient="records")

        report = None
        if report_path is not None and report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
        gen_meta = None
        if gen_meta_path is not None and gen_meta_path.is_file():
            gen_meta = json.loads(gen_meta_path.read_text(encoding="utf-8"))

        # P1 verification report (+ lazy build if missing)
        verification = None
        verify_path = None
        if selected_run_id:
            rd_v = rr.find_run(selected_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
            if rd_v is not None:
                verify_path = rd_v / "generation_verification_report.json"
        if verify_path is not None and verify_path.is_file():
            verification = json.loads(verify_path.read_text(encoding="utf-8"))
            try:
                stale = int(verification.get("report_version") or 0) < int(
                    _quality_reports().VERIFICATION_REPORT_VERSION
                )
            except Exception:
                stale = False
            if stale:
                verification = None
        if verification is None and text_path is not None and text_path.is_file():
            try:
                qr = _quality_reports()
                verification = qr.build_generation_verification_report(
                    text_path,
                    generation_meta=gen_meta or {},
                    text_run_id=selected_run_id,
                )
                if verify_path is not None:
                    qr.write_json(verify_path, verification)
            except Exception:
                verification = None

        # Enrich extraction report with evidence_examples if missing
        attribute_catalog = []
        if report is not None:
            attrs = report.get("attributes") or {}
            needs_enrich = not any(
                isinstance(v, dict) and v.get("evidence_examples") for v in attrs.values()
            )
            if needs_enrich and matrix_path is not None and matrix_path.is_file():
                try:
                    qr = _quality_reports()
                    report = qr.enrich_extraction_report(
                        report,
                        matrix_path,
                        text_pool_csv=text_path,
                        generation_meta=gen_meta or {},
                    )
                    if report_path is not None:
                        report_path.write_text(
                            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                except Exception:
                    pass
            try:
                qr = _quality_reports()
                attribute_catalog = qr.build_attribute_catalog_from_extraction(
                    report, generation_meta=gen_meta or {}
                )
            except Exception:
                attribute_catalog = []

        artifacts = []
        if selected_run_id:
            artifacts.append(f"text_runs/{selected_run_id}/")
        else:
            artifacts.append(text_path.name)
        for name in [
            "text_pool.csv",
            "text_attribute_matrix_sparse.csv",
            "text_attribute_extraction_report.json",
            "generation_meta.json",
            "generation_verification_report.json",
        ]:
            if selected_run_id:
                rd = rr.find_run(selected_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
                if rd is not None and (rd / name).is_file():
                    artifacts.append(name)
            elif (NEWINPUT / name).is_file():
                artifacts.append(name)

        return jsonify(
            {
                "ok": True,
                "text_run_id": selected_run_id,
                "text_pool": (
                    str(text_path.relative_to(NEWINPUT)).replace("\\", "/")
                    if str(text_path).startswith(str(NEWINPUT))
                    else text_path.name
                ),
                "sample_texts": sample,
                "matrix_sample": matrix_sample,
                "extraction_report": report,
                "generation_meta": gen_meta,
                "generation_verification_report": verification,
                "attribute_catalog": attribute_catalog,
                "executor": (gen_meta or {}).get("executor")
                or (verification or {}).get("executor")
                or "template",
                "artifacts": artifacts,
                "ready_for_deid": bool(matrix_path and matrix_path.is_file()),
            }
        )
    except Exception as e:
        return _json_error(str(e), 500)


_deid_mod = None
_qr_mod = None
_refine_mod = None


def _deid_shuffle_batch():
    global _deid_mod
    if _deid_mod is not None:
        return _deid_mod
    path = NEWINPUT / "deid_shuffle_batch.py"
    spec = importlib.util.spec_from_file_location("deid_shuffle_batch", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _deid_mod = mod
    return mod


def _quality_reports():
    global _qr_mod
    if _qr_mod is not None:
        return _qr_mod
    path = NEWINPUT / "quality_reports.py"
    spec = importlib.util.spec_from_file_location("quality_reports", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _qr_mod = mod
    return mod


def _matching_score_refine():
    global _refine_mod
    if _refine_mod is not None:
        return _refine_mod
    # matching_score_refine imports siblings under newInput (e.g. match_postprocess_constraints)
    ni = str(NEWINPUT)
    if ni not in sys.path:
        sys.path.insert(0, ni)
    path = NEWINPUT / "matching_score_refine.py"
    spec = importlib.util.spec_from_file_location("matching_score_refine", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _refine_mod = mod
    return mod


@app.get("/preprocess/datasets/<dataset_id>/matching/quality")
def matching_quality(dataset_id: str):
    """P1.5/P1.5b: comparison / risky matches / confidence / wrong examples."""
    run_id = request.args.get("run_id")
    pilot = request.args.get("pilot_dir")
    selection_mode = request.args.get("selection_mode") or "adjusted_score_reranking"
    force = request.args.get("force") in ("1", "true", "yes")
    mrd = None
    if run_id:
        mrd = rr.find_run(run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_MATCH)
        if mrd is None:
            return _json_error(f"matching run not found: {run_id}", 404)
    elif pilot:
        p = NEWINPUT / pilot
        if not p.is_dir():
            return _json_error(f"pilot_dir not found: {pilot}", 404)
        mrd = p
    else:
        runs = rr.list_runs(
            dataset_id=dataset_id,
            run_type=rr.RUN_TYPE_MATCH,
            status=rr.STATUS_COMPLETED,
        )
        if runs:
            mrd = rr.find_run(runs[0]["run_id"], dataset_id=dataset_id, run_type=rr.RUN_TYPE_MATCH)
        else:
            fallback = NEWINPUT / "gleam_closed" / "ukaudi_n1000_s42_v4"
            mrd = fallback if fallback.is_dir() else None
    if mrd is None:
        return _json_error("no matching run or pilot available", 404)

    meta = {}
    for mp in (mrd / "matching_run_meta.json", mrd / "meta.json"):
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    pilot_dir = None
    pilot_rel = meta.get("pilot_dir") or (meta.get("params") or {}).get("pilot_dir")
    if pilot_rel:
        cand = NEWINPUT / str(pilot_rel)
        if cand.is_dir():
            pilot_dir = cand
    if pilot_dir is None and (mrd / "structured.csv").is_file():
        pilot_dir = mrd
    if pilot_dir is None and (NEWINPUT / "gleam_closed" / "ukaudi_n1000_s42_v4").is_dir():
        pilot_dir = NEWINPUT / "gleam_closed" / "ukaudi_n1000_s42_v4"

    need_refine = force or not (mrd / "matching_comparison_report.json").is_file()
    if need_refine:
        try:
            refine = _matching_score_refine()
            refine.refine_matching_run(
                mrd,
                pilot_dir=pilot_dir,
                matching_run_id=run_id or mrd.name,
                selection_mode=selection_mode,
            )
        except Exception as e:
            return _json_error(str(e), 500)

    def _load(name):
        p = mrd / name
        if not p.is_file():
            return None
        if name.endswith(".json"):
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _load_csv(name, n=40):
        p = mrd / name
        if not p.is_file():
            return []
        try:
            import pandas as pd
            import numpy as np

            return (
                pd.read_csv(p).head(n).replace({np.nan: None}).to_dict(orient="records")
            )
        except Exception:
            return []

    dist = _load("confidence_distribution.json") or {}
    wrong = _load("wrong_examples.json") or {}
    comparison = _load("matching_comparison_report.json") or {}
    run_meta = _load("matching_run_meta.json") or meta or {}
    risky_rows = _load_csv("risky_matches.csv", 40)
    if not risky_rows:
        risky_rows = _load_csv("low_confidence_pairs.csv", 40)

    mode = (
        comparison.get("selection_mode")
        or run_meta.get("selection_mode")
        or selection_mode
    )

    # Closed-world funnel counts (batch → has text → accepted)
    pilot_meta = {}
    if pilot_dir is not None:
        for pm in (pilot_dir / "meta.json", pilot_dir / "run_meta.json"):
            if pm.is_file():
                try:
                    pilot_meta = json.loads(pm.read_text(encoding="utf-8"))
                    break
                except Exception:
                    pass
    batch_size = (
        run_meta.get("batch_size")
        or (run_meta.get("params") or {}).get("batch_size")
        or pilot_meta.get("enhanced_pool_size")
        or pilot_meta.get("left_count")
        or comparison.get("batch_size")
    )
    matchable = (
        pilot_meta.get("matchable_left_count")
        or pilot_meta.get("right_count")
        or comparison.get("left_entity_count")
    )
    unmatchable = pilot_meta.get("unmatchable_left_count")
    if unmatchable is None and batch_size is not None and matchable is not None:
        try:
            unmatchable = max(0, int(batch_size) - int(matchable))
        except Exception:
            unmatchable = None
    accepted = comparison.get("adjusted_selected_count")
    text_not_accepted = None
    if matchable is not None and accepted is not None:
        try:
            text_not_accepted = max(0, int(matchable) - int(accepted))
        except Exception:
            text_not_accepted = None
    funnel = {
        "batch_size": int(batch_size) if batch_size is not None else None,
        "matchable_left_count": int(matchable) if matchable is not None else None,
        "unmatchable_left_count": int(unmatchable) if unmatchable is not None else None,
        "accepted_count": int(accepted) if accepted is not None else None,
        "text_not_accepted_count": text_not_accepted,
        "pilot_dir": (
            str(pilot_dir.relative_to(NEWINPUT)).replace("\\", "/")
            if pilot_dir is not None and str(pilot_dir).startswith(str(NEWINPUT))
            else (str(pilot_rel) if pilot_rel else None)
        ),
    }

    profile_doc = None
    for base in (mrd, pilot_dir):
        if base is not None and (base / "matching_profile.json").is_file():
            try:
                profile_doc = json.loads((base / "matching_profile.json").read_text(encoding="utf-8"))
                break
            except Exception:
                pass
    eval_notes = {}
    if pilot_dir is not None and (pilot_dir / "eval_report.json").is_file():
        try:
            eval_notes = json.loads((pilot_dir / "eval_report.json").read_text(encoding="utf-8")).get("notes") or {}
        except Exception:
            eval_notes = {}
    from structure import matching_profile_service as mps

    matching_config = {
        "blocking": pilot_meta.get("blocking")
        or {"method": "a3_vehicle", "candidate_k": pilot_meta.get("neighbor_k"), "legacy": True},
        "candidate_metrics": pilot_meta.get("candidate_metrics"),
        "candidate_gate": pilot_meta.get("candidate_gate"),
        "llm_topk": run_meta.get("llm_topk") or (run_meta.get("params") or {}).get("llm_topk"),
        "llm_left_limit": run_meta.get("llm_left_limit"),
        "min_candidates": (run_meta.get("matching_config") or {}).get("min_candidates")
        or (run_meta.get("params") or {}).get("min_candidates")
        or 0,
        "llm_prompt": eval_notes.get("matching_prompt")
        or ("schema_profile" if profile_doc else "vehicle_baseline"),
        "conflict_rules": comparison.get("conflict_rules")
        or ("matching_profile" if profile_doc else "vehicle_baseline"),
        "matching_profile": mps.summarize(profile_doc),
    }

    return jsonify(
        {
            "ok": True,
            "matching_run_id": run_id or mrd.name,
            "selection_mode": mode,
            "reason_source": "heuristic",
            "comparison": comparison,
            "funnel": funnel,
            "matching_config": matching_config,
            "confidence_distribution": dist,
            "wrong_examples": wrong,
            "risky_matches": risky_rows,
            "low_confidence_pairs": risky_rows,
            "low_confidence_threshold": 0.65,
            "has_gold": bool(comparison.get("has_gold") or dist.get("has_gold")),
            "note": (
                "Risky Matches are listed for diagnosis. "
                "P1.5/P1.5b does not provide manual review in the UI."
            ),
            "note_zh": "Risky matches are listed here for diagnosis. P1.5/P1.5b does not provide a manual review action.",
        }
    )


@app.post("/preprocess/datasets/<dataset_id>/deid_shuffle/batch_preview")
def deid_batch_preview(dataset_id: str):
    """Dry-run: sample N from core-cleaned pool and join text run by entity_id."""
    body = request.get_json(silent=True) or {}
    text_run_id = body.get("text_run_id") or request.args.get("text_run_id")
    batch_size = int(body.get("batch_size") or body.get("n") or 1000)
    seed = int(body.get("seed") if body.get("seed") is not None else 42)
    if not text_run_id:
        return _json_error("text_run_id required", 400)
    rd = rr.find_run(text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
    if rd is None:
        return _json_error(f"text_run not found: {text_run_id}", 404)
    tmeta = rr.read_meta(rd) or {}
    if tmeta.get("status") != rr.STATUS_COMPLETED:
        return _json_error(
            f"text_run {text_run_id} is not completed ({tmeta.get('status')})", 409
        )
    try:
        dl.require_valid_run(tmeta, "Text run")
    except RuntimeError as e:
        return _json_error(str(e), 409)
    text_path = rd / "text_pool.csv"
    if not text_path.is_file():
        return _json_error("text_pool.csv missing in text run", 404)
    try:
        mod = _deid_shuffle_batch()
        built = mod.sample_and_join(
            batch_size=batch_size,
            seed=seed,
            text_pool=text_path,
            dataset_id=dataset_id,
            preview_rows=12,
        )
    except ValueError as e:
        return _json_error(str(e), 400)
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 500)

    return jsonify(
        {
            "ok": True,
            "dataset_id": dataset_id,
            "text_run_id": text_run_id,
            "preview": {
                "source_structured_pool": built["source_structured_pool"],
                "source_text_pool": built["source_text_pool"],
                "batch_size": built["batch_size"],
                "seed": built["seed"],
                "structured_pool_size": built["structured_pool_size"],
                "text_run_text_count": built["text_run_text_count"],
                "sampled_structured_count": built["sampled_structured_count"],
                "matched_text_count": built["matched_text_count"],
                "missing_text_count": built["missing_text_count"],
                "text_run_coverage_estimate": built["text_run_coverage_estimate"],
                "join_preview": built["join_preview"],
                "join_preview_columns": built.get("join_preview_columns") or [],
            },
        }
    )


@app.get("/preprocess/datasets/<dataset_id>/deid_shuffle/report")
def deid_shuffle_report(dataset_id: str):
    run_id = request.args.get("run_id")
    meta_path = None
    if run_id:
        rd = rr.find_run(run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_DEID)
        if rd is not None:
            meta_path = rd / "deid_shuffle_meta.json"
    if meta_path is None or not meta_path.is_file():
        completed = rr.list_runs(
            dataset_id=dataset_id, run_type=rr.RUN_TYPE_DEID, status=rr.STATUS_COMPLETED
        )
        if completed:
            rd = rr.find_run(
                completed[0]["run_id"], dataset_id=dataset_id, run_type=rr.RUN_TYPE_DEID
            )
            if rd is not None:
                meta_path = rd / "deid_shuffle_meta.json"
                run_id = completed[0]["run_id"]
    if meta_path is None or not meta_path.is_file():
        meta_path = NEWINPUT / "preprocess_runs" / dataset_id / "deid_shuffle_meta.json"
        if not meta_path.is_file():
            runs = sorted(
                (NEWINPUT / "preprocess_runs" / dataset_id).glob(
                    "deid_n*_s*/deid_shuffle_meta.json"
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            meta_path = runs[0] if runs else meta_path
    if not meta_path.is_file():
        return _json_error("de-ID not run yet", 404)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as e:
        return _json_error(str(e), 500)
    return jsonify(
        {
            "ok": True,
            "report": meta,
            "deid_shuffle_run_id": run_id or meta.get("deid_shuffle_run_id"),
            "meta_path": str(meta_path.relative_to(NEWINPUT)).replace("\\", "/"),
        }
    )


@app.get("/preprocess/enhanced_pools")
def list_enhanced_pools():
    pools = []
    # All datasets: do not default dataset_id to ukaudi.
    for m in rr.list_runs(dataset_id=None, run_type=rr.RUN_TYPE_ENHANCED, status=rr.STATUS_COMPLETED):
        pools.append(
            {
                "enhanced_pool_id": m.get("run_id"),
                "display_name": m.get("display_name"),
                "dataset_id": m.get("dataset_id"),
                "status": m.get("status"),
                "created_at": m.get("created_at"),
                "lineage": m.get("lineage") or {},
                "file": (m.get("_path") or "") + "/enhanced_pool.csv",
                "source": "registry",
            }
        )
    for p in sorted(NEWINPUT.glob("ukaudi_entity_pool_enriched_matched*.csv")):
        pools.append(
            {
                "file": p.name,
                "rows": _quick_row_count(p),
                "mtime": p.stat().st_mtime,
                "source": "legacy",
                "dataset_id": "ukaudi",
            }
        )
    return jsonify({"ok": True, "pools": pools})


@app.get("/preprocess/datasets/<dataset_id>/enhanced_runs/<run_id>/query_config_attrs")
def enhanced_run_query_config_attrs(dataset_id: str, run_id: str):
    """
    Core + supplement candidates for Training / Inference Query Config,
    bound to the selected enhanced_run (snapshot), not live core4_current.
    """
    try:
        from structure.core_attr_snapshot import get_query_config_attrs

        data = get_query_config_attrs(dataset_id, run_id, allow_legacy_fallback=True)
        # Drop heavy catalog blob from default response; include slim fields only
        slim = {k: v for k, v in data.items() if k != "attribute_catalog"}
        slim["ok"] = True
        return jsonify(slim)
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 500)


@app.post("/preprocess/datasets/<dataset_id>/estimate_candidate_pool")
def estimate_candidate_pool(dataset_id: str):
    """
    Dry-run candidate-pool sizes for Training C panel (no algorithm_input write).
    Body: sample_n, attributes|core+extras, pool_mode, pool_target?, brand_id?,
          enhanced_pool_id? (informational; pool file currently brand enriched).
    """
    body = request.get_json(silent=True) or {}
    try:
        from structure.dataset_catalog import (
            canonicalize_attributes,
            LEGACY_CORE_ATTRS,
            resolve_training_pool,
        )
        from structure import dataset_catalog as dc

        brand_id = body.get("brand_id") or ("audi" if dataset_id == "ukaudi" else "audi")
        n = int(body.get("sample_n") or body.get("n") or 100)
        pool_mode = body.get("pool_mode") or "near_skyline"
        pool_target = body.get("pool_target")
        if pool_target is not None:
            pool_target = int(pool_target)
        pool_multiplier = float(body.get("pool_multiplier") or 2.5)
        pool_min_extra = int(body.get("pool_min_extra") or 50)
        core = list(
            body.get("core_attrs")
            or body.get("selected_core_attributes")
            or LEGACY_CORE_ATTRS
        )
        extras = list(
            body.get("extra_attrs")
            or body.get("selected_supplement_attributes")
            or []
        )
        attrs = body.get("attributes")
        if attrs:
            attrs = list(attrs)
        else:
            attrs = canonicalize_attributes(core, extras)

        enhanced_pool_id = body.get("enhanced_pool_id") or body.get("enhanced_run_id")
        pool = resolve_training_pool(
            dataset_id=dataset_id,
            brand_id=brand_id,
            attrs=attrs,
            enhanced_pool_id=enhanced_pool_id,
        )
        if pool is None or not pool.is_file():
            return _json_error(f"No entity pool for brand={brand_id}", 404)

        mod = dc._load_export_module()
        est = mod.estimate_candidate_pool(
            n=n,
            attrs=attrs,
            pool_path=pool,
            pool_mode=pool_mode,
            pool_target=pool_target,
            pool_multiplier=pool_multiplier,
            pool_min_extra=pool_min_extra,
            filter_values=body.get("filter_values") or {},
        )
        est["dataset_id"] = dataset_id
        est["brand_id"] = brand_id
        est["enhanced_pool_id"] = body.get("enhanced_pool_id")
        est["dataset_label"] = (
            "uk-audi" if dataset_id in ("ukaudi", "uk_audi", "audi") else dataset_id
        )
        return jsonify(est)
    except FileNotFoundError as e:
        return _json_error(str(e), 404)
    except Exception as e:
        return _json_error(str(e), 400)


_SOFT_PER_TEXT_RANGES = {"1-2": (1, 2), "1-4": (1, 4), "2-4": (2, 4)}
_HARD_CLUES_AVG = {"low": 1.2, "medium": 2.0, "high": 3.0}
# Seconds per text for one LLM worker at unit workload; measured on qwen-plus.
_DEFAULT_SEC_PER_UNIT = 2.47
_EXTRACT_SEC_PER_TEXT = 0.0035
_GEN_OVERHEAD_SEC = 30.0
_LOG_PROGRESS_RE = None
_CALIBRATION_CACHE: dict[tuple[str, float], dict | None] = {}


def _workload_units(soft_avg: float, hard_avg: float) -> float:
    """Relative LLM cost per text; more clues → longer prompt + output."""
    return 1.0 + 0.12 * soft_avg + 0.08 * hard_avg


def _soft_avg(spec: str, n_focus: int | None) -> float:
    lo, hi = _SOFT_PER_TEXT_RANGES.get(str(spec or "1-4").replace("–", "-"), (1, 4))
    if n_focus:
        hi = max(lo, min(hi, int(n_focus)))
    return (lo + hi) / 2.0


def _calibrate_from_log(log_path: Path, params: dict) -> dict | None:
    """Throughput from one text run's timestamped progress lines."""
    global _LOG_PROGRESS_RE
    import re

    try:
        key = (str(log_path), log_path.stat().st_mtime)
    except OSError:
        return None
    if key in _CALIBRATION_CACHE:
        return _CALIBRATION_CACHE[key]
    if _LOG_PROGRESS_RE is None:
        _LOG_PROGRESS_RE = re.compile(
            r"^\[(\d{2}):(\d{2}):(\d{2})\]\s+LLM text progress:\s+(\d+)\s*/\s*(\d+)"
        )
    workers = 6
    first = last = None
    day = 0
    prev_sec = None
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "--max-workers" in line:
                    m = re.search(r"--max-workers\s+(\d+)", line)
                    if m:
                        workers = max(1, int(m.group(1)))
                m = _LOG_PROGRESS_RE.match(line)
                if not m:
                    continue
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                if prev_sec is not None and sec < prev_sec:
                    day += 86400
                prev_sec = sec
                t = sec + day
                done = int(m.group(4))
                if first is None:
                    first = (t, done)
                last = (t, done)
    except OSError:
        return None
    result = None
    if first and last and last[1] - first[1] >= 50 and last[0] > first[0]:
        sec_per_text = (last[0] - first[0]) / float(last[1] - first[1])
        units = _workload_units(
            _soft_avg(params.get("soft_per_text") or params.get("soft_clues_per_text"), None),
            _HARD_CLUES_AVG.get(
                str(params.get("hard_density") or params.get("hard_clue_density") or "medium"),
                2.0,
            ),
        )
        result = {
            "sec_per_unit": sec_per_text * workers / units,
            "texts_observed": last[1] - first[1],
        }
    _CALIBRATION_CACHE[key] = result
    return result


def _text_gen_calibration(dataset_id: str) -> dict:
    """Median throughput of recent LLM text runs, preferring this dataset."""
    samples: list[tuple[str, dict]] = []
    runs = rr.list_runs(run_type=rr.RUN_TYPE_TEXT)
    runs.sort(key=lambda m: (m.get("dataset_id") != dataset_id, ""))
    for meta in runs:
        params = meta.get("params") or {}
        if str(params.get("executor") or "llm") != "llm":
            continue
        if not meta.get("_path"):
            continue
        rd = NEWINPUT / meta["_path"]
        if not (rd / "logs.txt").is_file():
            continue
        cal = _calibrate_from_log(rd / "logs.txt", params)
        if cal:
            samples.append((str(meta.get("run_id")), cal))
        if len(samples) >= 3:
            break
    if not samples:
        return {"source": "default", "sec_per_unit": _DEFAULT_SEC_PER_UNIT, "runs": []}
    vals = sorted(c["sec_per_unit"] for _, c in samples)
    return {
        "source": "history",
        "sec_per_unit": vals[len(vals) // 2],
        "runs": [rid for rid, _ in samples],
    }


@app.get("/preprocess/datasets/<dataset_id>/text_generation/estimate")
def text_generation_estimate(dataset_id: str):
    """Step 3 A: expected text count + duration before launching generation."""
    pool = NEWINPUT / "preprocess_runs" / dataset_id / "core_cleaned_structured_pool.csv"
    if not pool.is_file():
        return _json_error(
            "core-cleaned pool missing — run Step 2 (Core cleaning) first", 404
        )
    try:
        coverage = max(0.0, min(1.0, float(request.args.get("coverage", 0.7))))
        workers = max(1, int(request.args.get("max_workers", 6)))
        n_focus = int(request.args.get("n_focus", 0)) or None
    except ValueError as e:
        return _json_error(str(e), 400)
    soft_spec = request.args.get("soft_per_text", "1-4")
    hard = str(request.args.get("hard_density", "medium")).lower()

    pool_rows = _quick_row_count(pool)
    text_count = max(0, min(pool_rows, int(round(pool_rows * coverage))))
    soft_avg = _soft_avg(soft_spec, n_focus)
    hard_avg = _HARD_CLUES_AVG.get(hard, 2.0)
    units = _workload_units(soft_avg, hard_avg)
    cal = _text_gen_calibration(dataset_id)
    sec_per_text = cal["sec_per_unit"] * units / workers
    gen_sec = text_count * sec_per_text
    extract_sec = text_count * _EXTRACT_SEC_PER_TEXT + 5.0 if text_count else 0.0
    total = gen_sec + extract_sec + (_GEN_OVERHEAD_SEC if text_count else 0.0)
    return jsonify(
        {
            "ok": True,
            "dataset_id": dataset_id,
            "pool_rows": pool_rows,
            "text_count": text_count,
            "coverage": coverage,
            "soft_clues_avg": soft_avg,
            "hard_clues_avg": hard_avg,
            "max_workers": workers,
            "sec_per_text": round(sec_per_text, 4),
            "seconds_generation": round(gen_sec, 1),
            "seconds_extraction": round(extract_sec, 1),
            "seconds_total": round(total, 1),
            "calibration": cal,
        }
    )


def _quick_row_count(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return -1


def _default_ukaudi_profile() -> dict:
    return {
        "dataset_id": "ukaudi",
        "label": "UK Audi used cars",
        "entity_type": "vehicle",
        "available": True,
        "source": "Kaggle public dataset (100,000 UK Used Car Data Set — Audi subset)",
        "source_url": "https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes",
        "description": (
            "Structured used-car listings for Audi vehicles in the UK market "
            "(year, price, mileage, tax, mpg, engine size, model, fuel type, transmission, etc.). "
            "Originally published as an open Kaggle dataset for price / condition analysis. "
            "In this demo we clean the Audi slice into an entity pool, synthesize field-conditioned "
            "listing-style text, then run closed-world entity matching to build a text-enhanced pool "
            "for interactive preference search."
        ),
        "raw_table": "audi.csv",
        "structured_table": "ukaudi_entity_pool_core_cleaned.csv",
        "text_pool_default": "ukaudi_text_generated_v4.csv",
        "core_attributes_default": ["year", "price", "mileage", "tax"],
        "core_directions_default": {
            "year": "higher_is_better",
            "price": "lower_is_better",
            "mileage": "lower_is_better",
            "tax": "lower_is_better",
        },
        "available_numeric_fields": ["year", "price", "mileage", "tax", "mpg", "engineSize"],
        "available_categorical_fields": ["model", "transmission", "fuelType"],
        "structured_extras": ["mpg", "engineSize"],
        "soft_aspects": [
            "economy",
            "comfort",
            "family",
            "maintenance",
            "condition",
            "reliability",
            "sportiness",
            "safety",
            "appearance",
            "technology",
        ],
        "matching_fields": [
            "model",
            "year",
            "fuelType",
            "transmission",
            "mileage",
            "price",
            "engineSize",
        ],
        "batch_size_presets": [300, 1000, 1500],
        "batch_size_max": 1500,
        "default_seed": 42,
        "default_coverage": 0.7,
        "text_version_default": "v4",
    }


_FIELD_LABELS = {
    "model": "model name",
    "year": "reg year",
    "price": "listing price",
    "transmission": "gearbox",
    "mileage": "odometer",
    "fuelType": "fuel",
    "tax": "road tax",
    "mpg": "fuel economy",
    "engineSize": "engine L",
    "source_row": "source row",
    "entity_id": "entity id",
    "matching_status": "text attach",
    "matched_text_id": "matched text",
    "matching_confidence": "match confidence",
    "economy_score": "text: economy",
    "condition_score": "text: condition",
    "comfort_score": "text: comfort",
    "maintenance_score": "text: maintenance",
    "family_score": "text: family",
    "sportiness_score": "text: sportiness",
    "tech_score": "text: tech",
    "appearance_score": "text: appearance",
    "safety_score": "text: safety",
    "reliability_score": "text: reliability",
}


def _fmt_axis(v) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except Exception:
        return str(v)
    if abs(x) >= 1000:
        return f"{x / 1000:.1f}k".replace(".0k", "k")
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.2f}"


def _profile_dataframe(
    df,
    *,
    pool_file: str,
    display_fields: list[str] | None = None,
    sample_size: int = 30,
) -> dict:
    """Step-1 style column profile + random sample rows (shared by raw / enhanced)."""
    import pandas as pd
    import numpy as np

    n = len(df)
    if display_fields is None:
        display_fields = [c for c in df.columns if c != "entity_id"]
    display_fields = [c for c in display_fields if c in df.columns]

    numeric_cols = []
    categorical_cols = []
    columns = []
    forced_cat = {"model", "transmission", "fuelType", "matching_status", "text_source"}
    forced_meta = {
        "source_row",
        "entity_id",
        "listing_id",
        "row_id",
        "matched_text_id",
        "anonymous_text_id",
    }

    for c in display_fields:
        label = _FIELD_LABELS.get(c)
        if label is None and c.endswith("_score"):
            label = f"text: {c.replace('_score', '')}"
        if c in ("matched_text_id", "anonymous_text_id"):
            kind = "meta"
            group = "matched_text"
            label = label or "text_id"
        elif c in forced_meta:
            kind = "meta"
            group = "metadata" if c != "entity_id" else "structured"
        elif c.endswith("_score"):
            kind = "numeric"
            numeric_cols.append(c)
            group = "text_enhanced"
        elif c in forced_cat:
            kind = "categorical"
            categorical_cols.append(c)
            group = (
                "matched_text"
                if c == "matching_status"
                else "structured"
            )
        elif pd.api.types.is_numeric_dtype(df[c]):
            kind = "numeric"
            numeric_cols.append(c)
            group = "structured"
        else:
            kind = "categorical"
            categorical_cols.append(c)
            group = "structured"
        columns.append(
            {
                "name": c,
                "kind": kind,
                "label": label or c,
                "narrow": c
                in (
                    "source_row",
                    "entity_id",
                    "missing_text",
                    "matched_text_id",
                    "anonymous_text_id",
                ),
                "show_distribution": kind in ("numeric", "categorical"),
                "group": group,
            }
        )

    numeric_stats = {}
    for c in numeric_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        vals = s.dropna().astype(float)
        numeric_stats[c] = {
            "missing_rate": float(s.isna().mean()) if n else 0.0,
            "min": _num(s.min()),
            "max": _num(s.max()),
            "mean": _num(s.mean()),
            "median": _num(s.median()),
            "min_label": _fmt_axis(s.min()),
            "max_label": _fmt_axis(s.max()),
            "hist": _hist(vals.tolist(), bins=16),
        }

    categorical_stats = {}
    for c in categorical_cols:
        series = df[c].astype(str).replace({"nan": "(missing)", "None": "(missing)"})
        vc = series.value_counts()
        top_n = 2 if len(vc) > 3 else min(3, len(vc))
        top = vc.head(top_n)
        shown = int(top.sum())
        other_n = int(n - shown)
        top_values = []
        for k, v in top.items():
            top_values.append(
                {
                    "value": str(k),
                    "count": int(v),
                    "pct": round(100.0 * int(v) / n, 1) if n else 0.0,
                }
            )
        if other_n > 0:
            top_values.append(
                {
                    "value": f"Other ({other_n})",
                    "count": other_n,
                    "pct": round(100.0 * other_n / n, 1) if n else 0.0,
                    "is_other": True,
                }
            )
        categorical_stats[c] = {
            "missing_rate": float(df[c].isna().mean()) if n else 0.0,
            "n_unique": int(vc.shape[0]),
            "top_values": top_values,
        }

    k = min(sample_size, n)
    sample_df = df.sample(n=k, random_state=None) if k else df.head(0)
    sample = (
        sample_df[display_fields].replace({np.nan: None}).to_dict(orient="records")
    )
    return {
        "pool_file": pool_file,
        "entity_count": n,
        "field_count": len(display_fields),
        "fields": list(display_fields),
        "columns": columns,
        "numeric_fields": numeric_cols,
        "categorical_fields": categorical_cols,
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "sample_rows": sample,
        "sample_size": len(sample),
    }


def _build_raw_overview(path: Path) -> dict:
    import pandas as pd

    df = pd.read_csv(path)
    # Keep Step-1 column order (exclude entity_id from viz columns, same as before)
    display_fields = [c for c in df.columns if c != "entity_id"]
    return _profile_dataframe(df, pool_file=path.name, display_fields=display_fields)


def _enhanced_pool_preview_fields(df, catalog: dict | None = None) -> list[str]:
    """
    Step 6 dataset preview = enhanced entity pool attributes only:
      Core + catalog structured extras + matched text id + text-derived scores.
    Do NOT dump raw-dataset categorical identity (model / fuelType / transmission).
    Do NOT include matching_status / description_text / diagnostic metadata columns.
    """
    cat = catalog or {}
    car_core = ["year", "price", "mileage", "tax"]
    car_extra = ["mpg", "engineSize"]
    core = list(
        cat.get("core_fixed_attributes")
        or cat.get("core_attrs")
        or cat.get("core_attributes")
        or []
    )
    if not core:
        core = [c for c in car_core if c in df.columns]
    struct_extra = list(cat.get("structured_extra_attributes") or [])
    if not struct_extra:
        struct_extra = [c for c in car_extra if c in df.columns]
    # Prefer matched_text_id; fall back to anonymous_text_id (one id column only)
    text_id_col = None
    for c in ("matched_text_id", "anonymous_text_id"):
        if c in df.columns:
            text_id_col = c
            break
    cand = list(cat.get("candidate_text_attributes") or [])
    scores_in_df = [
        c
        for c in df.columns
        if c.endswith("_score") and c not in ("tfidf_score",)
    ]
    preferred = [
        "economy_score",
        "condition_score",
        "comfort_score",
        "maintenance_score",
        "family_score",
        "sportiness_score",
        "tech_score",
        "appearance_score",
        "safety_score",
        "reliability_score",
    ]
    if cand:
        ordered_scores = [c for c in cand if c in scores_in_df] + [
            c for c in scores_in_df if c not in cand
        ]
    else:
        ordered_scores = [c for c in preferred if c in scores_in_df] + [
            c for c in scores_in_df if c not in preferred
        ]

    fields = ["entity_id"]
    fields.extend([c for c in core if c in df.columns])
    for c in struct_extra:
        if c in df.columns and c not in fields:
            fields.append(c)
    if text_id_col and text_id_col not in fields:
        fields.append(text_id_col)
    fields.extend([c for c in ordered_scores if c not in fields])

    seen = set()
    out = []
    for c in fields:
        if c in seen or c not in df.columns:
            continue
        seen.add(c)
        out.append(c)
    return out


def _build_enhanced_overview(
    path: Path,
    catalog_path: Path | None,
    *,
    dataset_id: str | None = None,
    enrich_meta: dict | None = None,
    matching_run_dir: Path | None = None,
    enhanced_run_id: str | None = None,
    source: str | None = None,
) -> dict:
    import pandas as pd
    import numpy as np

    qr = _quality_reports()
    meta = enrich_meta or {}
    df = pd.read_csv(path)
    n = len(df)
    score_cols = [c for c in df.columns if c.endswith("_score") and c != "tfidf_score"]

    if "missing_text" in df.columns:
        matched_mask = ~df["missing_text"].fillna(True).astype(bool)
    elif "description_text" in df.columns:
        matched_mask = df["description_text"].notna() & df["description_text"].astype(
            str
        ).str.strip().ne("")
    else:
        matched_mask = pd.Series([False] * n)

    # Prefer adjusted_confidence column when present on pool; else matching_confidence
    conf = None
    conf_col = None
    for c in ("adjusted_confidence", "matching_confidence", "confidence"):
        if c in df.columns:
            conf_col = c
            break
    if conf_col:
        s = pd.to_numeric(df.loc[matched_mask, conf_col], errors="coerce")
        conf = {
            "mean": _num(s.mean()),
            "median": _num(s.median()),
            "hist": _hist(s.dropna().astype(float).tolist(), bins=10),
            "field": conf_col,
        }

    score_summary = {}
    attribute_catalog = []
    for c in score_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        base = c.replace("_score", "")
        conf_c = f"{base}_confidence"
        evid_c = f"{base}_evidence"
        conf_s = (
            pd.to_numeric(df[conf_c], errors="coerce")
            if conf_c in df.columns
            else pd.Series([np.nan] * n)
        )
        obs = s.notna()
        cov = float(obs.mean()) if n else 0.0
        avg_c = _num(conf_s[obs].mean()) if int(obs.sum()) else None
        low_count = int((obs & conf_s.notna() & (conf_s < 0.55)).sum())
        examples = []
        if evid_c in df.columns:
            cand = df.loc[obs & df[evid_c].notna()].head(3)
            for _, row in cand.iterrows():
                examples.append(
                    {
                        "entity_id": int(row["entity_id"])
                        if "entity_id" in row and pd.notna(row["entity_id"])
                        else None,
                        "score": _num(row[c]),
                        "confidence": _num(row[conf_c]) if conf_c in row else None,
                        "evidence": str(row[evid_c]) if pd.notna(row[evid_c]) else "",
                        "source": "text_enhanced",
                    }
                )
        score_summary[c] = {
            "coverage": cov,
            "mean": _num(s.mean()),
            "median": _num(s.median()),
            "std": _num(s.std()),
            "avg_confidence": avg_c,
            "low_confidence_count": low_count,
            "evidence_examples": examples,
        }
        recommended = bool(cov >= 0.2 and (avg_c or 0) >= 0.7)
        attribute_catalog.append(
            {
                "attribute": c,
                "source": "text_enhanced",
                "coverage": cov,
                "avg_confidence": avg_c,
                "low_confidence_count": low_count,
                "evidence_examples": examples,
                "recommended_for_query_config": recommended,
                "recommendation_reason": qr.recommendation_reason(
                    "text_enhanced", cov, float(avg_c or 0), recommended
                ),
            }
        )

    # Prefer extraction-report catalog (focus/background) when available
    try:
        text_run_id = meta.get("text_run_id")
        text_ds = dataset_id or "ukaudi"
        text_runs = []
        if text_run_id:
            text_runs = [{"run_id": text_run_id}]
        text_runs += rr.list_runs(
            dataset_id=text_ds, run_type=rr.RUN_TYPE_TEXT, status=rr.STATUS_COMPLETED
        )[:3]
        seen = set()
        for tr in text_runs:
            rid = tr.get("run_id")
            if not rid or rid in seen:
                continue
            seen.add(rid)
            trd = rr.find_run(rid, dataset_id=text_ds, run_type=rr.RUN_TYPE_TEXT)
            if trd is None:
                continue
            erp = trd / "text_attribute_extraction_report.json"
            gmp = trd / "generation_meta.json"
            if not erp.is_file():
                continue
            er = json.loads(erp.read_text(encoding="utf-8"))
            gm = (
                json.loads(gmp.read_text(encoding="utf-8"))
                if gmp.is_file()
                else {}
            )
            cat = qr.build_attribute_catalog_from_extraction(er, generation_meta=gm)
            if cat:
                by_attr = {r["attribute"]: r for r in cat}
                for row in attribute_catalog:
                    src = by_attr.get(row["attribute"]) or by_attr.get(
                        row["attribute"].replace("_score", "")
                    )
                    if src:
                        row["source"] = src.get("source") or row["source"]
                        row["recommended_for_query_config"] = src.get(
                            "recommended_for_query_config",
                            row["recommended_for_query_config"],
                        )
                        if src.get("evidence_examples"):
                            row["evidence_examples"] = src["evidence_examples"]
                        row["recommendation_reason"] = src.get(
                            "recommendation_reason"
                        ) or qr.recommendation_reason(
                            row["source"],
                            float(row.get("coverage") or 0),
                            float(row.get("avg_confidence") or 0),
                            bool(row.get("recommended_for_query_config")),
                        )
                break
    except Exception:
        pass

    # Recompute recommendation from pool coverage (includes unmatched in denominator)
    for row in attribute_catalog:
        src = row.get("source") or "text_enhanced"
        cov = float(row.get("coverage") or 0)
        avg_c = float(row.get("avg_confidence") or 0)
        if src == "focus":
            rec = bool(cov >= 0.2 and avg_c >= 0.7)
        elif src == "background":
            rec = bool(cov >= 0.25 and avg_c >= 0.75)
        else:
            rec = bool(cov >= 0.2 and avg_c >= 0.7)
        row["recommended_for_query_config"] = rec
        row["recommendation_reason"] = qr.recommendation_reason(src, cov, avg_c, rec)

    catalog = None
    if catalog_path and catalog_path.is_file():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    readiness = qr.build_enhanced_readiness_report(
        path,
        matching_run_dir=matching_run_dir,
        enrich_meta={**meta, "enhanced_pool_id": enhanced_run_id or meta.get("enhanced_pool_id")},
        catalog_rows=attribute_catalog,
    )

    # Prefer one matched + one unmatched entity in details
    detail_idxs = []
    matched_idxs = list(df.index[matched_mask])
    unmatched_idxs = list(df.index[~matched_mask])
    if matched_idxs:
        detail_idxs.append(matched_idxs[0])
    if unmatched_idxs:
        detail_idxs.append(unmatched_idxs[0])
    for i in range(n):
        if len(detail_idxs) >= 3:
            break
        if i not in detail_idxs:
            detail_idxs.append(i)

    entity_details = []
    for i in detail_idxs:
        row = df.iloc[i]
        is_matched = bool(matched_mask.iloc[i]) if i < len(matched_mask) else False
        text_attrs = []
        for c in score_cols:
            if pd.isna(row.get(c)):
                continue
            base = c.replace("_score", "")
            conf_c = f"{base}_confidence"
            evid_c = f"{base}_evidence"
            text_attrs.append(
                {
                    "attribute": c,
                    "score": _num(row[c]),
                    "confidence": _num(row[conf_c]) if conf_c in df.columns else None,
                    "evidence": str(row[evid_c])
                    if evid_c in df.columns and pd.notna(row.get(evid_c))
                    else "",
                    "source": next(
                        (a["source"] for a in attribute_catalog if a["attribute"] == c),
                        "text_enhanced",
                    ),
                }
            )
        matched_text = ""
        if is_matched:
            matched_text = str(
                row["description_text"]
                if "description_text" in df.columns and pd.notna(row.get("description_text"))
                else row["matched_text"]
                if "matched_text" in df.columns and pd.notna(row.get("matched_text"))
                else ""
            )[:400]
        entity_details.append(
            {
                "entity_id": int(row["entity_id"]) if "entity_id" in df.columns else int(i),
                "matching_status": "matched" if is_matched else "unmatched",
                "structured_fields": {
                    k: (
                        None
                        if pd.isna(row[k])
                        else (row[k].item() if hasattr(row[k], "item") else row[k])
                    )
                    for k in [
                        "model",
                        "year",
                        "price",
                        "mileage",
                        "tax",
                        "fuelType",
                        "transmission",
                    ]
                    if k in df.columns
                },
                "matched_text_id": (
                    str(row["matched_text_id"])
                    if "matched_text_id" in df.columns and pd.notna(row.get("matched_text_id"))
                    else str(row["anonymous_text_id"])
                    if "anonymous_text_id" in df.columns
                    and pd.notna(row.get("anonymous_text_id"))
                    else None
                ),
                "matched_text": matched_text,
                "matching_confidence": _num(row[conf_col])
                if conf_col and conf_col in df.columns
                else None,
                "matching_reason": str(row["matching_reason"])
                if "matching_reason" in df.columns and pd.notna(row.get("matching_reason"))
                else None,
                "risk_flags": str(row["risk_flags"])
                if "risk_flags" in df.columns and pd.notna(row.get("risk_flags"))
                else None,
                "reason_source": readiness.get("reason_source") or "heuristic",
                "text_enhanced_attributes": text_attrs[:8],
                "missing_text_note": (
                    None
                    if is_matched
                    else (
                        "This entity is preserved in the enhanced pool, but text-enhanced "
                        "attributes are missing because no reliable text match was attached."
                    )
                ),
            }
        )

    # Step-1 / Kaggle-style dataset preview of the enhanced pool table
    preview_df = df.copy()
    preview_df["matching_status"] = np.where(matched_mask, "matched", "unmatched")
    preview_fields = _enhanced_pool_preview_fields(preview_df, catalog=catalog)
    pool_preview = _profile_dataframe(
        preview_df,
        pool_file=path.name,
        display_fields=preview_fields,
        sample_size=30,
    )
    pool_preview["note"] = (
        "Enhanced entity table preview: core / structured extras, matched text id, "
        "and text-derived scores. Missing-text rows keep structured values; text id and "
        "scores are empty. Horizontal scroll when columns overflow."
    )
    # Enrich sample rows for Row Inspector (fields not shown as table columns)
    inspector_extras = [
        c
        for c in (
            "description_text",
            "matched_text",
            "matching_confidence",
            "adjusted_confidence",
            "missing_text",
            "matching_status",
            "anonymous_text_id",
            "matched_text_id",
        )
        if c in preview_df.columns
    ]
    if inspector_extras and pool_preview.get("sample_rows"):
        by_eid = {}
        if "entity_id" in preview_df.columns:
            for _, r in preview_df.iterrows():
                by_eid[str(r["entity_id"])] = r
        for rec in pool_preview["sample_rows"]:
            src = by_eid.get(str(rec.get("entity_id")))
            if src is None:
                continue
            for c in inspector_extras:
                if c in rec and rec.get(c) is not None:
                    continue
                val = src.get(c)
                if val is None or (isinstance(val, float) and val != val):
                    rec[c] = None
                else:
                    try:
                        rec[c] = val.item() if hasattr(val, "item") else val
                    except Exception:
                        rec[c] = val if pd.notna(val) else None

    # Full column dictionary for Step 6 Catalog (structured + matched text + text + meta)
    text_by_attr = {r["attribute"]: r for r in attribute_catalog}
    core_set = set(
        (catalog or {}).get("core_fixed_attributes")
        or (catalog or {}).get("core_attrs")
        or (catalog or {}).get("core_attributes")
        or ["year", "price", "mileage", "tax"]
    )
    column_catalog = []
    for col in pool_preview.get("columns") or []:
        name = col.get("name")
        group = col.get("group") or "structured"
        if group == "text_enhanced":
            src = text_by_attr.get(name) or {}
            column_catalog.append(
                {
                    "column": name,
                    "column_type": "text-derived",
                    "source": src.get("source") or "focus",
                    "coverage": src.get("coverage"),
                    "avg_confidence": src.get("avg_confidence"),
                    "recommended_for_query_config": bool(
                        src.get("recommended_for_query_config")
                    ),
                    "recommendation_reason": src.get("recommendation_reason")
                    or "text-derived attribute",
                }
            )
        elif group == "matched_text":
            cov = float(matched_mask.mean()) if n else 0.0
            column_catalog.append(
                {
                    "column": name,
                    "column_type": "matched text",
                    "source": "matching",
                    "coverage": cov if name != "matching_status" else 1.0,
                    "avg_confidence": None,
                    "recommended_for_query_config": False,
                    "recommendation_reason": "text / matching field, not a utility attribute",
                }
            )
        elif group == "metadata":
            column_catalog.append(
                {
                    "column": name,
                    "column_type": "metadata",
                    "source": "system",
                    "coverage": 1.0,
                    "avg_confidence": None,
                    "recommended_for_query_config": False,
                    "recommendation_reason": "diagnostic / lineage metadata",
                }
            )
        else:
            is_core = name in core_set
            series = df[name] if name in df.columns else None
            cov = float(series.notna().mean()) if series is not None and n else 1.0
            column_catalog.append(
                {
                    "column": name,
                    "column_type": "core structured" if is_core else "structured extra",
                    "source": "structured",
                    "coverage": cov,
                    "avg_confidence": None,
                    "recommended_for_query_config": True
                    if name != "entity_id"
                    else False,
                    "recommendation_reason": (
                        "identifier"
                        if name == "entity_id"
                        else "core preference attribute"
                        if is_core
                        else "structured supplement candidate"
                    ),
                }
            )

    return {
        "pool_file": path.name,
        "enhanced_run_id": enhanced_run_id,
        "matching_run_id": meta.get("matching_run_id") or readiness.get("matching_run_id"),
        "source": source or "enhanced_run",
        "entity_count": n,
        "pool_size": n,
        "field_count": len(df.columns),
        "text_score_fields": score_cols,
        "structured_column_count": sum(
            1
            for c in (pool_preview.get("columns") or [])
            if c.get("group") == "structured"
        ),
        "text_derived_column_count": len(score_cols),
        # Primary metric (do not use ambiguous text_coverage in UI)
        "reliable_matched_entities": readiness.get("reliable_matched_entities"),
        "unmatched_or_missing_text_entities": readiness.get(
            "unmatched_or_missing_text_entities"
        ),
        "reliable_matched_text_coverage": readiness.get("reliable_matched_text_coverage"),
        # Legacy alias kept for old clients / Technical Details only
        "text_coverage": readiness.get("reliable_matched_text_coverage"),
        "legacy_raw_attachment_rate": None,
        "matching_confidence": conf,
        "score_summary": score_summary,
        "attribute_catalog": attribute_catalog,
        "column_catalog": column_catalog,
        "entity_details": entity_details,
        "readiness": readiness,
        "reason_source": readiness.get("reason_source") or "heuristic",
        "selection_mode": readiness.get("selection_mode"),
        "catalog_file": catalog_path.name if catalog_path else None,
        "catalog_core": (catalog or {}).get("core_attrs")
        or (catalog or {}).get("core_attributes"),
        "pool_preview": pool_preview,
        "sample_rows": pool_preview.get("sample_rows") or [],
        "lineage": {
            "core4_config_id": meta.get("core4_config_id"),
            "text_run_id": meta.get("text_run_id"),
            "deid_shuffle_run_id": meta.get("deid_shuffle_run_id"),
            "matching_run_id": meta.get("matching_run_id"),
            "enhanced_pool_id": enhanced_run_id or meta.get("enhanced_pool_id"),
        },
        "enrich_meta": meta,
    }


def _num(x):
    try:
        if x is None or (isinstance(x, float) and (x != x)):
            return None
        return float(x)
    except Exception:
        return None


def _hist(values: list[float], bins: int = 12) -> list[dict]:
    if not values:
        return []
    import numpy as np

    counts, edges = np.histogram(values, bins=bins)
    out = []
    for i, c in enumerate(counts):
        out.append(
            {
                "bin_start": float(edges[i]),
                "bin_end": float(edges[i + 1]),
                "count": int(c),
            }
        )
    return out


# ── Training model runs (Inference selects completed runs) ──────────────────


@app.get("/training/runs")
def training_runs_list():
    from structure import training_run_registry as trr

    status = request.args.get("status")
    runs = trr.list_runs(status=status)
    return jsonify(
        {
            "ok": True,
            "runs": [trr.public_row(m) for m in runs],
            "count": len(runs),
        }
    )


@app.get("/training/runs/<model_run_id>")
def training_run_get(model_run_id: str):
    from structure import training_run_registry as trr

    meta = trr.get_run(model_run_id)
    if not meta:
        return _json_error(f"model run not found: {model_run_id}", 404)
    return jsonify({"ok": True, **trr.public_row(meta)})


@app.post("/training/runs")
def training_run_create():
    from structure import training_run_registry as trr

    body = request.get_json(silent=True) or {}
    try:
        # Auto-export algorithm_input for new attribute / pool combos before
        # the websocket trainer tries to load config.json by config_id alone.
        if not body.get("use_legacy_car") and body.get("config_id") != "car":
            from structure.dataset_catalog import resolve_from_ui_params

            resolve_params = {
                "brand_id": body.get("brand_id") or "audi",
                "sample_n": body.get("sample_n"),
                "seed": body.get("seed"),
                "extra_attrs": body.get("selected_supplement_attributes")
                or body.get("extra_attrs")
                or [],
                "core_attrs": body.get("selected_core_attributes")
                or body.get("core_attrs")
                or None,
                "pool_mode": body.get("pool_mode")
                or body.get("candidate_pool_strategy")
                or "near_skyline",
                "pool_target": body.get("pool_target"),
                "pool_multiplier": body.get("pool_multiplier"),
                "enhanced_pool_id": body.get("enhanced_pool_id"),
                "dataset_id": body.get("dataset_id") or "ukaudi",
                "filter_attrs": body.get("filter_attrs") or [],
                "filter_values": body.get("filter_values") or {},
                "attribute_recommendation": body.get("attribute_recommendation"),
            }
            if resolve_params.get("brand_id") and (
                resolve_params.get("sample_n") is not None
                or resolve_params.get("extra_attrs")
                or resolve_params.get("core_attrs")
            ):
                cfg = resolve_from_ui_params(resolve_params)
                if cfg.get("config_id"):
                    body["config_id"] = cfg["config_id"]
                    body["algorithm_input_path"] = (
                        body.get("algorithm_input_path")
                        or f"algorithm_input/{cfg['config_id']}"
                    )
                    body["attributes"] = list(
                        body.get("attributes") or cfg.get("attributes") or []
                    )
        meta = trr.create_run(body)
    except FileExistsError as e:
        return _json_error(str(e), 409)
    except Exception as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, **meta}), 201


@app.patch("/training/runs/<model_run_id>")
def training_run_patch(model_run_id: str):
    from structure import training_run_registry as trr

    if not trr.read_meta(model_run_id):
        return _json_error(f"model run not found: {model_run_id}", 404)
    body = request.get_json(silent=True) or {}
    status = body.pop("status", None)
    try:
        if status:
            meta = trr.set_status(model_run_id, status, **body)
        else:
            meta = trr.update_meta(model_run_id, **body)
    except Exception as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, **meta})


@app.post("/comparison/experiments")
def comparison_create():
    from structure import comparison_experiment as ce

    body = request.get_json(silent=True) or {}
    try:
        meta = ce.prepare_experiment(
            str(body.get("aa_model_run_id") or ""),
            str(body.get("ea_model_run_id") or ""),
            body.get("hidden_utility"),
            body.get("order"),
        )
        meta = ce.start_first(meta["experiment_id"])
    except RuntimeError as e:
        return _json_error(str(e), 409)
    except Exception as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, **meta}), 201


@app.get("/comparison/experiments/<experiment_id>")
def comparison_get(experiment_id: str):
    from structure import comparison_experiment as ce

    meta = ce.read_meta(experiment_id)
    if not meta:
        return _json_error("experiment not found", 404)
    return jsonify({"ok": True, **meta})


@app.get("/comparison/experiments/<experiment_id>/arms/<algorithm>")
def comparison_arm(experiment_id: str, algorithm: str):
    from structure import comparison_experiment as ce

    if algorithm.upper() not in ("AA", "EA"):
        return _json_error("algorithm must be AA or EA", 400)
    payload = ce.read_arm(experiment_id, algorithm)
    if not payload:
        return _json_error("arm trace is not ready", 404)
    return jsonify({"ok": True, **payload})


@app.post("/comparison/experiments/<experiment_id>/continue")
def comparison_continue(experiment_id: str):
    from structure import comparison_experiment as ce

    try:
        meta = ce.start_next(experiment_id)
    except RuntimeError as e:
        return _json_error(str(e), 409)
    except FileNotFoundError:
        return _json_error("experiment not found", 404)
    except Exception as e:
        return _json_error(str(e), 400)
    return jsonify({"ok": True, **meta})


def start_preprocess_api(port: int = HTTP_PORT) -> None:
    pt.load_persisted_tasks()
    rr.ensure_dataset_dirs("ukaudi")
    try:
        from structure import training_run_registry as trr

        trr.training_runs_root()
    except Exception:
        pass
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = PROFILE_DIR / "ukaudi.json"
    if not profile_path.is_file():
        profile_path.write_text(
            json.dumps(_default_ukaudi_profile(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _run():
        # threaded=True so poll + long workers don't block each other on Flask side
        app.run(host="127.0.0.1", port=port, threaded=True, use_reloader=False)

    th = threading.Thread(target=_run, name="preprocess-api", daemon=True)
    th.start()
    print(f"Preprocess API started at http://127.0.0.1:{port}/preprocess/health")
