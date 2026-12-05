"""Background runners for Prepare Data tasks."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_WSL_FAIL_CODES = {-1, 0xFFFFFFFF, 4294967295}

import pandas as pd

from structure import data_lineage as dl
from structure import matching_profile_service as mps
from structure import preprocess_tasks as pt
from structure import run_registry as rr

_PY = sys.executable
_NEWINPUT = pt.newinput_dir()

_RE_LEFT_COUNT = re.compile(r"matching left_ids count[=:\s]+(\d+)", re.I)
_RE_LEFT_DONE = re.compile(r"Completed processing for left_id:\s*(\d+)", re.I)
_RE_LLM_TEXT_PROG = re.compile(
    r"LLM text progress:\s*(\d+)\s*/\s*(\d+)", re.I
)
_RE_LLM_TEXT_ETA = re.compile(r"eta_min=([0-9.]+)", re.I)


def _run_cmd(
    task_id: str,
    args: list[str],
    cwd: Path | None = None,
    run_path: Path | None = None,
) -> int:
    # Keep full argv in logs only; UI message uses a short label.
    arg0 = Path(args[0]).name.lower() if args else ""
    if arg0 in {"wsl", "wsl.exe"}:
        script_name = "wsl"
    elif len(args) > 1:
        script_name = Path(args[1]).name
    else:
        script_name = arg0 or "cmd"
    pt.append_log(task_id, f"starting {script_name}", set_message=True)
    pt.append_log(task_id, " ".join(args), set_message=False)
    if run_path is not None:
        rr.append_log(run_path, f"starting {script_name}")
        rr.append_log(run_path, " ".join(args))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if arg0 in {"wsl", "wsl.exe"}:
        env["WSL_UTF8"] = "1"
    proc = subprocess.Popen(
        args,
        cwd=str(cwd or _NEWINPUT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    pt.register_proc(task_id, proc)
    assert proc.stdout is not None
    completed_lefts: set[int] = set()
    try:
        for line in proc.stdout:
            if pt.is_cancelled(task_id):
                try:
                    proc.kill()
                except Exception:
                    pass
                raise RuntimeError("cancelled by user")
            line = line.rstrip()
            if line:
                pt.append_log(task_id, line)
                if run_path is not None:
                    rr.append_log(run_path, line)
                # Step 3 LLM text: "LLM text progress: 25 / 7468 (... eta_min=12.3)"
                m_text = _RE_LLM_TEXT_PROG.search(line)
                if m_text:
                    cur_n = int(m_text.group(1))
                    tot_n = int(m_text.group(2))
                    eta_m = _RE_LLM_TEXT_ETA.search(line)
                    eta_txt = ""
                    if eta_m:
                        try:
                            eta_val = float(eta_m.group(1))
                            eta_txt = (
                                f", ETA ~ {max(1, int(round(eta_val)))} min"
                                if eta_val >= 0.5
                                else ", finishing soon"
                            )
                        except Exception:
                            eta_txt = ""
                    pt.update_progress(
                        task_id,
                        current=cur_n,
                        total=tot_n,
                        stage="text_generation",
                    )
                    # Avoid append_log spam from update_progress(message=...)
                    pt.patch_task_fields(
                        task_id,
                        message=f"Generated {cur_n}/{tot_n} texts{eta_txt}",
                    )
                    continue
                # GLEAM: "matching left_ids count=218" (keep batch_size as progress.total)
                if _RE_LEFT_COUNT.search(line):
                    pt.update_progress(
                        task_id,
                        current=len(completed_lefts),
                        stage="llm_matching",
                    )
                # GLEAM: "Completed processing for left_id: 42"
                m_done = _RE_LEFT_DONE.search(line)
                if m_done:
                    completed_lefts.add(int(m_done.group(1)))
                    pt.update_progress(
                        task_id,
                        current=len(completed_lefts),
                        stage="llm_matching",
                    )
                    continue
                # Heuristic progress: "4620 / 7428" style
                if "/" in line:
                    parts = line.replace(",", " ").split()
                    for i, tok in enumerate(parts):
                        if (
                            tok.isdigit()
                            and i + 2 < len(parts)
                            and parts[i + 1] == "/"
                            and parts[i + 2].isdigit()
                        ):
                            pt.update_progress(
                                task_id,
                                current=int(tok),
                                total=int(parts[i + 2]),
                            )
                            break
        code = proc.wait()
        if pt.is_cancelled(task_id):
            raise RuntimeError("cancelled by user")
        return code
    finally:
        pt.unregister_proc(task_id)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return _NEWINPUT / path


def _win_to_wsl_path(path: Path) -> str:
    """Convert a Windows path to a WSL /mnt/<drive>/... path."""
    resolved = path.resolve()
    s = str(resolved)
    # D:\foo\bar -> /mnt/d/foo/bar
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return s.replace("\\", "/")


def _wsl_executable() -> str:
    """Prefer System32 wsl.exe; the WindowsApps stub can return E_UNEXPECTED."""
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsl.exe"
    if system32.is_file():
        return str(system32)
    found = shutil.which("wsl")
    return found or "wsl"


def _wsl_env() -> dict[str, str]:
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _ensure_wsl_ready(task_id: str | None = None) -> None:
    """Wake Ubuntu. A Stopped distro often fails the first launch with E_UNEXPECTED."""
    wsl = _wsl_executable()
    last = "WSL Ubuntu failed to start"
    for attempt in range(1, 4):
        try:
            proc = subprocess.run(
                [wsl, "-d", "Ubuntu", "-e", "true"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_wsl_env(),
                timeout=90,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            last = str(exc)
            proc = None
        if proc is not None and proc.returncode == 0:
            if task_id:
                pt.append_log(
                    task_id,
                    f"WSL Ubuntu ready (attempt {attempt})",
                    set_message=False,
                )
            return
        out = ""
        if proc is not None:
            out = ((proc.stdout or "") + (proc.stderr or "")).replace("\x00", "").strip()
            last = f"code={proc.returncode} {out[:240]}"
        if task_id:
            pt.append_log(
                task_id,
                f"WSL wake attempt {attempt} failed: {last}",
                set_message=False,
            )
        time.sleep(2 * attempt)
    raise RuntimeError(f"WSL Ubuntu failed to start: {last}")


def _run_gleam_matching_wsl(
    task_id: str,
    *,
    pilot_dir: Path,
    topk: int,
    max_workers: int = 3,
    run_path: Path | None = None,
    left_ids_file: Path | None = None,
    min_candidates: int = 0,
) -> int:
    """
    Run LLM matching inside WSL gleam conda env (same as manual _run_closed_n1000_wsl.sh).
    Prepare step stays on Windows; only the GLEAM matcher crosses to WSL.
    """
    extra = [str(int(max_workers)), str(int(topk))]
    if left_ids_file is None and min_candidates > 0:
        left_ids_file = pilot_dir / "matchable_left_ids.json"
    if left_ids_file is not None:
        extra.append(_rel_or_wsl(left_ids_file))
    if min_candidates > 0:
        extra.append(str(int(min_candidates)))
    return _run_wsl_script(
        task_id, "_run_closed_n1000_wsl.sh", pilot_dir, extra, run_path=run_path
    )


def _rel_or_wsl(path: Path) -> str:
    try:
        return path.resolve().relative_to(_NEWINPUT.resolve()).as_posix()
    except ValueError:
        return _win_to_wsl_path(path)


def _run_wsl_script(
    task_id: str,
    script_name: str,
    pilot_dir: Path,
    extra_args: list[str],
    *,
    run_path: Path | None = None,
) -> int:
    script = _NEWINPUT / script_name
    if not script.is_file():
        raise FileNotFoundError(str(script))
    wsl_script = _win_to_wsl_path(script)
    tmp = f"/tmp/{Path(script_name).stem}_{task_id}.sh"
    quoted = " ".join(f"'{a}'" for a in [_rel_or_wsl(pilot_dir), *extra_args])
    # bash -lc so non-interactive WSL still gets a login-ish shell; strip CRLF on the script
    inner = f"tr -d '\\r' < '{wsl_script}' > {tmp} && bash {tmp} {quoted}; rc=$?; rm -f {tmp}; exit $rc"
    args = [_wsl_executable(), "-d", "Ubuntu", "-e", "bash", "-lc", inner]
    _ensure_wsl_ready(task_id)
    code = _run_cmd(task_id, args, cwd=_NEWINPUT, run_path=run_path)
    if code in _WSL_FAIL_CODES:
        pt.append_log(
            task_id,
            "WSL returned E_UNEXPECTED; retrying after wake",
            set_message=True,
        )
        _ensure_wsl_ready(task_id)
        code = _run_cmd(task_id, args, cwd=_NEWINPUT, run_path=run_path)
    return code


BLOCKING_METHODS = ("gleam_graph", "tfidf", "a3_vehicle")


def _prepare_and_block(
    task_id: str,
    *,
    drd: Path,
    pilot_dir: Path,
    profile_path: Path,
    ctx_path: Path,
    blocking_method: str,
    blocking_k: int,
    walk_len: int,
    run_path: Path | None = None,
) -> None:
    """Schema-driven closed-world prepare on the Step 4 batch, then candidate blocking."""
    prepare = _NEWINPUT / "prepare_closed_batch_schema.py"
    code = _run_cmd(
        task_id,
        [
            _PY,
            str(prepare),
            "--deid-dir",
            str(drd),
            "--profile",
            str(profile_path),
            "--context",
            str(ctx_path),
            "--out-dir",
            str(pilot_dir),
            "--topk",
            str(blocking_k),
            "--blocking",
            blocking_method,
            "--walk-len",
            str(walk_len),
        ],
        run_path=run_path,
    )
    if code != 0:
        raise RuntimeError(f"prepare_closed_batch_schema.py exited with {code}")
    if blocking_method != "gleam_graph":
        return
    meta = json.loads((pilot_dir / "run_meta.json").read_text(encoding="utf-8"))
    pt.update_progress(
        task_id,
        stage="blocking",
        message=f"GLEAM graph blocking (k={meta['neighbor_k']}, walk_len={walk_len}) via WSL",
    )
    code = _run_wsl_script(
        task_id,
        "_run_gleam_blocking_wsl.sh",
        pilot_dir,
        [str(int(meta["neighbor_k"])), str(int(walk_len))],
        run_path=run_path,
    )
    if code != 0:
        raise RuntimeError(f"WSL GLEAM graph blocking exited with {code}")
    code = _run_cmd(
        task_id,
        [_PY, str(prepare), "--finalize", "--out-dir", str(pilot_dir)],
        run_path=run_path,
    )
    if code != 0:
        raise RuntimeError(f"candidate metrics (--finalize) exited with {code}")


def run_text_generation(task_id: str) -> None:
    task = pt.get_task(task_id)
    if not task:
        raise RuntimeError("task missing")
    params = dict(task.get("params") or {})
    dataset_id = task.get("dataset_id") or "ukaudi"
    do_extract = bool(
        params.get("extract_attributes")
        or task.get("kind") == pt.KIND_TEXT_EXTRACT
    )
    version = str(params.get("version") or "v4")
    coverage = float(params.get("coverage") if params.get("coverage") is not None else 0.70)
    seed = int(params.get("seed") if params.get("seed") is not None else 42)
    soft_aspects = (
        params.get("focus_soft_clues")
        or params.get("soft_aspects")
        or params.get("selected_soft_clues")
        or []
    )
    soft_per = params.get("soft_per_text") or params.get("soft_clues_per_text") or "1-4"
    hard_density = params.get("hard_density") or params.get("hard_clue_density") or "medium"
    try:
        focus_ratio = float(
            params.get("focus_ratio") if params.get("focus_ratio") is not None else 0.8
        )
    except Exception:
        focus_ratio = 0.8
    focus_ratio = max(0.0, min(1.0, focus_ratio))
    core4_config_id = params.get("core4_config_id") or "core4_current"

    run_params = {
        "coverage": coverage,
        "seed": seed,
        "hard_density": hard_density,
        "hard_clue_density": hard_density,
        "soft_aspects": soft_aspects,
        "selected_soft_clues": soft_aspects,
        "focus_soft_clues": soft_aspects,
        "soft_per_text": soft_per,
        "soft_clues_per_text": soft_per,
        "focus_ratio": focus_ratio,
        "version": version,
        "executor": str(params.get("executor") or "llm").strip().lower() or "llm",
        "llm_model": params.get("llm_model") or "qwen-plus",
        "prompt_template_version": params.get("prompt_template_version")
        or "v4_field_conditioned_001",
    }
    data_stamp = dl.lineage_stamp(dataset_id)
    resume_run_id = str(params.get("resume_run_id") or "").strip() or None
    meta = None
    rd = None
    if resume_run_id:
        rd = rr.find_run(
            resume_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT
        )
        if rd is not None:
            existing = rr.read_meta(rd) or {}
            stored = dict(existing.get("params") or {})
            # Keep generation settings from the interrupted run.
            for k, v in stored.items():
                if v is not None and k not in ("extract_attributes",):
                    run_params[k] = v
                    params.setdefault(k, v)
            coverage = float(run_params.get("coverage", coverage))
            seed = int(run_params.get("seed", seed))
            soft_aspects = (
                run_params.get("focus_soft_clues")
                or run_params.get("soft_aspects")
                or soft_aspects
            )
            soft_per = run_params.get("soft_per_text") or run_params.get("soft_clues_per_text") or soft_per
            hard_density = (
                run_params.get("hard_density")
                or run_params.get("hard_clue_density")
                or hard_density
            )
            try:
                focus_ratio = float(run_params.get("focus_ratio", focus_ratio))
            except Exception:
                pass
            version = str(run_params.get("version") or version)
            meta = rr.set_status(
                rd,
                rr.STATUS_RUNNING,
                message="resuming from checkpoint",
                generation_status="running",
                extraction_status="pending" if do_extract else "skipped",
                task_id=task_id,
            )
    if meta is None:
        meta = rr.create_run(
            dataset_id=dataset_id,
            run_type=rr.RUN_TYPE_TEXT,
            params=run_params,
            lineage={"core4_config_id": core4_config_id, **data_stamp},
            status=rr.STATUS_RUNNING,
            extra={
                "generation_status": "running",
                "extraction_status": "pending" if do_extract else "skipped",
                "task_id": task_id,
            },
        )
        rd = rr.run_dir(dataset_id, rr.RUN_TYPE_TEXT, meta["run_id"])
    run_id = meta["run_id"]
    pt.patch_task_fields(task_id, run_id=run_id)
    text_pool_path = rd / "text_pool.csv"

    ckpt_info = rr.text_checkpoint_info(rd)
    if ckpt_info.get("resumable"):
        pt.update_progress(
            task_id,
            stage="text_generation",
            current=int(ckpt_info.get("checkpoint_done") or 0),
            total=int(ckpt_info.get("checkpoint_total") or 0),
            message=(
                f"Resuming {run_id}: "
                f"{ckpt_info.get('checkpoint_done')}/"
                f"{ckpt_info.get('checkpoint_total') or '?'} texts checkpointed"
            ),
        )
    else:
        pt.update_progress(
            task_id,
            stage="text_generation",
            current=0,
            total=0,
            message=f"Stage 1: LLM text generation → {run_id}",
        )
    script = _NEWINPUT / "generate_entity_text.py"
    if not script.is_file():
        rr.set_status(rd, rr.STATUS_FAILED, generation_status="failed")
        raise FileNotFoundError(str(script))

    executor = str(params.get("executor") or "llm").strip().lower()
    if executor not in ("llm", "template"):
        executor = "llm"
    llm_model = str(params.get("llm_model") or run_params["llm_model"] or "qwen-plus")
    max_workers = int(params.get("max_workers") or params.get("workers") or 6)
    focus_csv = ",".join(str(a) for a in soft_aspects)
    # Always prefer this dataset's Core-cleaned pool — never silently fall back to ukaudi.
    pool_path = _NEWINPUT / "preprocess_runs" / dataset_id / "core_cleaned_structured_pool.csv"
    if not pool_path.is_file():
        rr.set_status(rd, rr.STATUS_FAILED, generation_status="failed")
        raise FileNotFoundError(
            f"Missing core-cleaned pool for {dataset_id}: {pool_path}. "
            "Run Prepare Data Step 2 (Core cleaning) before text generation."
        )
    try:
        from structure.soft_aspects import build_dataset_context, profile_hash

        dataset_context = build_dataset_context(dataset_id)
    except Exception:
        dataset_context = {
            "dataset_id": dataset_id,
            "label": dataset_id,
            "entity_type": "other",
            "description": "",
            "generation_mode": "generic",
            "is_vehicle": False,
            "columns": [],
        }
    # Aspect profiles from UI (authoritative for generation).
    # On resume, reuse the files already written for this run so remaining
    # entities keep the same prompt context as the checkpointed ones.
    ctx_path = rd / "dataset_context.json"
    profiles_path = rd / "aspect_profiles.json"
    aspect_profiles = (
        params.get("aspect_profiles")
        or params.get("soft_aspect_profiles")
        or []
    )
    if not isinstance(aspect_profiles, list):
        aspect_profiles = []
    ph = str(params.get("profile_hash") or "")
    if resume_run_id and profiles_path.is_file():
        try:
            loaded = json.loads(profiles_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                aspect_profiles = loaded.get("profiles") or loaded.get("aspect_profiles") or aspect_profiles
                ph = str(loaded.get("profile_hash") or ph)
            elif isinstance(loaded, list) and loaded:
                aspect_profiles = loaded
        except Exception:
            pass
    try:
        from structure.soft_aspects import profile_hash as _ph

        if aspect_profiles and not ph:
            ph = _ph(aspect_profiles)
    except Exception:
        pass
    if resume_run_id and ctx_path.is_file():
        try:
            dataset_context = json.loads(ctx_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    dataset_context["aspect_profiles"] = aspect_profiles
    dataset_context["profile_hash"] = ph
    dataset_context["scenario"] = str(
        params.get("scenario") or dataset_context.get("scenario") or ""
    )
    ctx_path.write_text(
        json.dumps(dataset_context, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    profiles_path.write_text(
        json.dumps(
            {"profile_hash": ph, "profiles": aspect_profiles},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    code = _run_cmd(
        task_id,
        [
            _PY,
            str(script),
            "--pool",
            str(pool_path),
            "--prefix",
            str(dataset_id),
            "--version",
            version,
            "--seed",
            str(seed),
            "--coverage",
            str(coverage),
            "--out",
            str(text_pool_path),
            "--focus-aspects",
            focus_csv,
            "--soft-per-text",
            str(soft_per),
            "--focus-ratio",
            str(focus_ratio),
            "--hard-density",
            str(hard_density),
            "--executor",
            executor,
            "--llm-model",
            llm_model,
            "--max-workers",
            str(max_workers),
            "--dataset-context",
            str(ctx_path),
            "--aspect-profiles",
            str(profiles_path),
        ],
        run_path=rd,
    )
    if code != 0:
        rr.set_status(rd, rr.STATUS_FAILED, generation_status="failed")
        raise RuntimeError(f"generate_entity_text.py exited with {code}")

    text_count = None
    try:
        import pandas as pd

        text_count = int(len(pd.read_csv(text_pool_path)))
    except Exception:
        text_count = None

    # Merge distribution from generate_entity_text *_meta.json if present
    dist = {}
    gen_script_meta = text_pool_path.with_name(text_pool_path.stem + "_meta.json")
    if gen_script_meta.is_file():
        try:
            dist = json.loads(gen_script_meta.read_text(encoding="utf-8")).get(
                "actual_sampled_soft_clue_distribution"
            ) or {}
        except Exception:
            dist = {}

    gen_meta = {
        "text_run_id": run_id,
        "display_name": meta.get("display_name"),
        "dataset_id": dataset_id,
        "core4_config_id": core4_config_id,
        **data_stamp,
        "source_structured_pool": "core_cleaned_structured_pool.csv",
        "rule_version": "field_conditioned_v4",
        "executor": executor,
        "coverage": coverage,
        "seed": seed,
        "hard_clue_density": hard_density,
        "selected_soft_clues": soft_aspects,
        "focus_soft_clues": soft_aspects,
        "soft_clues_per_text": soft_per,
        "focus_ratio": focus_ratio,
        "aspect_profiles": aspect_profiles,
        "profile_hash": ph,
        "generation_mode": dataset_context.get("generation_mode"),
        "schema_fingerprint": dataset_context.get("schema_fingerprint"),
        "actual_sampled_soft_clue_distribution": dist,
        "generation_status": "completed",
        "extraction_status": "pending" if do_extract else "skipped",
        "overall_status": "running",
        "llm_model": run_params["llm_model"],
        "prompt_template_version": run_params["prompt_template_version"],
        "text_count": text_count,
        "text_pool": "text_pool.csv",
        "created_at": meta.get("created_at"),
    }
    (rd / "generation_meta.json").write_text(
        json.dumps(gen_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rr.update_meta(
        rd,
        generation_status="completed",
        text_count=text_count,
        artifacts=["text_pool.csv", "generation_meta.json"],
    )

    artifacts = [
        f"preprocess_runs/{dataset_id}/text_runs/{run_id}/text_pool.csv",
        f"preprocess_runs/{dataset_id}/text_runs/{run_id}/generation_meta.json",
    ]

    # P1: generation verification from existing pool (no regenerator)
    try:
        import importlib.util

        qr_path = _NEWINPUT / "quality_reports.py"
        spec = importlib.util.spec_from_file_location("quality_reports", qr_path)
        qr = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(qr)
        vreport = qr.build_generation_verification_report(
            text_pool_path,
            generation_meta=gen_meta,
            text_run_id=run_id,
        )
        qr.write_json(rd / "generation_verification_report.json", vreport)
        artifacts.append(
            f"preprocess_runs/{dataset_id}/text_runs/{run_id}/generation_verification_report.json"
        )
        rr.update_meta(
            rd,
            artifacts=[
                "text_pool.csv",
                "generation_meta.json",
                "generation_verification_report.json",
            ],
        )
    except Exception as e:
        try:
            rr.append_log(rd, f"generation_verification_report failed: {e}")
        except Exception:
            pass

    if do_extract:
        pt.update_progress(
            task_id,
            stage="text_attribute_extraction",
            current=0,
            total=0,
            message="Stage 2: Text attribute extraction",
        )
        rr.update_meta(rd, extraction_status="running")
        extract = _NEWINPUT / "text_side_extract.py"
        if not extract.is_file():
            rr.set_status(
                rd,
                rr.STATUS_PARTIAL,
                generation_status="completed",
                extraction_status="failed",
                overall_status="partial",
            )
            gen_meta["extraction_status"] = "failed"
            gen_meta["overall_status"] = "partial"
            (rd / "generation_meta.json").write_text(
                json.dumps(gen_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            raise FileNotFoundError(str(extract))
        code2 = _run_cmd(
            task_id,
            [
                _PY,
                str(extract),
                "--text",
                str(text_pool_path),
                "--out-dir",
                str(rd),
                "--seed",
                str(seed),
            ],
            run_path=rd,
        )
        if code2 != 0:
            rr.set_status(
                rd,
                rr.STATUS_PARTIAL,
                generation_status="completed",
                extraction_status="failed",
            )
            gen_meta["extraction_status"] = "failed"
            gen_meta["overall_status"] = "partial"
            (rd / "generation_meta.json").write_text(
                json.dumps(gen_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            raise RuntimeError(f"text_side_extract.py exited with {code2}")
        # Prefer fixed names inside run dir
        for name in (
            "text_attribute_matrix_sparse.csv",
            "text_attribute_extraction_report.json",
            "generation_verification_report.json",
        ):
            if (rd / name).is_file():
                artifacts.append(f"preprocess_runs/{dataset_id}/text_runs/{run_id}/{name}")
        gen_meta["extraction_status"] = "completed"
        gen_meta["overall_status"] = "completed"
        gen_meta["executor"] = executor
        (rd / "generation_meta.json").write_text(
            json.dumps(gen_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rr.set_status(
            rd,
            rr.STATUS_COMPLETED,
            generation_status="completed",
            extraction_status="completed",
            artifacts=[
                "text_pool.csv",
                "generation_meta.json",
                "text_attribute_matrix_sparse.csv",
                "text_attribute_extraction_report.json",
                "generation_verification_report.json",
            ],
            message=f"text run completed: {run_id}",
        )
    else:
        gen_meta["overall_status"] = "completed"
        (rd / "generation_meta.json").write_text(
            json.dumps(gen_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rr.set_status(
            rd,
            rr.STATUS_COMPLETED,
            generation_status="completed",
            extraction_status="skipped",
            message=f"text pool ready: {run_id}",
        )

    pt.set_status(
        task_id,
        pt.STATUS_COMPLETED,
        output_dir=str(rd),
        artifacts=artifacts,
    )
    pt.update_progress(
        task_id,
        stage="done",
        message=(
            f"text run ready: {run_id}"
            + (" + sparse attribute matrix" if do_extract else "")
        ),
    )


_MATCHER_REQUIRED_COLS = ("model", "year", "fuelType", "transmission")


def _text_run_score_attrs(trd: Path) -> list[str]:
    """Soft-score columns that belong to this text run (its aspect profile / focus list)."""
    names: list[str] = []
    prof = trd / "aspect_profiles.json"
    if prof.is_file():
        try:
            doc = json.loads(prof.read_text(encoding="utf-8"))
            names = [str(p.get("name")) for p in doc.get("profiles") or [] if p.get("name")]
        except Exception:
            names = []
    if not names:
        gm = trd / "generation_meta.json"
        if gm.is_file():
            try:
                g = json.loads(gm.read_text(encoding="utf-8"))
                names = [str(a) for a in (g.get("focus_soft_clues") or g.get("selected_soft_clues") or [])]
            except Exception:
                names = []
    matrix = trd / "text_attribute_matrix_sparse.csv"
    header: list[str] = []
    if matrix.is_file():
        with matrix.open("r", encoding="utf-8", errors="replace") as f:
            header = f.readline().strip().split(",")
    cols = [f"{n}_score" for n in names if f"{n}_score" in header]
    return cols[:4]


def run_deid_shuffle(task_id: str) -> None:
    task = pt.get_task(task_id)
    if not task:
        raise RuntimeError("task missing")
    params = task.get("params") or {}
    dataset_id = task.get("dataset_id") or "ukaudi"
    batch_size = int(params.get("batch_size") or params.get("n") or 1000)
    seed = int(params.get("seed") if params.get("seed") is not None else 42)
    text_run_id = params.get("text_run_id")

    if not text_run_id:
        raise ValueError("text_run_id is required (legacy text pools are not bound to a data version)")
    trd = rr.find_run(text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
    if trd is None:
        raise FileNotFoundError(f"text_run not found: {text_run_id}")
    tmeta = rr.read_meta(trd) or {}
    if tmeta.get("status") != rr.STATUS_COMPLETED:
        raise RuntimeError(f"text_run {text_run_id} is not completed ({tmeta.get('status')})")
    dl.require_valid_run(tmeta, "Text run")
    data_stamp = dl.lineage_stamp(dataset_id)
    text_path = trd / "text_pool.csv"
    matrix_path = trd / "text_attribute_matrix_sparse.csv"
    if not text_path.is_file():
        raise FileNotFoundError(f"text_pool.csv missing in {text_run_id}")
    if not matrix_path.is_file():
        raise FileNotFoundError(f"sparse matrix missing in {text_run_id}")
    score_attrs = _text_run_score_attrs(trd)

    run_meta = rr.create_run(
        dataset_id=dataset_id,
        run_type=rr.RUN_TYPE_DEID,
        params={"batch_size": batch_size, "seed": seed, "text_run_id": text_run_id},
        lineage={
            "core4_config_id": params.get("core4_config_id") or "core4_current",
            "text_run_id": text_run_id,
            **data_stamp,
        },
        status=rr.STATUS_RUNNING,
        extra={"task_id": task_id},
    )
    deid_id = run_meta["run_id"]
    rd = rr.run_dir(dataset_id, rr.RUN_TYPE_DEID, deid_id)

    pt.update_progress(
        task_id,
        stage="deid_shuffle",
        current=0,
        total=batch_size,
        message=f"De-ID & shuffle → {deid_id} N={batch_size} seed={seed}",
    )
    script = _NEWINPUT / "deid_shuffle_batch.py"
    if not script.is_file():
        rr.set_status(rd, rr.STATUS_FAILED)
        raise FileNotFoundError(str(script))

    code = _run_cmd(
        task_id,
        [
            _PY,
            str(script),
            "--n",
            str(batch_size),
            "--seed",
            str(seed),
            "--text-pool",
            str(text_path),
            "--matrix",
            str(matrix_path),
            "--out-dir",
            str(rd),
            "--dataset-id",
            str(dataset_id),
            "--score-attrs",
            ",".join(score_attrs),
        ],
        run_path=rd,
    )
    if code != 0:
        rr.set_status(rd, rr.STATUS_FAILED)
        raise RuntimeError(f"deid_shuffle_batch.py exited with {code}")

    # Enrich deid_shuffle_meta with lineage
    deid_meta_path = rd / "deid_shuffle_meta.json"
    if deid_meta_path.is_file():
        try:
            dmeta = json.loads(deid_meta_path.read_text(encoding="utf-8"))
        except Exception:
            dmeta = {}
        dmeta.update(
            {
                "deid_shuffle_run_id": deid_id,
                "dataset_id": dataset_id,
                "text_run_id": text_run_id,
                "core4_config_id": params.get("core4_config_id") or "core4_current",
                **data_stamp,
            }
        )
        deid_meta_path.write_text(json.dumps(dmeta, ensure_ascii=False, indent=2), encoding="utf-8")

    artifacts = [
        f"preprocess_runs/{dataset_id}/deid_runs/{deid_id}/structured_left.csv",
        f"preprocess_runs/{dataset_id}/deid_runs/{deid_id}/right_text_no_id_shuffled.csv",
        f"preprocess_runs/{dataset_id}/deid_runs/{deid_id}/text_attribute_matrix_no_id.csv",
        f"preprocess_runs/{dataset_id}/deid_runs/{deid_id}/gold_mapping_hidden.csv",
        f"preprocess_runs/{dataset_id}/deid_runs/{deid_id}/deid_shuffle_meta.json",
    ]
    rr.set_status(
        rd,
        rr.STATUS_COMPLETED,
        batch_size=batch_size,
        seed=seed,
        artifacts=[
            "structured_left.csv",
            "right_text_no_id_shuffled.csv",
            "text_attribute_matrix_no_id.csv",
            "gold_mapping_hidden.csv",
            "deid_shuffle_meta.json",
        ],
        message=f"de-ID run completed: {deid_id}",
    )
    pt.set_status(
        task_id,
        pt.STATUS_COMPLETED,
        output_dir=str(rd),
        artifacts=artifacts,
    )
    pt.update_progress(
        task_id,
        stage="done",
        current=batch_size,
        total=batch_size,
        message=f"de-ID batch ready: {deid_id}",
    )


def run_entity_matching(task_id: str) -> None:
    """
    Closed-world prepare + optional matching launch.

    Prefer params.deid_shuffle_run_id (registry). Falls back to legacy text_pool path.
    """
    task = pt.get_task(task_id)
    if not task:
        raise RuntimeError("task missing")
    params = task.get("params") or {}
    dataset_id = task.get("dataset_id") or "ukaudi"
    batch_size = int(params.get("batch_size") or params.get("n") or 1000)
    if batch_size > 1500:
        raise ValueError("batch_size max is 1500")
    if batch_size < 50:
        raise ValueError("batch_size min is 50")
    seed = int(params.get("seed") if params.get("seed") is not None else 42)
    topk = int(params.get("llm_topk") or 20)
    run_llm = bool(params.get("run_llm_match", True))
    deid_run_id = params.get("deid_shuffle_run_id") or params.get("deid_run_id")
    text_run_id = params.get("text_run_id")

    if not deid_run_id:
        raise ValueError("deid_shuffle_run_id is required: matching consumes the Step 4 closed-world batch")
    drd = rr.find_run(deid_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_DEID)
    if drd is None:
        raise FileNotFoundError(f"deid run not found: {deid_run_id}")
    dmeta = rr.read_meta(drd) or {}
    if dmeta.get("status") != rr.STATUS_COMPLETED:
        raise RuntimeError(f"deid run {deid_run_id} is not completed")
    dl.require_valid_run(dmeta, "De-ID run")
    data_stamp = dl.lineage_stamp(dataset_id)
    lineage_text = (dmeta.get("lineage") or {}).get("text_run_id")
    if text_run_id and lineage_text and text_run_id != lineage_text:
        raise ValueError(
            f"text_run_id {text_run_id} does not match De-ID run lineage ({lineage_text})"
        )
    text_run_id = lineage_text or text_run_id
    trd = rr.find_run(text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT) if text_run_id else None
    if trd is None or not (trd / "text_pool.csv").is_file():
        raise FileNotFoundError(f"text_pool.csv of {text_run_id} not found")
    structured_left = drd / "structured_left.csv"
    if not structured_left.is_file():
        raise FileNotFoundError(f"structured_left.csv missing in {deid_run_id}")
    left_cols = set(pd.read_csv(structured_left, nrows=0).columns)
    blocking_method = str(params.get("blocking_method") or "gleam_graph")
    if blocking_method not in BLOCKING_METHODS:
        raise ValueError(f"blocking_method must be one of {', '.join(BLOCKING_METHODS)}")
    if blocking_method == "a3_vehicle" and not mps.has_vehicle_columns(left_cols):
        missing = [c for c in _MATCHER_REQUIRED_COLS if c not in left_cols]
        raise ValueError(
            "a3_vehicle is the vehicle baseline and needs "
            f"{', '.join(_MATCHER_REQUIRED_COLS)}; this dataset lacks {', '.join(missing)}. "
            "Use gleam_graph or tfidf."
        )
    walk_len = int(params.get("walk_len") or 5)
    blocking_k = max(topk, int(params.get("blocking_k") or 50))
    llm_left_limit = int(params.get("llm_left_limit") or 0)
    min_candidates = max(0, min(int(params.get("min_candidates") or 0), topk))
    left_n = int(len(pd.read_csv(structured_left, usecols=["entity_id"])))
    if left_n != batch_size:
        batch_size = left_n
    params = {**params, "_deid_dir": str(drd)}

    pt.update_progress(task_id, stage="matching_profile", message="building matching profile")
    profile = mps.get_profile(
        dataset_id,
        text_run_dir=trd,
        use_llm=bool(params.get("profile_use_llm", True)),
        force=bool(params.get("profile_force")),
    )
    profile_hash = profile.get("profile_hash")

    match_meta = rr.create_run(
        dataset_id=dataset_id,
        run_type=rr.RUN_TYPE_MATCH,
        params={
            "batch_size": batch_size,
            "seed": seed,
            "llm_topk": topk,
            "run_llm_match": run_llm,
            "deid_shuffle_run_id": deid_run_id,
            "text_run_id": text_run_id,
            "blocking_method": blocking_method,
            "blocking_k": blocking_k,
            "walk_len": walk_len if blocking_method == "gleam_graph" else None,
            "llm_left_limit": llm_left_limit or None,
            "min_candidates": min_candidates,
        },
        lineage={
            "core4_config_id": params.get("core4_config_id") or "core4_current",
            "text_run_id": text_run_id,
            "deid_shuffle_run_id": deid_run_id,
            "matching_profile_hash": profile_hash,
            **data_stamp,
        },
        status=rr.STATUS_RUNNING,
        extra={"task_id": task_id},
    )
    match_id = match_meta["run_id"]
    mrd = rr.run_dir(dataset_id, rr.RUN_TYPE_MATCH, match_id)
    pt.patch_task_fields(task_id, matching_run_id=match_id, run_id=match_id)

    # Per-run batch dir: never share gleam_closed/<tag> across datasets or text runs.
    pilot_dir = mrd / "closed_batch"

    if pt.is_cancelled(task_id):
        rr.set_status(mrd, rr.STATUS_CANCELLED, message="cancelled by user")
        raise RuntimeError("cancelled by user")

    pt.update_progress(
        task_id,
        stage="prepare_batch",
        current=0,
        total=batch_size,
        message=f"preparing closed-world batch → {match_id}",
    )
    profile_path = mrd / "matching_profile.json"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx_path = mrd / "dataset_context.json"
    ctx_path.write_text(
        json.dumps(mps.load_context(dataset_id, trd), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        _prepare_and_block(
            task_id,
            drd=drd,
            pilot_dir=pilot_dir,
            profile_path=profile_path,
            ctx_path=ctx_path,
            blocking_method=blocking_method,
            blocking_k=blocking_k,
            walk_len=walk_len,
            run_path=mrd,
        )
    except Exception:
        rr.set_status(mrd, rr.STATUS_FAILED)
        raise
    pilot_meta = json.loads((pilot_dir / "run_meta.json").read_text(encoding="utf-8"))
    matching_config = {
        "blocking": pilot_meta.get("blocking"),
        "candidate_metrics": pilot_meta.get("candidate_metrics"),
        "candidate_gate": pilot_meta.get("candidate_gate"),
        "matching_profile_hash": profile_hash,
        "matching_profile_source": profile.get("source"),
        "llm_prompt": "schema_profile",
        "min_candidates": min_candidates,
    }
    cm = pilot_meta.get("candidate_metrics") or {}
    rr.append_log(
        mrd,
        f"blocking={blocking_method} k={pilot_meta.get('neighbor_k')} "
        f"gold@20={cm.get('gold_at_20_rate')} gold@50={cm.get('gold_at_50_rate')} mrr={cm.get('mrr')}",
    )

    # Mirror pilot pointer into matching run
    (mrd / "pilot_dir.txt").write_text(str(pilot_dir), encoding="utf-8")
    artifacts = [str(pilot_dir.relative_to(_NEWINPUT))]
    if not run_llm:
        run_meta_json = {
            "matching_run_id": match_id,
            "dataset_id": dataset_id,
            "text_run_id": text_run_id,
            "deid_shuffle_run_id": deid_run_id,
            "batch_size": batch_size,
            "seed": seed,
            "llm_topk": topk,
            "status": "completed",
            "pilot_dir": str(pilot_dir.relative_to(_NEWINPUT)).replace("\\", "/"),
            "llm_match": False,
            "matching_config": matching_config,
        }
        (mrd / "matching_run_meta.json").write_text(
            json.dumps(run_meta_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rr.set_status(
            mrd,
            rr.STATUS_COMPLETED,
            pilot_dir=run_meta_json["pilot_dir"],
            message="batch prepared (LLM match skipped)",
        )
        pt.set_status(
            task_id,
            pt.STATUS_COMPLETED,
            output_dir=str(mrd),
            matching_run_id=match_id,
            run_id=match_id,
            artifacts=artifacts + [f"preprocess_runs/{dataset_id}/matching_runs/{match_id}/matching_run_meta.json"],
        )
        pt.update_progress(
            task_id,
            stage="prepare_done",
            current=batch_size,
            total=batch_size,
            message=f"matching run ready (prepare only): {match_id}",
        )
        return

    pt.update_progress(
        task_id,
        stage="llm_matching",
        message="starting LLM matching via WSL gleam env (long-running)",
    )
    runner = _NEWINPUT / "run_ukaudi_gleam_pilot.py"
    if not runner.is_file():
        rr.set_status(mrd, rr.STATUS_PARTIAL, message="prepare done; matcher script missing")
        raise FileNotFoundError(str(runner))
    max_workers = int(params.get("max_workers") or params.get("workers") or 3)
    left_ids_file = None
    if llm_left_limit > 0:
        ids = json.loads((pilot_dir / "matchable_left_ids.json").read_text(encoding="utf-8"))
        left_ids_file = pilot_dir / "llm_left_ids.json"
        left_ids_file.write_text(json.dumps(sorted(ids)[:llm_left_limit]), encoding="utf-8")
    try:
        code = _run_gleam_matching_wsl(
            task_id,
            pilot_dir=pilot_dir,
            topk=topk,
            max_workers=max_workers,
            run_path=mrd,
            left_ids_file=left_ids_file,
            min_candidates=min_candidates,
        )
    except FileNotFoundError as e:
        rr.set_status(mrd, rr.STATUS_PARTIAL, message=str(e))
        raise
    if pt.is_cancelled(task_id):
        rr.set_status(mrd, rr.STATUS_CANCELLED, message="cancelled by user")
        raise RuntimeError("cancelled by user")
    if code != 0:
        rr.set_status(mrd, rr.STATUS_FAILED)
        raise RuntimeError(
            f"WSL GLEAM matching exited with {code} "
            f"(pilot={pilot_dir.name}; check task logs / WSL gleam env)"
        )

    for name in ("matched_pairs_final.csv", "matching_report.md", "matching_report.json"):
        p = pilot_dir / name
        if p.is_file():
            artifacts.append(str(p.relative_to(_NEWINPUT)))
            try:
                shutil.copy2(p, mrd / name)
            except Exception:
                pass

    # P1.5 + P1.5b: risk diagnosis + adjusted-score selection (default)
    selection_mode = str(
        params.get("selection_mode") or "adjusted_score_reranking"
    )
    try:
        import importlib.util
        import sys

        # Sibling imports under newInput (match_postprocess_constraints, etc.)
        ni = str(_NEWINPUT)
        if ni not in sys.path:
            sys.path.insert(0, ni)
        refine_path = _NEWINPUT / "matching_score_refine.py"
        spec = importlib.util.spec_from_file_location("matching_score_refine", refine_path)
        refine = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(refine)
        # copy raw candidate tables into matching run for refinement
        for name in (
            "matched_pairs_raw.csv",
            "matched_pairs.csv",
            "structured.csv",
            "text_no_id_shuffled.csv",
            "ground_truth.csv",
            "topk_neighbors.txt",
        ):
            src = pilot_dir / name
            if src.is_file():
                try:
                    shutil.copy2(src, mrd / name)
                except Exception:
                    pass
        qres = refine.refine_matching_run(
            mrd,
            pilot_dir=pilot_dir,
            matching_run_id=match_id,
            selection_mode=selection_mode,
        )
        for name in (
            "matched_pairs_final.csv",
            "matched_pairs_raw_selection.csv",
            "candidate_scores_annotated.csv",
            "matching_comparison_report.json",
            "risky_matches.csv",
            "confidence_distribution.json",
            "wrong_examples.json",
            "low_confidence_pairs.csv",
        ):
            if (mrd / name).is_file():
                artifacts.append(
                    f"preprocess_runs/{dataset_id}/matching_runs/{match_id}/{name}"
                )
        if not qres.get("ok"):
            rr.append_log(mrd, f"matching score refine: {qres.get('error')}")
        else:
            cmp_ = qres.get("comparison") or {}
            rr.append_log(
                mrd,
                "selection_mode={} raw_acc={} adjusted_acc={} changed={} improved={} regressed={}".format(
                    selection_mode,
                    cmp_.get("raw_acc"),
                    cmp_.get("adjusted_acc"),
                    cmp_.get("changed_pairs"),
                    cmp_.get("improved_cases"),
                    cmp_.get("regressed_cases"),
                ),
            )
    except Exception as e:
        try:
            rr.append_log(mrd, f"matching score refine failed: {e}")
        except Exception:
            pass

    run_meta_json = {
        "matching_run_id": match_id,
        "dataset_id": dataset_id,
        "core4_config_id": params.get("core4_config_id") or "core4_current",
        "text_run_id": text_run_id,
        "deid_shuffle_run_id": deid_run_id,
        "batch_size": batch_size,
        "seed": seed,
        "llm_topk": topk,
        "strategy": selection_mode,
        "selection_mode": selection_mode,
        "second_pass": False,
        "status": "completed",
        "reason_source": "heuristic",
        "pilot_dir": str(pilot_dir.relative_to(_NEWINPUT)).replace("\\", "/"),
        "matching_config": matching_config,
        "llm_left_limit": llm_left_limit or None,
        "artifacts": [
            "matched_pairs_final.csv",
            "matched_pairs_raw_selection.csv",
            "matching_comparison_report.json",
            "risky_matches.csv",
            "confidence_distribution.json",
            "wrong_examples.json",
            "matching_run_meta.json",
        ],
    }
    (mrd / "matching_run_meta.json").write_text(
        json.dumps(run_meta_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if pt.is_cancelled(task_id):
        rr.set_status(mrd, rr.STATUS_CANCELLED, message="cancelled by user")
        raise RuntimeError("cancelled by user")
    rr.set_status(
        mrd,
        rr.STATUS_COMPLETED,
        pilot_dir=run_meta_json["pilot_dir"],
        message=f"matching completed: {match_id}",
    )
    pt.set_status(
        task_id,
        pt.STATUS_COMPLETED,
        output_dir=str(mrd),
        matching_run_id=match_id,
        run_id=match_id,
        artifacts=artifacts
        + [f"preprocess_runs/{dataset_id}/matching_runs/{match_id}/matching_run_meta.json"],
    )
    pt.update_progress(
        task_id,
        stage="done",
        current=batch_size,
        total=batch_size,
        message=f"matching completed: {match_id}",
    )


def run_build_enhanced_pool(task_id: str) -> None:
    task = pt.get_task(task_id)
    if not task:
        raise RuntimeError("task missing")
    params = task.get("params") or {}
    dataset_id = task.get("dataset_id") or "ukaudi"
    matching_run_id = params.get("matching_run_id")
    pilot = params.get("pilot_dir") or params.get("pilot")
    text_run_id = params.get("text_run_id")
    deid_run_id = params.get("deid_shuffle_run_id")

    if not matching_run_id:
        raise ValueError("matching_run_id is required: the enhanced pool is built from a matching run")
    if matching_run_id:
        mrd = rr.find_run(matching_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_MATCH)
        if mrd is None:
            raise FileNotFoundError(f"matching run not found: {matching_run_id}")
        mmeta = rr.read_meta(mrd) or {}
        if mmeta.get("status") != rr.STATUS_COMPLETED:
            raise RuntimeError(f"matching run {matching_run_id} is not completed")
        dl.require_valid_run(mmeta, "Matching run")
        lineage = mmeta.get("lineage") or {}
        # Always follow the matching run's own lineage, never caller-supplied ids.
        text_run_id = lineage.get("text_run_id") or text_run_id
        deid_run_id = lineage.get("deid_shuffle_run_id") or deid_run_id
        pilot = mmeta.get("pilot_dir") or (mmeta.get("params") or {}).get("pilot_dir") or pilot
        ptr = mrd / "pilot_dir.txt"
        if (not pilot) and ptr.is_file():
            pilot = ptr.read_text(encoding="utf-8").strip()
        mmj = mrd / "matching_run_meta.json"
        if (not pilot) and mmj.is_file():
            try:
                pilot = json.loads(mmj.read_text(encoding="utf-8")).get("pilot_dir")
            except Exception:
                pass

    if not pilot:
        raise FileNotFoundError(f"matching run {matching_run_id} has no closed-world batch dir")
    pilot_path = Path(pilot)
    if not pilot_path.is_absolute():
        pilot_path = _NEWINPUT / pilot
    data_stamp = dl.lineage_stamp(dataset_id)
    # Structured base = the Step 4 structured_left (Core pool rows) of this lineage.
    base_left = None
    if deid_run_id:
        drd = rr.find_run(deid_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_DEID)
        if drd is not None and (drd / "structured_left.csv").is_file():
            base_left = drd / "structured_left.csv"
    if base_left is None:
        raise FileNotFoundError(
            f"structured_left.csv of De-ID run {deid_run_id} not found for matching run {matching_run_id}"
        )
    # Dataset-scoped tag: output files live in newInput/ and must not collide across datasets.
    out_tag = f"{dataset_id}_from_{matching_run_id}"

    enh_meta = rr.create_run(
        dataset_id=dataset_id,
        run_type=rr.RUN_TYPE_ENHANCED,
        params={"matching_run_id": matching_run_id, "out_tag": out_tag, "pilot_dir": str(pilot_path)},
        lineage={
            "core4_config_id": params.get("core4_config_id") or "core4_current",
            "text_run_id": text_run_id,
            "deid_shuffle_run_id": deid_run_id,
            "matching_run_id": matching_run_id,
            **data_stamp,
        },
        status=rr.STATUS_RUNNING,
        extra={"task_id": task_id},
    )
    enh_id = enh_meta["run_id"]
    erd = rr.run_dir(dataset_id, rr.RUN_TYPE_ENHANCED, enh_id)

    pt.update_progress(
        task_id, stage="enrich", message=f"building enhanced pool → {enh_id} from {pilot_path.name}"
    )
    script = _NEWINPUT / "build_enriched_from_gleam_matches.py"
    if not script.is_file():
        rr.set_status(erd, rr.STATUS_FAILED)
        raise FileNotFoundError(str(script))

    # Prefer adjusted matched_pairs_final from matching_run (P1.5b);
    # unmatched left entities stay in pool with missing_text=true via left join.
    # Do NOT --sync-canonical: overview must bind enhanced_run, not legacy CSV.
    pairs_arg = "matched_pairs_final.csv"
    mrd_pairs = None
    if matching_run_id:
        mrd_pairs = rr.find_run(
            matching_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_MATCH
        )
        if mrd_pairs is not None and (mrd_pairs / "matched_pairs_final.csv").is_file():
            pairs_arg = str(mrd_pairs / "matched_pairs_final.csv")
            for snap in (
                "matched_pairs_final.csv",
                "matching_comparison_report.json",
                "risky_matches.csv",
            ):
                src = mrd_pairs / snap
                if src.is_file():
                    try:
                        shutil.copy2(src, erd / snap)
                    except Exception:
                        pass

    args = [
        _PY,
        str(script),
        "--pilot",
        str(pilot_path),
        "--pairs",
        pairs_arg,
        "--out-tag",
        out_tag,
        "--raw",
        str(base_left),
        "--prefix",
        str(dataset_id),
    ]
    trd = None
    if text_run_id:
        trd = rr.find_run(text_run_id, dataset_id=dataset_id, run_type=rr.RUN_TYPE_TEXT)
        if trd is not None and (trd / "text_pool.csv").is_file():
            args += ["--text-pool", str(trd / "text_pool.csv")]
    schema_mode = (pilot_path / "matching_profile.json").is_file()
    if schema_mode:
        args += ["--deid-dir", str(base_left.parent)]
        if trd is not None:
            args += ["--text-run-dir", str(trd)]
        if dl.core4_config_path(dataset_id).is_file():
            args += ["--core4-config", str(dl.core4_config_path(dataset_id))]
    code = _run_cmd(task_id, args, run_path=erd)
    if code != 0:
        rr.set_status(erd, rr.STATUS_FAILED)
        raise RuntimeError(f"build_enriched_from_gleam_matches.py exited with {code}")

    artifacts = []
    for p in _NEWINPUT.glob(f"*enriched_matched*{out_tag}*"):
        if p.suffix.lower() != ".csv":
            continue
        if "meta" in p.name:
            continue
        artifacts.append(str(p.relative_to(_NEWINPUT)))
        try:
            shutil.copy2(p, erd / "enhanced_pool.csv")
        except Exception:
            pass
    for p in _NEWINPUT.glob(f"attribute_catalog*{out_tag}*"):
        artifacts.append(str(p.relative_to(_NEWINPUT)))
        try:
            shutil.copy2(p, erd / "attribute_catalog.json")
        except Exception:
            pass
    # also copy build meta into run dir
    for p in _NEWINPUT.glob(f"*enriched_matched*{out_tag}*meta.json"):
        try:
            shutil.copy2(p, erd / "build_meta.json")
        except Exception:
            pass

    selection_mode = "adjusted_score_reranking"
    if mrd_pairs is not None and (mrd_pairs / "matching_comparison_report.json").is_file():
        try:
            selection_mode = json.loads(
                (mrd_pairs / "matching_comparison_report.json").read_text(encoding="utf-8")
            ).get("selection_mode") or selection_mode
        except Exception:
            pass

    enrich_meta = {
        "enhanced_pool_id": enh_id,
        "dataset_id": dataset_id,
        "core4_config_id": params.get("core4_config_id") or "core4_current",
        "text_run_id": text_run_id,
        "deid_shuffle_run_id": deid_run_id,
        "matching_run_id": matching_run_id,
        **data_stamp,
        "structured_base": str(base_left.relative_to(_NEWINPUT)).replace("\\", "/"),
        "selection_mode": selection_mode,
        "reason_source": "heuristic",
        "out_tag": out_tag,
        "enhanced_pool_file": "enhanced_pool.csv",
        "attribute_catalog_file": "attribute_catalog.json",
        "pairs_source": pairs_arg,
        "created_at": enh_meta.get("created_at"),
        "text_score_source": (
            "step3_scores_via_deid_matrix" if schema_mode else "re_extracted_vehicle_heuristic"
        ),
    }

    readiness = {}
    pool_path = erd / "enhanced_pool.csv"
    if pool_path.is_file():
        if str(_NEWINPUT) not in sys.path:
            sys.path.insert(0, str(_NEWINPUT))
        from quality_reports import (  # type: ignore
            build_enhanced_readiness_report,
            write_json,
        )

        readiness = build_enhanced_readiness_report(
            pool_path,
            matching_run_dir=mrd_pairs,
            enrich_meta=enrich_meta,
        )
        enrich_meta.update(
            {
                "pool_size": readiness.get("pool_size"),
                "reliable_matched_entities": readiness.get("reliable_matched_entities"),
                "unmatched_or_missing_text_entities": readiness.get(
                    "unmatched_or_missing_text_entities"
                ),
                "reliable_matched_text_coverage": readiness.get(
                    "reliable_matched_text_coverage"
                ),
            }
        )
        write_json(erd / "readiness_report.json", readiness)

    # Versioned core/supplement snapshot bound to this enhanced_run (not core4_current pointer)
    try:
        from structure.core_attr_snapshot import write_snapshot_for_enhanced_run

        snap = write_snapshot_for_enhanced_run(
            dataset_id=dataset_id,
            enhanced_pool_id=enh_id,
            run_dir=erd,
            core4_config_id=enrich_meta.get("core4_config_id"),
            created_at=enrich_meta.get("created_at"),
        )
        enrich_meta["core_attribute_snapshot_file"] = "core_attribute_snapshot.json"
        enrich_meta["selected_core_attributes"] = list(
            snap.get("selected_core_attributes") or []
        )
    except Exception as snap_err:
        enrich_meta["core_attribute_snapshot_error"] = str(snap_err)

    (erd / "enrich_meta.json").write_text(
        json.dumps(enrich_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rr.set_status(
        erd,
        rr.STATUS_COMPLETED,
        out_tag=out_tag,
        matching_run_id=matching_run_id,
        reliable_matched_text_coverage=enrich_meta.get("reliable_matched_text_coverage"),
        message=f"enhanced pool ready: {enh_id}",
    )
    artifacts.append(f"preprocess_runs/{dataset_id}/enhanced_runs/{enh_id}/enrich_meta.json")
    if (erd / "core_attribute_snapshot.json").is_file():
        artifacts.append(
            f"preprocess_runs/{dataset_id}/enhanced_runs/{enh_id}/core_attribute_snapshot.json"
        )
    pt.set_status(
        task_id,
        pt.STATUS_COMPLETED,
        output_dir=str(erd),
        artifacts=artifacts or [str(pilot_path.relative_to(_NEWINPUT))],
    )
    cov = enrich_meta.get("reliable_matched_text_coverage")
    pt.update_progress(
        task_id,
        stage="done",
        message=(
            f"enhanced pool ready: {enh_id}"
            + (f" · reliable matched {cov:.1%}" if isinstance(cov, (int, float)) else "")
        ),
    )


def dispatch(task_id: str) -> None:
    task = pt.get_task(task_id)
    if not task:
        raise RuntimeError("task missing")
    kind = task["kind"]
    if kind in (pt.KIND_TEXT, pt.KIND_TEXT_EXTRACT):
        run_text_generation(task_id)
    elif kind == pt.KIND_DEID:
        run_deid_shuffle(task_id)
    elif kind == pt.KIND_MATCH:
        run_entity_matching(task_id)
    elif kind == pt.KIND_ENRICH:
        run_build_enhanced_pool(task_id)
    else:
        raise ValueError(f"unsupported kind {kind}")
