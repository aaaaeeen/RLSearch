"""Sequential AA/EA comparison runs.

The algorithm loop is the existing highRL / lowRL inference path. A choice
provider replaces the browser click. LLM narration is skipped. Results are
stored as algorithm_trace (evaluation) and visualization_snapshots (replay).
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from structure.point import Point

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ROOT = _PROJECT_ROOT / "input" / "newInput" / "comparison_experiments"
_META_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()

TIE_BREAK = "prefer_left"
# cal_regret draws range(1, 10000), then every current extreme point.
MAX_REGRET_RANDOM_SAMPLES = 9999
ACTUAL_REGRET_DEFINITION = (
    "(max_q u*·q - u*·p) / max_q u*·q. p is the entity the algorithm returned. "
    "u* is the hidden test preference. The candidate pool is the same for both arms."
)
MAX_REGRET_PROTOCOL = (
    "Estimated maximum regret ratio follows cal_regret: the car preferred by the "
    "current inscribed center, 9999 convex combinations of that round's extreme "
    "points, then every extreme point, and the maximum ratio. This is not the "
    "paper's exact 10,000-draw protocol. Evaluation does not write regret_result.txt."
)
ELAPSED_BOUNDARY = (
    "Same wall-clock interval for AA and EA: from entry of the inference function "
    "until it returns. Auto mode returns before LLM narration. Frontend replay, "
    "user waiting, and offline regret evaluation are outside this interval."
)
EA_ACTION_POOL_NOTE = (
    "EA may pad the action pool with extra dataset points when sampled terminal "
    "polyhedra supply fewer than two candidates. That padding is an engineering "
    "adaptation: it can change the questions and the Q-network input. It is not "
    "part of Algorithm 2. Lemma 6 is still checked on the updated utility range."
)
TIE_BREAK_NOTE = (
    "The comparison user prefers the left car on an exact utility tie. "
    "Training sends exact ties to the right branch. AA and EA use the same "
    "comparison tie rule."
)


def experiments_root() -> Path:
    _ROOT.mkdir(parents=True, exist_ok=True)
    return _ROOT


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _meta_path(experiment_id: str) -> Path:
    return experiments_root() / experiment_id / "meta.json"


def _arm_path(experiment_id: str, algorithm: str) -> Path:
    return experiments_root() / experiment_id / f"{algorithm}.json"


def read_meta(experiment_id: str) -> dict | None:
    path = _meta_path(experiment_id)
    if not path.is_file():
        return None
    with _META_LOCK:
        return json.loads(path.read_text(encoding="utf-8"))


def _write_meta(experiment_id: str, meta: dict) -> None:
    with _META_LOCK:
        _atomic_write(_meta_path(experiment_id), meta)


def _update_meta(experiment_id: str, **fields) -> dict:
    with _META_LOCK:
        path = _meta_path(experiment_id)
        meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        meta.update(fields)
        _atomic_write(path, meta)
        return meta


class ArmRecorder:
    """Collects one algorithm run without touching NumPy state."""

    def __init__(self, on_round=None, on_note=None):
        self.on_round = on_round
        self.on_note = on_note
        self.decisions: list[dict] = []
        self.snapshots = {
            "initial_tree": None,
            "attributes": [],
            "attribute_labels": [],
            "rounds": [],
            "final": None,
        }

    def note(self, phase: str) -> None:
        if self.on_note:
            self.on_note(phase)

    def set_initial_tree(self, tree, attributes) -> None:
        self.snapshots["initial_tree"] = copy.deepcopy(tree) if tree is not None else None
        self.snapshots["attributes"] = list(attributes or [])

    def _freeze(self, frame: dict) -> dict:
        out = dict(frame)
        if out.get("tree") is not None:
            out["tree"] = copy.deepcopy(out["tree"])
        if out.get("path") is not None:
            out["path"] = list(out["path"])
        if out.get("dist_history") is not None:
            out["dist_history"] = [float(x) for x in out["dist_history"]]
        return out

    def before_answer(self, frame: dict) -> None:
        frozen = self._freeze(frame)
        frozen["phase"] = "before_answer"
        self.snapshots["rounds"].append(frozen)

    def after_update(self, frame: dict) -> None:
        frozen = self._freeze(frame)
        frozen["phase"] = "after_update"
        decision = dict(frozen.get("decision") or {})
        self.decisions.append(decision)
        self.snapshots["rounds"].append(frozen)
        if self.on_round and decision.get("round") is not None:
            self.on_round(int(decision["round"]))

    def set_final(self, frame: dict) -> None:
        frozen = self._freeze(frame)
        frozen["phase"] = "final"
        self.snapshots["final"] = frozen


def make_choice_provider(u: Point):
    """Prefer the higher hidden-utility car. Exact ties take the left car."""

    def choose(p1, p2):
        left_utility = float(u.dot_prod(p1))
        right_utility = float(u.dot_prod(p2))
        tie = left_utility == right_utility
        choice = 1 if left_utility >= right_utility else 2
        return choice, {
            "left_id": int(p1.id),
            "right_id": int(p2.id),
            "left_utility": left_utility,
            "right_utility": right_utility,
            "choice": choice,
            "tie": tie,
            "tie_break": TIE_BREAK,
        }

    return choose


def actual_regret_ratio(u: Point, pset, result_id: int) -> dict:
    """Actual Regret Ratio of the entity the algorithm returned.

    result_id must be the inference return value. Callers must not substitute
    an I-Tree leaf or a highlighted preview car.
    """
    result = next(p for p in pset.points if int(p.id) == int(result_id))
    best = max(pset.points, key=lambda p: float(u.dot_prod(p)))
    true_utility = float(u.dot_prod(result))
    best_utility = float(u.dot_prod(best))
    if best_utility <= 0:
        ratio = None
    else:
        ratio = (best_utility - true_utility) / best_utility
    return {
        "true_utility": true_utility,
        "best_utility": best_utility,
        "best_id": int(best.id),
        "actual_regret_ratio": ratio,
        "actual_regret_ratio_definition": ACTUAL_REGRET_DEFINITION,
    }


def _sample_from_extreme_points(ext_pts, rng: np.random.Generator) -> Point:
    """Same convex-combination sampler as HyperplaneSet.sample_vector, on a private generator."""
    sample_u = Point(ext_pts[0].dim)
    weights = [float(rng.random()) for _ in ext_pts]
    sum_w = float(sum(weights))
    if sum_w <= 0:
        return sample_u
    for ext, weight in zip(ext_pts, weights):
        sample_u.coord = sample_u.coord + ext.coord * (weight / sum_w)
    return sample_u


def _range_from_norms(norms, dim):
    from structure.hyperplane import Hyperplane
    from structure.hyperplane_set import HyperplaneSet

    utility_range = HyperplaneSet()
    utility_range.hyperplanes = []
    for norm in norms or []:
        plane = Hyperplane(dim)
        plane.norm = np.asarray(norm, dtype=float).copy()
        plane.offset = 0.0
        utility_range.hyperplanes.append(plane)
    if not utility_range.hyperplanes:
        return None
    if utility_range.set_ext_pts() is False or not utility_range.ext_pts:
        return None
    utility_range.set_inner_sphere()
    if utility_range.in_center is None:
        return None
    return utility_range


def _ratio_against_center_car(sample_u: Point, chosen, pset):
    top = pset.find_top_k(sample_u, 1)[0]
    best_utility = float(sample_u.dot_prod(top))
    if best_utility <= 0:
        return None
    chosen_utility = float(sample_u.dot_prod(chosen))
    return (best_utility - chosen_utility) / best_utility


def _maximum_regret_on_range(utility_range, pset, rng: np.random.Generator):
    chosen = pset.find_top_k(utility_range.in_center, 1)[0]
    max_regret = None
    for _ in range(MAX_REGRET_RANDOM_SAMPLES):
        sample_u = _sample_from_extreme_points(utility_range.ext_pts, rng)
        regret = _ratio_against_center_car(sample_u, chosen, pset)
        if regret is not None and (max_regret is None or regret > max_regret):
            max_regret = regret
    for ext in utility_range.ext_pts:
        regret = _ratio_against_center_car(ext, chosen, pset)
        if regret is not None and (max_regret is None or regret > max_regret):
            max_regret = regret
    return max_regret


def _restore_global_rng(np_state, py_state, torch_state):
    np.random.set_state(np_state)
    random.setstate(py_state)
    if torch_state is not None:
        import torch
        torch.set_rng_state(torch_state)


def estimated_maximum_regret_history(rounds, final, pset) -> list:
    """Offline per-round estimate. Each round uses only that round's hyperplanes.

    A missing early frame is left empty. The final snapshot is used only when
    the interaction recorded no after-update frame.
    """
    frames = [frame for frame in (rounds or []) if frame.get("phase") == "after_update"]
    if not frames and final and final.get("hyperplanes"):
        frames = [final]
    dim = pset.points[0].dim
    np_state = np.random.get_state()
    py_state = random.getstate()
    torch_state = None
    try:
        import torch
        torch_state = torch.get_rng_state()
    except Exception:
        torch_state = None
    rng = np.random.Generator(np.random.PCG64(0))
    history = []
    try:
        for index, frame in enumerate(frames):
            utility_range = _range_from_norms(frame.get("hyperplanes"), dim)
            if utility_range is None:
                value = None
            else:
                value = _maximum_regret_on_range(utility_range, pset, rng)
            history.append({
                "round": int(frame.get("round") if frame.get("round") is not None else index),
                "estimated_maximum_regret_ratio": value,
            })
    finally:
        _restore_global_rng(np_state, py_state, torch_state)
    return history


def evaluate_recorded_arm(u: Point, pset, final: dict, rounds) -> dict:
    """Score the recorded return value. Does not read a tree leaf."""
    result_id = final.get("result_id")
    if result_id is None:
        raise ValueError("recorded arm has no algorithm result_id")
    metrics = actual_regret_ratio(u, pset, int(result_id))
    metrics["maximum_regret_history"] = estimated_maximum_regret_history(rounds, final, pset)
    metrics["maximum_regret_protocol"] = MAX_REGRET_PROTOCOL
    return metrics


def _normalize_utility(raw, attributes: list[str], dim: int) -> list[float]:
    if isinstance(raw, dict):
        lower_map = {str(k).lower(): float(v) for k, v in raw.items()}
        coords = [lower_map.get(str(a).lower(), 0.0) for a in attributes]
    else:
        coords = [float(v) for v in list(raw or [])]
    if len(coords) != dim:
        raise ValueError(
            f"hidden utility length {len(coords)} does not match attribute dimension {dim}"
        )
    total = sum(coords)
    if total <= 0:
        raise ValueError("hidden utility must contain a positive weight")
    return [v / total for v in coords]


def _attrs_of(meta: dict) -> list[str]:
    if meta.get("attributes"):
        return [str(a) for a in meta["attributes"]]
    cores = list(meta.get("selected_core_attributes") or meta.get("core_attrs") or [])
    sups = list(meta.get("selected_supplement_attributes") or meta.get("extra_attrs") or [])
    return [str(a) for a in cores + sups]


def _load_completed_run(model_run_id: str) -> dict:
    from structure import training_run_registry as trr

    meta = trr.get_run(model_run_id)
    if not meta:
        raise FileNotFoundError(f"model run not found: {model_run_id}")
    if meta.get("status") != "completed":
        raise ValueError(f"model run {model_run_id} status is {meta.get('status')}")
    if not trr.resolve_checkpoint_path(meta):
        raise FileNotFoundError(f"checkpoint missing for {model_run_id}")
    return meta


def _cfg_for(meta: dict) -> dict:
    import main as main_mod

    return main_mod._cfg_from_model_run(meta)


def _check_pair(aa_meta: dict, ea_meta: dict, cfg_aa: dict, cfg_ea: dict) -> None:
    if str(aa_meta.get("algorithm") or "AA").upper() != "AA":
        raise ValueError("aa_model_run_id must be an AA run")
    if str(ea_meta.get("algorithm") or "").upper() != "EA":
        raise ValueError("ea_model_run_id must be an EA run")
    if cfg_aa.get("config_id") != cfg_ea.get("config_id"):
        raise ValueError(
            f"config_id mismatch: {cfg_aa.get('config_id')} vs {cfg_ea.get('config_id')}"
        )
    if str(cfg_aa.get("norm_file")) != str(cfg_ea.get("norm_file")):
        raise ValueError("the two runs resolve to different candidate pools")
    if abs(float(aa_meta.get("epsilon")) - float(ea_meta.get("epsilon"))) > 1e-9:
        raise ValueError("epsilon differs between the AA and EA runs")
    pool_aa = aa_meta.get("enhanced_pool_id")
    pool_ea = ea_meta.get("enhanced_pool_id")
    if pool_aa and pool_ea and pool_aa != pool_ea:
        raise ValueError(
            f"enhanced pool mismatch: {pool_aa} vs {pool_ea}"
        )
    if _attrs_of(aa_meta) and _attrs_of(ea_meta) and _attrs_of(aa_meta) != _attrs_of(ea_meta):
        raise ValueError("attribute lists differ between the AA and EA runs")


def theoretical_guarantee(algorithm: str, termination_code: str) -> dict:
    """Display state for the paper stop. Forced stops still have an actual regret ratio."""
    algorithm = str(algorithm or "").upper()
    code = str(termination_code or "")
    if algorithm == "EA" and code == "lemma6_terminal":
        return {"guarantee_code": "epsilon_regret", "guarantee_label": "ε-regret guarantee"}
    if algorithm == "AA" and code == "epsilon_met":
        return {
            "guarantee_code": "lemma9_approximation",
            "guarantee_label": "Approximation bound (Lemma 9)",
        }
    return {
        "guarantee_code": "forced",
        "guarantee_label": "Forced termination — no certified bound",
    }


def _summary_from_trace(trace: dict) -> dict:
    algo = trace.get("algorithm_trace") or {}
    return {
        "algorithm": trace.get("algorithm"),
        "model_run_id": trace.get("model_run_id"),
        "interaction_rounds": algo.get("interaction_rounds"),
        "termination_reason": algo.get("termination_reason"),
        "termination_code": algo.get("termination_code"),
        **theoretical_guarantee(trace.get("algorithm"), algo.get("termination_code")),
        "final_recommendation_id": algo.get("final_recommendation_id"),
        "final_recommendation_coord": algo.get("final_recommendation_coord"),
        "true_utility": algo.get("true_utility"),
        "best_utility": algo.get("best_utility"),
        "best_id": algo.get("best_id"),
        "actual_regret_ratio": algo.get("actual_regret_ratio"),
        "actual_regret_ratio_definition": algo.get("actual_regret_ratio_definition"),
        "maximum_regret_history": algo.get("maximum_regret_history") or [],
        "maximum_regret_protocol": algo.get("maximum_regret_protocol"),
        "distance_history": algo.get("distance_history") or [],
        "elapsed_sec": algo.get("elapsed_sec"),
        "elapsed_boundary": algo.get("elapsed_boundary"),
    }


def prepare_experiment(aa_model_run_id: str, ea_model_run_id: str, hidden_utility, order) -> dict:
    order = [str(a).upper() for a in (order or ["AA", "EA"])]
    if sorted(order) != ["AA", "EA"]:
        raise ValueError("order must be a permutation of AA and EA")
    aa_meta = _load_completed_run(aa_model_run_id)
    ea_meta = _load_completed_run(ea_model_run_id)
    cfg_aa = _cfg_for(aa_meta)
    cfg_ea = _cfg_for(ea_meta)
    _check_pair(aa_meta, ea_meta, cfg_aa, cfg_ea)
    import main as main_mod

    _dataset, pset = main_mod._load_pset_from_cfg(cfg_aa)
    attributes = list(getattr(pset, "attributes", None) or _attrs_of(aa_meta))
    dim = pset.points[0].dim
    coords = _normalize_utility(hidden_utility, attributes, dim)
    from ea_shared import format_attr_labels

    experiment_id = "cmp_" + uuid.uuid4().hex[:10]
    meta = {
        "experiment_id": experiment_id,
        "status": "created",
        "phase": "created",
        "current_algorithm": None,
        "progress_round": 0,
        "order": order,
        "completed_algorithms": [],
        "error": None,
        "shared": {
            "config_id": cfg_aa.get("config_id"),
            "enhanced_pool_id": aa_meta.get("enhanced_pool_id") or ea_meta.get("enhanced_pool_id"),
            "epsilon": float(aa_meta.get("epsilon")),
            "attributes": attributes,
            "attribute_labels": format_attr_labels(attributes),
            "hidden_utility": coords,
            "aa_model_run_id": aa_model_run_id,
            "ea_model_run_id": ea_model_run_id,
            "candidate_pool_size": len(pset.points),
            "tie_break": TIE_BREAK,
            "tie_break_note": TIE_BREAK_NOTE,
            "elapsed_boundary": ELAPSED_BOUNDARY,
            "maximum_regret_protocol": MAX_REGRET_PROTOCOL,
            "ea_action_pool_note": EA_ACTION_POOL_NOTE,
        },
        "arms": {},
    }
    (experiments_root() / experiment_id).mkdir(parents=True, exist_ok=True)
    _write_meta(experiment_id, meta)
    return meta


def _run_coro(coro):
    """Run an async inference call from a worker thread.

    The preprocess API already lives inside the websockets asyncio process.
    Nested ``asyncio.run`` on Windows Proactor loops can raise
    ``OSError: [Errno 22] Invalid argument``. Use a fresh Selector loop instead.
    """
    import asyncio

    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:
            pass
        loop.close()
        asyncio.set_event_loop(None)


def _run_one(experiment_id: str, algorithm: str) -> None:
    import highRL
    import lowRL
    import main as main_mod

    meta = read_meta(experiment_id)
    if not meta:
        raise FileNotFoundError(experiment_id)
    shared = meta["shared"]
    run_id = shared["aa_model_run_id"] if algorithm == "AA" else shared["ea_model_run_id"]
    run_meta = _load_completed_run(run_id)
    cfg = _cfg_for(run_meta)
    # Relative model / dataset paths in highRL/lowRL resolve against CWD.
    prev_cwd = os.getcwd()
    os.chdir(_PROJECT_ROOT)
    try:
        dataset_name, pset = main_mod._load_pset_from_cfg(cfg)
        dim = pset.points[0].dim
        u = Point(dim)
        u.coord = list(shared["hidden_utility"])
        _update_meta(
            experiment_id,
            status="running",
            phase="loading_model",
            current_algorithm=algorithm,
            progress_round=0,
            error=None,
        )

        def on_note(phase: str) -> None:
            # Reset round when entering a new arm phase; otherwise the previous
            # arm's final round (e.g. AA=3) stays visible while EA starts.
            _update_meta(
                experiment_id,
                phase=phase,
                current_algorithm=algorithm,
                progress_round=0,
            )

        def on_round(n: int) -> None:
            _update_meta(experiment_id, phase="interacting", progress_round=n, current_algorithm=algorithm)

        recorder = ArmRecorder(on_round=on_round, on_note=on_note)
        provider = make_choice_provider(u)
        started = time.perf_counter()
        if algorithm == "EA":
            _run_coro(
                lowRL.lowRL(
                    pset, u, float(run_meta["epsilon"]), dataset_name, False,
                    int(run_meta["epochs"]), int(run_meta["action_space"]),
                    None, experiment_id, provider, recorder,
                )
            )
        else:
            _run_coro(
                highRL.highRL(
                    pset, u, float(run_meta["epsilon"]), dataset_name, False,
                    int(run_meta["epochs"]), int(run_meta["action_space"]),
                    None, experiment_id, provider, recorder,
                )
            )
        elapsed = time.perf_counter() - started
        final = recorder.snapshots.get("final") or {}
        result_id = final.get("result_id")
        if result_id is None:
            raise RuntimeError(f"{algorithm} finished without a recommendation")
        metrics = evaluate_recorded_arm(u, pset, final, recorder.snapshots.get("rounds") or [])
        algorithm_trace = {
            "rounds": recorder.decisions,
            "interaction_rounds": int(final.get("interaction_rounds") or len(recorder.decisions)),
            "termination_code": final.get("stop_reason_code"),
            "termination_reason": (final.get("final_credibility") or {}).get("stop_reason"),
            "final_recommendation_id": int(result_id),
            "final_recommendation_coord": final.get("data_group_1"),
            "distance_history": final.get("distance_history") or [],
            "elapsed_sec": elapsed,
            "elapsed_boundary": ELAPSED_BOUNDARY,
            "tie_break": TIE_BREAK,
            **metrics,
        }
        payload = {
            "algorithm": algorithm,
            "model_run_id": run_id,
            "algorithm_trace": algorithm_trace,
            "visualization_snapshots": recorder.snapshots,
        }
        _atomic_write(_arm_path(experiment_id, algorithm), payload)
        current = read_meta(experiment_id) or {}
        completed = list(current.get("completed_algorithms") or [])
        if algorithm not in completed:
            completed.append(algorithm)
        order = current.get("order") or []
        done = len(completed) >= len(order)
        arms = dict(current.get("arms") or {})
        arms[algorithm] = _summary_from_trace(payload)
        _update_meta(
            experiment_id,
            status="completed" if done else "arm_ready",
            phase="completed" if done else "arm_ready",
            current_algorithm=algorithm,
            progress_round=algorithm_trace["interaction_rounds"],
            completed_algorithms=completed,
            arms=arms,
            error=None,
        )
    finally:
        try:
            os.chdir(prev_cwd)
        except Exception:
            pass


def _guarded(experiment_id: str, algorithm: str) -> None:
    try:
        _run_one(experiment_id, algorithm)
    except Exception as exc:
        detail = f"{exc}\n{traceback.format_exc()}"
        _update_meta(experiment_id, status="failed", phase="failed", error=detail[:4000])
    finally:
        if _RUN_LOCK.locked():
            _RUN_LOCK.release()


def start_first(experiment_id: str) -> dict:
    meta = read_meta(experiment_id)
    if not meta:
        raise FileNotFoundError(experiment_id)
    if meta.get("status") not in ("created",):
        raise ValueError(f"experiment status is {meta.get('status')}")
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("another comparison experiment is still computing")
    algorithm = meta["order"][0]
    _update_meta(
        experiment_id,
        status="running",
        phase="loading_model",
        current_algorithm=algorithm,
        progress_round=0,
        error=None,
    )
    threading.Thread(target=_guarded, args=(experiment_id, algorithm), daemon=True).start()
    return read_meta(experiment_id)


def start_next(experiment_id: str) -> dict:
    meta = read_meta(experiment_id)
    if not meta:
        raise FileNotFoundError(experiment_id)
    if meta.get("status") != "arm_ready":
        raise ValueError(f"experiment status is {meta.get('status')}")
    remaining = [a for a in meta.get("order") or [] if a not in (meta.get("completed_algorithms") or [])]
    if not remaining:
        raise ValueError("both algorithms have already completed")
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("another comparison experiment is still computing")
    algorithm = remaining[0]
    _update_meta(
        experiment_id,
        status="running",
        phase="loading_model",
        current_algorithm=algorithm,
        progress_round=0,
        error=None,
    )
    threading.Thread(target=_guarded, args=(experiment_id, algorithm), daemon=True).start()
    return read_meta(experiment_id)


def read_arm(experiment_id: str, algorithm: str) -> dict | None:
    path = _arm_path(experiment_id, algorithm.upper())
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
