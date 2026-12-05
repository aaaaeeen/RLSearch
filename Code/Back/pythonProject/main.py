from __future__ import annotations

import asyncio
import json
import sys
import uuid

# Windows consoles often default to GBK; LLM text may contain £ / other Unicode.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import websockets

import highRL
import highRL_Train
import lowRL
import lowRL_Train
from ea_shared import format_attr_labels, model_basename_high, model_basename_low
from structure.dataset_catalog import get_catalog, resolve_from_ui_params
from structure.attribute_recommend import recommend_supplements
from structure.dataset_config import DEFAULT_CONFIG_ID, load_dataset_config, model_dataset_token
from structure.point import Point
from structure.point_set import PointSet


def _load_pset_from_cfg(cfg):
    dataset_token = model_dataset_token(cfg["config_id"])
    pset = PointSet(cfg["norm_file"], org_filename=cfg["org_file"])
    for i in range(len(pset.points)):
        pset.points[i].id = i
    attrs = list(cfg.get("attributes") or cfg.get("selected_attributes") or [])
    pset.attributes = attrs
    pset.higher_better = dict(cfg.get("higher_better") or {})
    return dataset_token, pset


def _resolve_cfg(data, params):
    """Resolve dataset config from explicit config_id or brand/n/extras UI fields."""
    if not isinstance(params, dict):
        params = {}
    merged = dict(params)
    if data.get("config_id") and "config_id" not in merged:
        merged["config_id"] = data.get("config_id")
    if data.get("brand_id") and "brand_id" not in merged:
        merged["brand_id"] = data.get("brand_id")
    # Prefer UI composition when brand_id present
    if merged.get("brand_id") or merged.get("use_legacy_car") or merged.get("config_id"):
        return resolve_from_ui_params(merged)
    return load_dataset_config(merged.get("config_id"))


def _load_model_run(model_run_id: str) -> dict:
    from structure import training_run_registry as trr

    meta = trr.get_run(model_run_id)
    if not meta:
        raise FileNotFoundError(f"model run not found: {model_run_id}")
    return meta


def _cfg_from_model_run(meta: dict) -> dict:
    """Load the exact candidate set recorded when this model was trained."""
    config_id = meta.get("config_id")
    if not config_id:
        raise ValueError(f"model run {meta.get('model_run_id')} missing config_id")
    if meta.get("use_legacy_car") or config_id == "car":
        return load_dataset_config("car")
    return load_dataset_config(config_id)


def _finalize_training_run(model_run_id: str | None, status: str, *, meta_seed: dict | None = None):
    if not model_run_id:
        return
    try:
        from structure import training_run_registry as trr

        fields = {}
        seed = meta_seed or trr.read_meta(model_run_id) or {}
        if status == trr.STATUS_COMPLETED:
            ckpt_rel = trr.expected_checkpoint_rel(
                config_id=str(seed.get("config_id") or ""),
                algorithm=str(seed.get("algorithm") or "AA"),
                epsilon=float(seed.get("epsilon")),
                epochs=int(seed.get("epochs")),
                action_space=int(seed.get("action_space")),
            )
            fields["checkpoint_path"] = ckpt_rel
            fields["algorithm_input_path"] = f"algorithm_input/{seed['config_id']}"
            resolved = trr.resolve_checkpoint_path({**seed, "checkpoint_path": ckpt_rel})
            fields["checkpoint_available"] = bool(resolved)
        trr.set_status(model_run_id, status, **fields)
    except Exception as e:
        print(f"[train] failed to update model run {model_run_id}: {e}")


async def user_study(websocket, session_id):

    response = await websocket.recv()
    data = json.loads(response)

    print(data)

    if data.get("type") == "catalog":
        await websocket.send(json.dumps(get_catalog()))
        await websocket.close(code=1000, reason="Catalog sent")
        return

    if data.get("type") == "recommend_attributes":
        sliders = data.get("sliders") or data.get("weights") or {}
        top_k = int(data.get("top_k") or 3)
        enhanced_pool_id = data.get("enhanced_pool_id") or data.get("enhanced_run_id")
        dataset_id = data.get("dataset_id") or "ukaudi"
        try:
            catalog = None
            core_attributes = None
            catalog_path = None
            legacy_fallback = False
            if enhanced_pool_id:
                from structure.core_attr_snapshot import get_query_config_attrs
                from pathlib import Path as _Path

                qca = get_query_config_attrs(dataset_id, str(enhanced_pool_id))
                core_attributes = qca.get("selected_core_attributes")
                catalog = qca.get("attribute_catalog")
                legacy_fallback = bool(qca.get("legacy_fallback"))
                if qca.get("attribute_catalog_file"):
                    catalog_path = _Path(qca["attribute_catalog_file"])
            result = recommend_supplements(
                sliders=sliders,
                top_k=top_k,
                catalog=catalog,
                core_attributes=core_attributes,
                catalog_path=catalog_path if catalog is None else None,
            )
            if enhanced_pool_id:
                result["enhanced_pool_id"] = enhanced_pool_id
                result["legacy_fallback"] = legacy_fallback
            await websocket.send(json.dumps(result, ensure_ascii=False))
        except Exception as e:
            await websocket.send(json.dumps({
                "type": "attribute_recommend_error",
                "message": str(e),
            }))
        await websocket.close(code=1000, reason="Recommend sent")
        return

    if data.get("type") == "training":
        params = data.get("params", {})
        gamma = params.get("gamma", 0.80)
        epsilonTrain = params.get("epsilonTrain", 0.5)
        alpha = params.get("alpha", 0.05)
        maxMemorySize = params.get("maxMemorySize", 5000)
        batch_size = params.get("batchSize", 64)
        action_space_size = params.get("actionSpaceSize", 5)
        training_size = params.get("trainingSize", 1000)
        epsilon = params.get("threshold", 0.1)
        algorithm = params.get("algorithm", "AA")
        model_run_id = params.get("model_run_id") or data.get("model_run_id")

        try:
            if model_run_id:
                run_meta = _load_model_run(str(model_run_id))
                cfg = _cfg_from_model_run(run_meta)
                # Prefer hyperparams recorded on the run when present
                if run_meta.get("epsilon") is not None:
                    epsilon = float(run_meta["epsilon"])
                if run_meta.get("epochs") is not None:
                    training_size = int(run_meta["epochs"])
                if run_meta.get("action_space") is not None:
                    action_space_size = int(run_meta["action_space"])
                if run_meta.get("algorithm"):
                    algorithm = run_meta["algorithm"]
                from structure import training_run_registry as trr

                trr.set_status(
                    str(model_run_id),
                    trr.STATUS_RUNNING,
                    config_id=cfg.get("config_id"),
                    algorithm=algorithm,
                    epsilon=epsilon,
                    epochs=training_size,
                    action_space=action_space_size,
                )
            else:
                cfg = _resolve_cfg(data, params)
        except Exception as e:
            _finalize_training_run(model_run_id, "failed")
            await websocket.send(json.dumps({
                "type": "training_error",
                "message": f"Dataset config failed: {e}",
                "model_run_id": model_run_id,
            }))
            await websocket.close(code=1000, reason="Bad dataset config")
            return

        dataset_name, pset = _load_pset_from_cfg(cfg)
        dim = pset.points[0].dim
        print(
            f"[train] model_run={model_run_id} config_id={cfg['config_id']} "
            f"dim={dim} attrs={cfg.get('attributes')} norm={cfg['norm_file']}"
        )
        await websocket.send(json.dumps({
            "type": "dataset_ready",
            "config_id": cfg["config_id"],
            "model_run_id": model_run_id,
            "dim": dim,
            "attributes": cfg.get("attributes"),
            "attribute_labels": format_attr_labels(cfg.get("attributes") or []),
        }))

        u = Point(dim)
        default_u = [1.0 / dim] * dim
        raw_u = params.get("utility_vector", default_u)
        attrs = cfg.get("attributes") or []
        if isinstance(raw_u, dict):
            lower_map = {str(k).lower(): float(v) for k, v in raw_u.items()}
            u.coord = [lower_map.get(str(a).lower(), 0.0) for a in attrs] if attrs else default_u
        else:
            u.coord = list(raw_u)
        if len(u.coord) != dim:
            u.coord = default_u
        summ = sum(float(u.coord[i]) for i in range(dim)) or 1.0
        for i in range(dim):
            u.coord[i] = float(u.coord[i]) / summ

        train_status = "failed"
        try:
            if algorithm == "EA":
                train_status = await lowRL_Train.lowRL_Train(
                    pset, u, epsilon, dataset_name, True, training_size, action_space_size,
                    gamma, epsilonTrain, alpha, maxMemorySize, batch_size, websocket, session_id
                ) or "completed"
            else:
                train_status = await highRL_Train.highRL_Train(
                    pset, u, epsilon, dataset_name, True, training_size, action_space_size,
                    gamma, epsilonTrain, alpha, maxMemorySize, batch_size, websocket, session_id
                ) or "completed"
        except Exception as e:
            print(f"[train] error: {e}")
            train_status = "failed"
            try:
                await websocket.send(json.dumps({
                    "type": "training_error",
                    "message": str(e),
                    "model_run_id": model_run_id,
                }))
            except Exception:
                pass

        final_status = (
            "completed"
            if train_status == "completed"
            else ("cancelled" if train_status == "stopped" else "failed")
        )
        seed = {
            "config_id": cfg.get("config_id"),
            "algorithm": algorithm,
            "epsilon": epsilon,
            "epochs": training_size,
            "action_space": action_space_size,
        }
        _finalize_training_run(model_run_id, final_status, meta_seed=seed)
        try:
            await websocket.send(json.dumps({
                "type": "training_finished",
                "status": final_status,
                "model_run_id": model_run_id,
                "config_id": cfg.get("config_id"),
            }))
        except Exception as e:
            print(f"[train] could not send training_finished: {e}")

    elif data.get("type") == "inference":
        algorithm = data.get("algorithm", "AA")
        inf_params = data.get("params")
        if not isinstance(inf_params, dict):
            inf_params = {}
        model_run_id = (
            inf_params.get("model_run_id")
            or data.get("model_run_id")
        )
        run_meta = None

        try:
            if model_run_id:
                run_meta = _load_model_run(str(model_run_id))
                if run_meta.get("status") and run_meta.get("status") != "completed":
                    raise RuntimeError(
                        f"model run {model_run_id} status is {run_meta.get('status')}; "
                        "only completed runs can be used for inference"
                    )
                cfg = _cfg_from_model_run(run_meta)
                algorithm = run_meta.get("algorithm") or algorithm
                infer_epsilon = float(run_meta.get("epsilon"))
                infer_trainning_size = int(run_meta.get("epochs"))
                infer_action_size = int(run_meta.get("action_space"))
                from structure import training_run_registry as trr

                ckpt = trr.resolve_checkpoint_path(run_meta)
                if not ckpt:
                    raise FileNotFoundError(
                        f"Checkpoint missing for model run {model_run_id}: "
                        f"{run_meta.get('checkpoint_path')}"
                    )
            else:
                # Legacy fallback: UI-composed config (not the default path)
                threshold_raw = inf_params.get("threshold", data.get("threshold", 0.25))
                training_raw = inf_params.get("trainingSize", data.get("trainingSize", 1000))
                action_raw = inf_params.get("actionSpaceSize", data.get("actionSpaceSize", 5))
                infer_epsilon = float(threshold_raw)
                infer_trainning_size = int(training_raw)
                infer_action_size = int(action_raw)
                cfg = _resolve_cfg(data, inf_params)
                print("[infer] WARNING: legacy inference without model_run_id")
        except (TypeError, ValueError) as e:
            await websocket.send(
                json.dumps(
                    {
                        "type": "inference_error",
                        "message": f"Invalid inference parameters: {e}",
                    }
                )
            )
            await websocket.close(code=1000, reason="Bad inference params")
            return
        except Exception as e:
            await websocket.send(
                json.dumps(
                    {
                        "type": "inference_error",
                        "message": f"Failed to load model run / config: {e}",
                        "model_run_id": model_run_id,
                    }
                )
            )
            await websocket.close(code=1000, reason="Bad model run")
            return

        try:
            dataset_name, pset = _load_pset_from_cfg(cfg)
            dim = pset.points[0].dim
            print(
                f"[infer] model_run={model_run_id} config_id={cfg['config_id']} "
                f"dim={dim} attrs={cfg.get('attributes')} norm={cfg['norm_file']}"
            )
            await websocket.send(json.dumps({
                "type": "dataset_ready",
                "config_id": cfg["config_id"],
                "model_run_id": model_run_id,
                "dim": dim,
                "attributes": cfg.get("attributes"),
                "attribute_labels": format_attr_labels(cfg.get("attributes") or []),
                "algorithm": algorithm,
                "epsilon": infer_epsilon,
                "epochs": infer_trainning_size,
                "action_space": infer_action_size,
            }))
            u = Point(dim)

            if algorithm == "EA":
                await lowRL.lowRL(
                    pset, u, infer_epsilon, dataset_name, False, infer_trainning_size, infer_action_size, websocket, session_id
                )
            else:
                await highRL.highRL(
                    pset, u, infer_epsilon, dataset_name, False, infer_trainning_size, infer_action_size, websocket, session_id
                )
        except FileNotFoundError as e:
            try:
                dataset_name = model_dataset_token(cfg["config_id"])
            except Exception:
                dataset_name = DEFAULT_CONFIG_ID
            bn = (
                model_basename_low(dataset_name, infer_epsilon, infer_trainning_size, infer_action_size)
                if algorithm == "EA"
                else model_basename_high(dataset_name, infer_epsilon, infer_trainning_size, infer_action_size)
            )
            sub = "low_model" if algorithm == "EA" else "high_model"
            msg = (
                "No trained model matches the selected model run, or the dataset config is missing. "
                "Select a completed training run whose checkpoint exists.\n"
                f"model_run_id={model_run_id}\n"
                f"Expected weights: {bn} (pythonProject root or models/{sub}/).\n"
                f"{e}"
            )
            await websocket.send(json.dumps({
                "type": "inference_error",
                "message": msg,
                "model_run_id": model_run_id,
            }))
        except Exception as e:
            await websocket.send(
                json.dumps(
                    {
                        "type": "inference_error",
                        "message": f"Inference failed to start: {e}",
                        "model_run_id": model_run_id,
                    }
                )
            )

    await websocket.close(code=1000, reason="Task completed")


async def handler(websocket):
    session_id = str(uuid.uuid4())
    print(f"Client connected with session ID: {session_id}")
    try:
        await user_study(websocket, session_id)
    except websockets.ConnectionClosed:
        print("Connection closed")
    except Exception as e:
        print(f"Error: {e}")


async def main():
    try:
        from preprocess_api import start_preprocess_api

        start_preprocess_api(8001)
    except Exception as e:
        print(f"Preprocess API failed to start: {e}")

    # EA epochs can block the event loop for >60s (Lemma-6 / PR sampling).
    # Raise ping timeout so keepalive does not kill training mid-epoch.
    async with websockets.serve(
        handler,
        "localhost",
        8000,
        ping_interval=20,
        ping_timeout=300,
        max_size=16 * 1024 * 1024,
    ):
        print("Server started at ws://localhost:8000")
        try:
            asyncio_cfg = load_dataset_config(None)
            print(f"Default dataset config_id={asyncio_cfg['config_id']} dim={asyncio_cfg['dim']}")
        except Exception as e:
            print(f"Default dataset config not ready yet: {e}")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
