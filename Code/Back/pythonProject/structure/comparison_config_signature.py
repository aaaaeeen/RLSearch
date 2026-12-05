"""Shared-configuration key used to place AA and EA on one comparison row."""


def _attrs(run: dict) -> list[str]:
    raw = run.get("attributes") or []
    if not raw:
        raw = list(run.get("selected_core_attributes") or []) + list(
            run.get("selected_supplement_attributes") or []
        )
    return sorted(str(a).lower() for a in raw)


def comparison_signature(run: dict) -> str:
    mode = run.get("candidate_pool_strategy") or run.get("pool_mode") or "near_skyline"
    algorithm_input = run.get("algorithm_input_path") or (
        f"algorithm_input/{run.get('config_id')}" if run.get("config_id") else ""
    )
    return "|".join(
        [
            str(run.get("enhanced_pool_id") or ""),
            str(run.get("config_id") or ""),
            str(algorithm_input),
            ",".join(_attrs(run)),
            str(mode),
            str(run.get("sample_n") if run.get("sample_n") is not None else ""),
            str(run.get("seed") if run.get("seed") is not None else ""),
            str(run.get("epsilon") if run.get("epsilon") is not None else ""),
            str(run.get("epochs") if run.get("epochs") is not None else ""),
            str(run.get("action_space") if run.get("action_space") is not None else ""),
            "legacy" if run.get("use_legacy_car") else "pool",
        ]
    )
