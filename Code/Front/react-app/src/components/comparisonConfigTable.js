/** Group training runs into fair AA/EA comparison rows. */

function attrsOf(run) {
    if (!run) return [];
    if (run.attributes && run.attributes.length) return run.attributes.map(String);
    return [
        ...(run.selected_core_attributes || []),
        ...(run.selected_supplement_attributes || []),
    ].map(String);
}

function poolModeOf(run) {
    return String(run.candidate_pool_strategy || run.pool_mode || "near_skyline");
}

function algorithmInputKey(run) {
    if (run.algorithm_input_path) return String(run.algorithm_input_path);
    if (run.config_id) return `algorithm_input/${run.config_id}`;
    return "";
}

/** Shared fields that make AA and EA comparable. Epochs and action space stay in the key
 *  only when both sides were trained with those values; a missing side uses the row template. */
export function comparisonSignature(run) {
    const attrs = attrsOf(run).map((a) => a.toLowerCase()).sort();
    return [
        run.enhanced_pool_id || "",
        run.config_id || "",
        algorithmInputKey(run),
        attrs.join(","),
        poolModeOf(run),
        String(run.sample_n != null ? run.sample_n : ""),
        String(run.seed != null ? run.seed : ""),
        String(run.epsilon != null ? Number(run.epsilon) : ""),
        String(run.epochs != null ? run.epochs : ""),
        String(run.action_space != null ? run.action_space : ""),
        run.use_legacy_car ? "legacy" : "pool",
    ].join("|");
}

function strategyLabel(mode) {
    const m = String(mode || "");
    if (m === "strict" || m === "strict_skyline") return "Strict skyline";
    return "Near-skyline";
}

function statusKind(run) {
    if (!run) return "missing";
    const status = String(run.status || "").toLowerCase();
    if (status === "completed" && run.checkpoint_available !== false) return "completed";
    if (status === "running" || status === "pending") return "running";
    if (status === "failed" || status === "cancelled") return "failed";
    if (status === "completed" && run.checkpoint_available === false) return "incompatible";
    return status || "missing";
}

function pickArm(runs) {
    if (!runs || !runs.length) return null;
    const rank = (run) => {
        const kind = statusKind(run);
        if (kind === "completed") return 0;
        if (kind === "running") return 1;
        if (kind === "failed") return 2;
        return 3;
    };
    return [...runs].sort((a, b) => {
        const d = rank(a) - rank(b);
        if (d !== 0) return d;
        return String(b.updated_at || b.created_at || "").localeCompare(
            String(a.updated_at || a.created_at || "")
        );
    })[0];
}

function armView(run) {
    const kind = statusKind(run);
    return {
        kind,
        run,
        model_run_id: run ? run.model_run_id : null,
        status: run ? run.status : null,
        label:
            kind === "completed"
                ? "Completed"
                : kind === "running"
                  ? "Running"
                  : kind === "failed"
                    ? "Failed"
                    : kind === "incompatible"
                      ? "Incompatible"
                      : null,
    };
}

export function buildTrainingPrefill(row, algorithm) {
    const source = (row.aa && row.aa.run) || (row.ea && row.ea.run) || row.template || {};
    const cores = source.selected_core_attributes || [];
    const extras = source.selected_supplement_attributes || [];
    const attributes = attrsOf(source);
    return {
        algorithm: algorithm === "EA" ? "EA" : "AA",
        enhanced_pool_id: source.enhanced_pool_id || row.enhanced_pool_id,
        config_id: source.config_id || row.config_id,
        algorithm_input_path: algorithmInputKey(source),
        dataset_id: source.dataset_id || "ukaudi",
        brand_id: source.brand_id || "audi",
        brand: source.brand,
        sample_n: source.sample_n,
        seed: source.seed,
        candidate_pool_strategy: poolModeOf(source),
        pool_mode: poolModeOf(source),
        pool_target: source.pool_target,
        pool_multiplier: source.pool_multiplier,
        selected_core_attributes: cores,
        selected_supplement_attributes: extras,
        attributes,
        preference_directions: source.preference_directions || {},
        epsilon: source.epsilon,
        epochs: source.epochs,
        action_space: source.action_space,
        use_legacy_car: !!source.use_legacy_car,
        signature: row.signature,
        signature_label: row.config_id,
    };
}

export function groupComparisonConfigs(trainingRuns, enhancedPools, { readyOnly = false } = {}) {
    const poolKey = (dataset, id) => JSON.stringify([dataset || "ukaudi", id || ""]);
    const bySig = new Map();
    (trainingRuns || []).forEach((run) => {
        if (!run || !run.config_id) return;
        const sig = comparisonSignature(run);
        if (!bySig.has(sig)) {
            bySig.set(sig, {
                signature: sig,
                enhanced_pool_id: run.enhanced_pool_id || "",
                config_id: run.config_id,
                attributes: attrsOf(run),
                sample_n: run.sample_n,
                seed: run.seed,
                epsilon: run.epsilon,
                epochs: run.epochs,
                action_space: run.action_space,
                pool_mode: poolModeOf(run),
                pool_target: run.pool_target,
            algorithm_input_path: algorithmInputKey(run),
            coreAttributes: [],
            supplementAttributes: [],
            aaRuns: [],
                eaRuns: [],
                template: run,
            });
        }
        const bucket = bySig.get(sig);
        const alg = String(run.algorithm || "AA").toUpperCase();
        if (alg === "EA") bucket.eaRuns.push(run);
        else bucket.aaRuns.push(run);
        if (!(bucket.coreAttributes || []).length && !(bucket.supplementAttributes || []).length) {
            bucket.coreAttributes = (
                run.selected_core_attributes ||
                run.core_attrs ||
                []
            ).map(String);
            bucket.supplementAttributes = (
                run.selected_supplement_attributes ||
                run.extra_attrs ||
                []
            ).map(String);
        }
    });

    const rows = Array.from(bySig.values()).map((bucket) => {
        const aa = armView(pickArm(bucket.aaRuns));
        const ea = armView(pickArm(bucket.eaRuns));
        const ready = aa.kind === "completed" && ea.kind === "completed";
        return {
            ...bucket,
            aa,
            ea,
            ready,
            attrCount: (bucket.attributes || []).length,
            coreAttributes: bucket.coreAttributes || [],
            supplementAttributes: bucket.supplementAttributes || [],
            candidateLabel: `${strategyLabel(bucket.pool_mode)} / ${bucket.sample_n != null ? bucket.sample_n : "—"}`,
            paramsLabel: `ε=${bucket.epsilon != null ? bucket.epsilon : "—"} · Seed=${bucket.seed != null ? bucket.seed : "—"} · Epochs=${bucket.epochs != null ? bucket.epochs : "—"} · Actions=${bucket.action_space != null ? bucket.action_space : "—"}`,
        };
    });

    const filtered = readyOnly ? rows.filter((row) => row.ready) : rows;
    const poolMeta = new Map();
    (enhancedPools || []).forEach((pool) => {
        poolMeta.set(poolKey(pool.dataset_id, pool.id), pool);
    });
    filtered.forEach((row) => {
        const dataset = row.template.dataset_id;
        const key = poolKey(dataset, row.enhanced_pool_id);
        if (!poolMeta.has(key)) {
            poolMeta.set(key, {
                id: row.enhanced_pool_id,
                display_name: row.enhanced_pool_id,
                dataset_id: dataset,
                created_at: null,
            });
        }
    });

    const groups = Array.from(poolMeta.entries())
        .map(([key, pool]) => {
            const groupRows = filtered
                .filter((row) => poolKey(row.template.dataset_id, row.enhanced_pool_id) === key)
                .sort((a, b) => {
                    if (a.ready !== b.ready) return a.ready ? -1 : 1;
                    return String(b.config_id).localeCompare(String(a.config_id));
                });
            return {
                key,
                pool_id: pool.id,
                display_name: pool.display_name || pool.id,
                created_at: pool.created_at,
                updated_at: pool.updated_at || pool.created_at,
                dataset_label: pool.dataset_label || pool.dataset_id || "ukaudi",
                rows: groupRows,
                readyCount: groupRows.filter((row) => row.ready).length,
            };
        })
        .filter((group) => group.rows.length > 0)
        .sort((a, b) => String(b.updated_at || b.created_at || "").localeCompare(String(a.updated_at || a.created_at || "")));

    return { groups, rows: filtered };
}

export function formatPoolUpdated(value) {
    if (!value) return "—";
    const d = new Date(value);
    if (Number.isNaN(d.getTime())) return String(value);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}
