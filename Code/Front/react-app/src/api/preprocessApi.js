/** Prepare Data HTTP API (Flask sidecar on :8001). */
export const PREPROCESS_BASE =
    (typeof window !== "undefined" && window.PREPROCESS_API_BASE) ||
    "http://127.0.0.1:8001";

async function req(path, options) {
    const res = await fetch(`${PREPROCESS_BASE}${path}`, {
        ...options,
        headers: {
            "Content-Type": "application/json",
            ...((options && options.headers) || {}),
        },
    });
    let body = null;
    try {
        body = await res.json();
    } catch (e) {
        body = null;
    }
    if (!res.ok) {
        const msg = (body && body.error) || `HTTP ${res.status}`;
        throw new Error(msg);
    }
    return body;
}

export function fetchHealth() {
    return req("/preprocess/health");
}

export function fetchTasks() {
    return req("/preprocess/tasks");
}

export function fetchTask(taskId) {
    return req(`/preprocess/tasks/${taskId}`);
}

export function fetchTaskLogs(taskId, tail = 200) {
    return req(`/preprocess/tasks/${taskId}/logs?tail=${tail}`);
}

export function createTask(kind, params, datasetId = "ukaudi") {
    return req("/preprocess/tasks", {
        method: "POST",
        body: JSON.stringify({ kind, params, dataset_id: datasetId }),
    });
}

export function cancelTask(taskId) {
    return req(`/preprocess/tasks/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
        body: JSON.stringify({}),
    });
}

export function fetchDatasets() {
    return req("/preprocess/datasets");
}

/** Custom Dataset Upload V1 — multipart file (do not set JSON Content-Type). */
export async function createDatasetUpload(file) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${PREPROCESS_BASE}/preprocess/datasets/uploads`, {
        method: "POST",
        body: form,
    });
    let body = null;
    try {
        body = await res.json();
    } catch (e) {
        body = null;
    }
    if (!res.ok) {
        throw new Error((body && body.error) || `HTTP ${res.status}`);
    }
    return body;
}

export function listDatasetUploadDrafts(limit = 20) {
    const q = new URLSearchParams({ limit: String(limit) });
    return req(`/preprocess/datasets/uploads?${q.toString()}`);
}

export function fetchDatasetUpload(uploadId) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}`);
}

export function deleteDatasetUpload(uploadId) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}`, {
        method: "DELETE",
    });
}

export function saveDatasetUploadUiStep(uploadId, step) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/ui-step`, {
        method: "PATCH",
        body: JSON.stringify({ step }),
    });
}

export function parseDatasetUpload(uploadId, body) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/parse`, {
        method: "POST",
        body: JSON.stringify(body || {}),
    });
}

export function saveDatasetUploadSchema(uploadId, body) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/schema`, {
        method: "PUT",
        body: JSON.stringify(body || {}),
    });
}

export function assessDatasetUpload(uploadId) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/assess`, {
        method: "POST",
        body: JSON.stringify({}),
    });
}

export function importDatasetUpload(uploadId, body) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/import`, {
        method: "POST",
        body: JSON.stringify(body || {}),
    });
}

function columnTransformPath(uploadId, column) {
    return `/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/columns/${encodeURIComponent(
        column
    )}`;
}

export function fetchColumnTransform(uploadId, column) {
    return req(`${columnTransformPath(uploadId, column)}/transform`);
}

export function fetchColumnLabels(uploadId, column, limit = 500) {
    const q = new URLSearchParams({ limit: String(limit) });
    return req(`${columnTransformPath(uploadId, column)}/labels?${q.toString()}`);
}

export function runSchemaAnalysis(uploadId, { force = false } = {}) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/schema-analysis`, {
        method: "POST",
        body: JSON.stringify({ force: !!force }),
    });
}

export function fetchSchemaAnalysis(uploadId) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/schema-analysis`);
}

export function fetchUploadAttributes(uploadId) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/attributes`);
}

export function createDerivation(uploadId, body) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/derivations`, {
        method: "POST",
        body: JSON.stringify(body || {}),
    });
}

export function updateDerivation(uploadId, derivationId, body) {
    return req(
        `/preprocess/datasets/uploads/${encodeURIComponent(
            uploadId
        )}/derivations/${encodeURIComponent(derivationId)}`,
        {
            method: "PATCH",
            body: JSON.stringify(body || {}),
        }
    );
}

export function deleteDerivation(uploadId, derivationId) {
    return req(
        `/preprocess/datasets/uploads/${encodeURIComponent(
            uploadId
        )}/derivations/${encodeURIComponent(derivationId)}`,
        { method: "DELETE" }
    );
}

export function runDuplicateCheck(uploadId, { force = false, ack_warnings = false } = {}) {
    return req(`/preprocess/datasets/uploads/${encodeURIComponent(uploadId)}/duplicate-check`, {
        method: "POST",
        body: JSON.stringify({ force: !!force, ack_warnings: !!ack_warnings }),
    });
}

export function suggestColumnTransform(uploadId, column, { target, derivationId } = {}) {
    return req(`${columnTransformPath(uploadId, column)}/suggest`, {
        method: "POST",
        body: JSON.stringify({
            ...(target ? { target } : {}),
            ...(derivationId ? { derivation_id: derivationId } : {}),
        }),
    });
}

/** LLM default order for ordinal Levels (Configure open). Does not change Suggest rules. */
export function orderColumnOrdinalLevels(
    uploadId,
    column,
    { labels, target, derivationId } = {}
) {
    return req(`${columnTransformPath(uploadId, column)}/order-levels`, {
        method: "POST",
        body: JSON.stringify({
            labels: labels || [],
            ...(target ? { target } : {}),
            ...(derivationId ? { derivation_id: derivationId } : {}),
        }),
    });
}

export function saveColumnTransformDraft(uploadId, column, rule, { derivationId } = {}) {
    return req(`${columnTransformPath(uploadId, column)}/draft`, {
        method: "PUT",
        body: JSON.stringify({
            rule,
            ...(derivationId ? { derivation_id: derivationId } : {}),
        }),
    });
}

export function runColumnTransform(uploadId, column, rule, { derivationId } = {}) {
    return req(`${columnTransformPath(uploadId, column)}/run`, {
        method: "POST",
        body: JSON.stringify({
            rule,
            ...(derivationId ? { derivation_id: derivationId } : {}),
        }),
    });
}

export function fetchColumnTransformAttempt(
    uploadId,
    column,
    attemptId,
    { offset = 0, limit = 50, status = "all", derivationId } = {}
) {
    const q = new URLSearchParams({
        offset: String(offset),
        limit: String(limit),
        status: status || "all",
    });
    if (derivationId) q.set("derivation_id", derivationId);
    return req(
        `${columnTransformPath(uploadId, column)}/attempts/${encodeURIComponent(
            attemptId
        )}?${q.toString()}`
    );
}

export function acceptColumnTransform(uploadId, column, attemptId, { derivationId } = {}) {
    return req(`${columnTransformPath(uploadId, column)}/accept`, {
        method: "POST",
        body: JSON.stringify({
            attempt_id: attemptId,
            ...(derivationId ? { derivation_id: derivationId } : {}),
        }),
    });
}

export function fetchProfile(datasetId) {
    return req(`/preprocess/datasets/${datasetId}/profile`);
}

export function fetchRawOverview(datasetId) {
    // Cache-bust: each Import must re-render working view, never a stale overview.
    const t = Date.now();
    return req(`/preprocess/datasets/${encodeURIComponent(datasetId)}/raw_overview?_=${t}`);
}

export function fetchAttributeAnalysis(datasetId) {
    return req(`/preprocess/datasets/${datasetId}/attribute_analysis`);
}

export function inferDirections(datasetId, attributes) {
    return req(`/preprocess/datasets/${datasetId}/infer_directions`, {
        method: "POST",
        body: JSON.stringify({ attributes }),
    });
}

export function fetchDirectionHint(datasetId, attribute, direction) {
    return req(`/preprocess/datasets/${datasetId}/direction_hint`, {
        method: "POST",
        body: JSON.stringify({ attribute, direction }),
    });
}

export function suggestSoftAspects(datasetId, excludeAspects = []) {
    return req(`/preprocess/datasets/${encodeURIComponent(datasetId)}/suggest_soft_aspects`, {
        method: "POST",
        body: JSON.stringify({ exclude_aspects: excludeAspects || [] }),
    });
}

export function profileSoftAspects(datasetId, aspects = [], descriptions = {}) {
    return req(`/preprocess/datasets/${encodeURIComponent(datasetId)}/profile_soft_aspects`, {
        method: "POST",
        body: JSON.stringify({
            aspects: aspects || [],
            descriptions: descriptions || {},
        }),
    });
}

export function fetchMatchingProfile(datasetId) {
    return req(`/preprocess/datasets/${encodeURIComponent(datasetId)}/matching_profile`);
}

export function buildMatchingProfile(datasetId, { textRunId = null, force = false } = {}) {
    return req(`/preprocess/datasets/${encodeURIComponent(datasetId)}/matching_profile`, {
        method: "POST",
        body: JSON.stringify({ text_run_id: textRunId, force: !!force }),
    });
}

export function applyCore4(datasetId, payload) {
    return req(`/preprocess/datasets/${datasetId}/core4/apply`, {
        method: "POST",
        body: JSON.stringify(payload),
    });
}

export function fetchCore4Report(datasetId) {
    return req(`/preprocess/datasets/${datasetId}/core4/report`);
}

export function fetchStageSummary(datasetId, pool) {
    const q = pool ? `?pool=${encodeURIComponent(pool)}` : "";
    return req(`/preprocess/datasets/${datasetId}/stage_summary${q}`);
}

export function fetchEnhancedOverview(
    datasetId,
    { pool, catalog, matchingRunId, enhancedRunId, allowLegacy } = {}
) {
    const q = new URLSearchParams();
    if (matchingRunId) q.set("matching_run_id", matchingRunId);
    if (enhancedRunId) q.set("enhanced_run_id", enhancedRunId);
    if (pool) q.set("pool", pool);
    if (catalog) q.set("catalog", catalog);
    if (allowLegacy) q.set("allow_legacy", "1");
    const qs = q.toString();
    return req(
        `/preprocess/datasets/${datasetId}/enhanced_overview${qs ? `?${qs}` : ""}`
    );
}

export function fetchEnhancedPools() {
    return req("/preprocess/enhanced_pools");
}

/** Core + supplement candidates bound to a specific enhanced_run snapshot. */
export function estimateCandidatePool(datasetId, body) {
    return req(
        `/preprocess/datasets/${encodeURIComponent(datasetId)}/estimate_candidate_pool`,
        {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body || {}),
        }
    );
}

export function fetchQueryConfigAttrs(datasetId, enhancedRunId) {
    return req(
        `/preprocess/datasets/${encodeURIComponent(datasetId)}/enhanced_runs/${encodeURIComponent(
            enhancedRunId
        )}/query_config_attrs`
    );
}

export function fetchRuns(datasetId, { runType, status } = {}) {
    const q = new URLSearchParams();
    if (datasetId) q.set("dataset_id", datasetId);
    if (runType) q.set("run_type", runType);
    if (status) q.set("status", status);
    const qs = q.toString();
    return req(`/preprocess/runs${qs ? `?${qs}` : ""}`);
}

export function fetchRun(runId, { datasetId, runType } = {}) {
    const q = new URLSearchParams();
    if (datasetId) q.set("dataset_id", datasetId);
    if (runType) q.set("run_type", runType);
    const qs = q.toString();
    return req(`/preprocess/runs/${encodeURIComponent(runId)}${qs ? `?${qs}` : ""}`);
}

export function fetchRunLogs(runId, { datasetId, runType, tail = 200 } = {}) {
    const q = new URLSearchParams();
    if (datasetId) q.set("dataset_id", datasetId);
    if (runType) q.set("run_type", runType);
    if (tail) q.set("tail", String(tail));
    const qs = q.toString();
    return req(
        `/preprocess/runs/${encodeURIComponent(runId)}/logs${qs ? `?${qs}` : ""}`
    );
}

export function deleteRun(runId, { datasetId, runType = "text_generation", force = false } = {}) {
    const q = new URLSearchParams();
    if (datasetId) q.set("dataset_id", datasetId);
    if (runType) q.set("run_type", runType);
    if (force) q.set("force", "1");
    const qs = q.toString();
    return req(
        `/preprocess/runs/${encodeURIComponent(runId)}${qs ? `?${qs}` : ""}`,
        { method: "DELETE" }
    );
}

export function patchRun(runId, body, { datasetId, runType = "text_generation" } = {}) {
    const q = new URLSearchParams();
    if (datasetId) q.set("dataset_id", datasetId);
    if (runType) q.set("run_type", runType);
    const qs = q.toString();
    return req(
        `/preprocess/runs/${encodeURIComponent(runId)}${qs ? `?${qs}` : ""}`,
        { method: "PATCH", body: JSON.stringify(body || {}) }
    );
}

export function fetchTextGenerationEstimate(
    datasetId,
    { coverage, softPerText, hardDensity, nFocus, maxWorkers } = {}
) {
    const q = new URLSearchParams();
    if (coverage != null) q.set("coverage", String(coverage));
    if (softPerText) q.set("soft_per_text", softPerText);
    if (hardDensity) q.set("hard_density", hardDensity);
    if (nFocus) q.set("n_focus", String(nFocus));
    if (maxWorkers) q.set("max_workers", String(maxWorkers));
    return req(
        `/preprocess/datasets/${encodeURIComponent(datasetId)}/text_generation/estimate?${q.toString()}`
    );
}

export function fetchTextGenerationPreview(datasetId, runId) {
    const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
    return req(`/preprocess/datasets/${datasetId}/text_generation/preview${q}`);
}

export function fetchDeidReport(datasetId, runId) {
    const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
    return req(`/preprocess/datasets/${datasetId}/deid_shuffle/report${q}`);
}

export function fetchDeidBatchPreview(datasetId, { textRunId, batchSize, seed } = {}) {
    return req(`/preprocess/datasets/${datasetId}/deid_shuffle/batch_preview`, {
        method: "POST",
        body: JSON.stringify({
            text_run_id: textRunId,
            batch_size: batchSize,
            seed,
        }),
    });
}

export function fetchMatchingQuality(datasetId, runId) {
    const q = new URLSearchParams();
    if (runId) q.set("run_id", runId);
    const qs = q.toString();
    return req(
        `/preprocess/datasets/${datasetId}/matching/quality${qs ? `?${qs}` : ""}`
    );
}

/** Training model runs (Inference selects completed runs). */
export function fetchTrainingRuns({ status } = {}) {
    const q = new URLSearchParams();
    if (status) q.set("status", status);
    const qs = q.toString();
    return req(`/training/runs${qs ? `?${qs}` : ""}`);
}

export function fetchTrainingRun(modelRunId) {
    return req(`/training/runs/${encodeURIComponent(modelRunId)}`);
}

export function createTrainingRun(payload) {
    return req("/training/runs", {
        method: "POST",
        body: JSON.stringify(payload || {}),
    });
}

export function patchTrainingRun(modelRunId, body) {
    return req(`/training/runs/${encodeURIComponent(modelRunId)}`, {
        method: "PATCH",
        body: JSON.stringify(body || {}),
    });
}

export function createComparisonExperiment(body) {
    return req("/comparison/experiments", {
        method: "POST",
        body: JSON.stringify(body || {}),
    });
}

export function fetchComparisonExperiment(experimentId) {
    return req(`/comparison/experiments/${encodeURIComponent(experimentId)}`);
}

export function fetchComparisonArm(experimentId, algorithm) {
    return req(
        `/comparison/experiments/${encodeURIComponent(experimentId)}/arms/${algorithm}`
    );
}

export function continueComparisonExperiment(experimentId) {
    return req(`/comparison/experiments/${encodeURIComponent(experimentId)}/continue`, {
        method: "POST",
        body: JSON.stringify({}),
    });
}
