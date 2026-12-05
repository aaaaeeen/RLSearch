import React, { Component } from "react";
import {
    acceptColumnTransform,
    assessDatasetUpload,
    createDatasetUpload,
    createDerivation,
    deleteDatasetUpload,
    deleteDerivation,
    fetchColumnLabels,
    fetchColumnTransformAttempt,
    fetchDatasetUpload,
    fetchUploadAttributes,
    importDatasetUpload,
    listDatasetUploadDrafts,
    parseDatasetUpload,
    runColumnTransform,
    runDuplicateCheck,
    runSchemaAnalysis,
    orderColumnOrdinalLevels,
    saveColumnTransformDraft,
    saveDatasetUploadSchema,
    saveDatasetUploadUiStep,
    suggestColumnTransform,
    updateDerivation,
} from "../api/preprocessApi";
import "../css/DatasetUploadModal.css";

const UPLOAD_DRAFT_LS_KEY = "dataset_upload_last_draft_v1";

const TRANSFORMABLE = { numeric: true, binary: true, ordinal: true };

const OP_OPTIONS = [
    { value: "extract_number", label: "Extract number" },
    { value: "extract_number_near_label", label: "Extract number near label" },
    { value: "map_values", label: "Map values" },
    { value: "ordinal_map", label: "Ordinal map" },
    { value: "identity", label: "Identity" },
    { value: "mark_missing", label: "Mark missing only" },
    { value: "parse_chinese_ratio", label: "Parse Chinese ratio" },
];

function nearLabelOpHelp(sample, label) {
    const ex = sample || "a cell from this column";
    const lab = label || "the word beside the number";
    return (
        "Take the number next to a label. position=before means the number comes first; " +
        "after means the label comes first. Example from this column: " +
        ex +
        ". Set label to the word that actually appears beside the number you want (e.g. “" +
        lab +
        "”)."
    );
}

function opHelp(op, extras = {}) {
    const sample = extras.sample || "";
    const label = extras.label || "";
    const analysisConvert = extras.analysisConvert || "";
    if (analysisConvert) return analysisConvert;
    const help = {
        extract_number:
            "Take the first Arabic numeral from the cell" +
            (sample ? ` (e.g. ${sample})` : "") +
            ". Approximate or lower-bound phrases that hit Review tokens are not written as exact numbers. " +
            "With strategy=paren_number, take the number in parentheses.",
        extract_number_near_label: nearLabelOpHelp(sample, label),
        map_values:
            "Map labels to numbers (e.g. Yes→1, No→0). Unlisted labels are Failed, not filled with 0.",
        ordinal_map:
            "Assign rank scores to this column’s actual categories. Opening Configure or switching to Ordinal map fills unique values; you can then edit the scores.",
        identity: "Use the cell as-is when it is already numeric; otherwise Failed.",
        mark_missing:
            "Mark cells that match Missing tokens as missing; other values are left unchanged.",
        parse_chinese_ratio:
            "Parse Chinese elevator/household ratios such as 一梯二十户. Only use when samples are that form. Unparseable cells are Failed.",
    };
    return (
        help[op] ||
        "Choose a whitelisted conversion. Changing the option updates the help text below."
    );
}

function formatTokenExamples(tokens) {
    return (tokens || [])
        .map((t) => String(t == null ? "" : t).trim())
        .filter(Boolean)
        .slice(0, 4)
        .join(", ");
}

function missingTokensHelp(extras = {}) {
    const analysisTokens = extras.analysisTokens || "";
    if (analysisTokens) return analysisTokens;
    const eg = formatTokenExamples(extras.tokens) || "placeholders found in this column";
    return (
        "Cells that exactly match these placeholders are marked Missing (e.g. " +
        eg +
        "). This runs before any Operation and does not fill 0. Tokens come from AI Schema Analysis of this column."
    );
}

function reviewTokensHelp(extras = {}) {
    const eg = formatTokenExamples(extras.tokens);
    if (extras.skipShared) {
        return eg
            ? "AI Schema Analysis found these review tokens in this column: " +
                  eg +
                  ". A cell containing one is Needs Review and is not stored as an exact number."
            : "AI Schema Analysis found no hedge or bound words in this column. Add one here only if a later cell uses approximate wording.";
    }
    return (
        "Cells containing these phrases are marked Needs Review (e.g. " +
        (eg || "hedge words found in this column") +
        "). They are approximate or lower bounds and must not be written as exact numbers."
    );
}

function nearLabelFieldHelp(sample, label) {
    const lab = label || "the label next to the number";
    return (
        "before = number then label; after = label then number. " +
        "Use a label that actually appears in this column’s cells" +
        (sample ? ` (e.g. ${sample}` : "") +
        (sample ? `, label “${lab}”)` : ".") +
        (sample ? "." : "")
    );
}

const REPORT_PAGE_SIZE = 50;

// Last-resort defaults only when AI Schema Analysis has not run yet.
const ZH_MISSING_TOKENS = ["暂无数据", "未知", ""];
const ZH_REVIEW_TOKENS = ["约", "大约", "左右", "满", "以上", "以下"];
const EN_MISSING_TOKENS = ["N/A", "NA", "n/a", "unknown", "none", ""];
const EN_REVIEW_TOKENS = ["about", "approx", "approximately", "around"];

function textsLookChinese(values) {
    return (values || []).some((v) => /[\u3400-\u9fff]/.test(String(v || "")));
}

function analysisTokensForColumn(schemaAnalysis, columnName) {
    const col =
        (((schemaAnalysis || {}).columns || {})[columnName] || {});
    if (!Array.isArray(col.missing_tokens) || !Array.isArray(col.review_tokens)) {
        return null;
    }
    return {
        missing_tokens: col.missing_tokens.slice(),
        review_tokens: col.review_tokens.slice(),
        guidance: col.guidance || {},
        tokens_source: col.tokens_source || "ai_analysis",
    };
}

function defaultTokensFromTexts(values, schemaAnalysis, columnName) {
    const fromAnalysis = analysisTokensForColumn(schemaAnalysis, columnName);
    if (fromAnalysis) {
        return {
            missing_tokens: fromAnalysis.missing_tokens,
            review_tokens: fromAnalysis.review_tokens,
        };
    }
    if (textsLookChinese(values)) {
        return {
            missing_tokens: ZH_MISSING_TOKENS.slice(),
            review_tokens: ZH_REVIEW_TOKENS.slice(),
        };
    }
    return {
        missing_tokens: EN_MISSING_TOKENS.slice(),
        review_tokens: EN_REVIEW_TOKENS.slice(),
    };
}

function rankScores(labels) {
    const clean = (labels || []).map((x) => String(x).trim()).filter(Boolean);
    const n = clean.length;
    return clean.map((label, i) => ({ label, score: n - i }));
}

/** Keep preferred order; append any new universe labels at the end; re-score. */
function mergeOrdinalLevelsPreserveOrder(preferredOrder, universeLabels) {
    const universe = uniqueStrings(universeLabels);
    const set = new Set(universe);
    const ordered = [];
    const seen = new Set();
    (preferredOrder || []).forEach((item) => {
        const label = String(
            item && typeof item === "object" ? item.label : item || ""
        ).trim();
        if (label && set.has(label) && !seen.has(label)) {
            seen.add(label);
            ordered.push(label);
        }
    });
    universe.forEach((label) => {
        if (!seen.has(label)) ordered.push(label);
    });
    const finalLabels = ordered.length >= 2 ? ordered : universe.length ? universe : ["", ""];
    return rankScores(finalLabels);
}

function uniqueStrings(list) {
    const out = [];
    const seen = new Set();
    (list || []).forEach((x) => {
        const text = String(x == null ? "" : x).trim();
        if (!text || seen.has(text)) return;
        seen.add(text);
        out.push(text);
    });
    return out;
}

function stripBeforeParen(text) {
    const match = String(text || "").match(/^(.+?)\s*[（(]/);
    return match ? match[1].trim() : String(text || "").trim();
}

function extractedCategoriesForTarget(target, rawLabels) {
    // Prefer backend full-column scan (all distinct extracted categories).
    const serverLabels = uniqueStrings((target && target.extracted_labels) || []);
    const serverMode = (target && target.extract_mode) || "";
    if (serverLabels.length >= 2) {
        return {
            labels: serverLabels,
            extractMode: serverMode === "before_paren" ? "before_paren" : "none",
        };
    }
    const preview = (target && target.preview) || [];
    const raw = uniqueStrings(rawLabels);
    const beforeParenPairs = preview.filter((row) => {
        const original = String((row && row.original) || "").trim();
        const extracted = String((row && row.extracted) || "").trim();
        return original && extracted && stripBeforeParen(original) === extracted;
    }).length;
    const useBeforeParen =
        serverMode === "before_paren" ||
        (preview.length > 0 && beforeParenPairs >= Math.ceil(preview.length * 0.5));
    if (useBeforeParen && raw.length) {
        return {
            labels: uniqueStrings(raw.map(stripBeforeParen)),
            extractMode: "before_paren",
        };
    }
    // Never build Levels from the few preview examples alone — fall back to
    // every distinct raw label we already loaded for this column.
    if (raw.length >= 2) {
        return { labels: raw, extractMode: "none" };
    }
    return {
        labels: uniqueStrings(preview.map((row) => row && row.extracted)),
        extractMode: "none",
    };
}

function detectNumericExtractParams(target) {
    const preview = (target && target.preview) || [];
    let parenHits = 0;
    let nearLabel = null;
    let nearPosition = "before";
    preview.forEach((row) => {
        const original = String((row && row.original) || "");
        const extracted = String((row && row.extracted) || "").trim();
        if (!/^-?\d+(?:\.\d+)?$/.test(extracted)) return;
        const paren = original.match(/[（(]\s*共?\s*(-?\d+(?:\.\d+)?)/);
        if (paren && paren[1] === extracted) parenHits += 1;
        // number then label: e.g. 4室
        const numThenLabel = original.match(/(-?\d+(?:\.\d+)?)\s*([^\d\s（()]{1,8})/);
        if (numThenLabel && numThenLabel[1] === extracted) {
            nearLabel = numThenLabel[2];
            nearPosition = "before";
        }
        // label then number
        const labelThenNum = original.match(/([^\d\s）)]{1,8})\s*(-?\d+(?:\.\d+)?)/);
        if (labelThenNum && labelThenNum[2] === extracted) {
            nearLabel = labelThenNum[1];
            nearPosition = "after";
        }
    });
    if (parenHits >= Math.max(1, Math.ceil(preview.length * 0.5))) {
        return { op: "extract_number", params: { strategy: "paren_number" } };
    }
    if (nearLabel) {
        return {
            op: "extract_number_near_label",
            params: { label: nearLabel, position: nearPosition },
        };
    }
    return { op: "extract_number", params: { strategy: "first_number" } };
}

function ruleAlignedToExtractTarget(prevRule, target, rawLabels, schemaAnalysis, columnName) {
    const semantic = (target && target.semantic_type) || "numeric";
    const fallback = defaultTokensFromTexts(rawLabels, schemaAnalysis, columnName);
    const missing =
        (prevRule && prevRule.missing_tokens) || fallback.missing_tokens;
    const review =
        (prevRule && prevRule.review_tokens) || fallback.review_tokens;
    const keepExplain = "";
    if (semantic === "ordinal") {
        const { labels, extractMode } = extractedCategoriesForTarget(target, rawLabels);
        const cats = labels.length >= 2 ? labels : uniqueStrings(rawLabels);
        return {
            op: "ordinal_map",
            params: {
                extract: extractMode || "none",
                levels: rankScores(cats.length >= 2 ? cats : ["", ""]),
            },
            missing_tokens: missing,
            review_tokens: review,
            explanation: keepExplain,
        };
    }
    if (semantic === "binary") {
        const { labels } = extractedCategoriesForTarget(target, rawLabels);
        return {
            ...defaultRule("map_values", {
                categories: labels.length ? labels : undefined,
            }),
            missing_tokens: missing,
            review_tokens: review,
            explanation: keepExplain,
        };
    }
    const numeric = detectNumericExtractParams(target);
    return {
        op: numeric.op,
        params: numeric.params,
        missing_tokens: missing,
        review_tokens: review,
        explanation: keepExplain,
    };
}

function opForSemantic(column) {
    const semantic = column && column.semantic_type;
    if (semantic === "ordinal") return "ordinal_map";
    if (semantic === "binary") return "map_values";
    if (semantic === "numeric" && column.detected_type === "numeric") return "identity";
    return "extract_number";
}

function defaultRule(op, { categories, tokenTexts, schemaAnalysis, columnName } = {}) {
    const cats = Array.isArray(categories)
        ? categories.map((x) => String(x).trim()).filter(Boolean)
        : [];
    const tokens = defaultTokensFromTexts(tokenTexts, schemaAnalysis, columnName);
    const base = {
        op: op || "extract_number",
        params: {},
        missing_tokens: tokens.missing_tokens,
        review_tokens: tokens.review_tokens,
        explanation: "",
    };
    if (base.op === "extract_number") base.params = { strategy: "first_number" };
    if (base.op === "map_values") {
        if (cats.length) {
            const mapping = {};
            cats.forEach((label, i) => {
                mapping[label] = cats.length <= 2 ? (i === 0 ? 1 : 0) : i;
            });
            base.params = { mapping };
        } else {
            base.params = { mapping: { Yes: 1, No: 0 } };
        }
    }
    if (base.op === "ordinal_map") {
        base.params = {
            extract: "none",
            levels: cats.length >= 2 ? rankScores(cats) : rankScores(["", ""]),
        };
    }
    if (base.op === "parse_chinese_ratio") {
        base.params = { mode: "elevator_per_household" };
    }
    return base;
}

function transformStatusLabel(status) {
    const map = {
        ready_raw: "Ready (raw numeric)",
        needs_conversion: "Needs Conversion",
        has_split_attributes: "Has split attributes",
        draft: "Draft",
        reported: "Review Required",
        accepted: "Accepted",
        stale: "Stale — re-run",
        not_applicable: "—",
    };
    return map[status] || status || "—";
}

function isSuggestSplitAnalysis(analysis) {
    const a = analysis || {};
    return (
        a.suggestion === "split" ||
        !!a.is_composite ||
        ((a.extract_targets || []).length > 0)
    );
}

function sourceHasAcceptedSplit(sourceName, derivations) {
    return Object.values(derivations || {}).some((d) => {
        if (!d || d.source_column !== sourceName) return false;
        return (
            d.transform_status === "accepted" ||
            !!(d.transform && d.transform.accepted)
        );
    });
}

function splitSourceTransformStatus(sourceName, derivations) {
    return sourceHasAcceptedSplit(sourceName, derivations)
        ? "has_split_attributes"
        : "needs_conversion";
}

/** Keep schema-table state light — never hold typed_values / attempt dumps in React. */
function slimDerivation(id, der) {
    if (!der || typeof der !== "object") return null;
    const derId = id || der.derivation_id || der.attribute_id;
    const slot = der.transform && typeof der.transform === "object" ? der.transform : null;
    let transform_status = der.transform_status || "needs_conversion";
    if (slot) {
        if (slot.accepted) transform_status = "accepted";
        else if ((slot.attempts || []).length) transform_status = "reported";
        else if (slot.draft && slot.draft.op) transform_status = "draft";
    }
    return {
        derivation_id: derId,
        attribute_id: derId,
        kind: "derived",
        name: der.name,
        label: der.label || der.name,
        source_column: der.source_column,
        extract_target_key: der.extract_target_key,
        semantic_type: der.semantic_type,
        unit: der.unit || "",
        description: der.description || "",
        included: der.included !== false,
        transform_status,
        transform_hash:
            der.transform_hash ||
            (slot && slot.accepted && slot.accepted.rule_hash) ||
            "",
    };
}

const STEPS = [
    { id: 1, title: "Upload & Info" },
    { id: 2, title: "Schema" },
    { id: 3, title: "Quality" },
    { id: 4, title: "Review & Import" },
];

function validationStatus(assessment) {
    if (!assessment) return "";
    return assessment.validation_status || assessment.status || "";
}

function readinessStatus(assessment) {
    if (!assessment) return "";
    return assessment.core4_readiness || "";
}

const SEMANTIC_OPTIONS = [
    { value: "numeric", label: "Numeric" },
    { value: "binary", label: "Binary" },
    { value: "ordinal", label: "Ordinal" },
    { value: "nominal", label: "Nominal" },
    { value: "free_text", label: "Free Text" },
    { value: "datetime", label: "Date-Time" },
    { value: "identifier", label: "Identifier" },
];

const ROLE_FOR_SEMANTIC = {
    numeric: "preference_candidate",
    binary: "preference_candidate",
    ordinal: "preference_candidate",
    nominal: "filter_only",
    free_text: "description",
    datetime: "metadata",
    identifier: "entity_key",
    continuous_numeric: "preference_candidate",
    discrete_numeric: "preference_candidate",
    text: "description",
};

const ROLE_LABEL = {
    preference_candidate: "Preference Candidate",
    filter_only: "Filter Only",
    description: "Description",
    metadata: "Metadata",
    entity_key: "Entity Key",
    ignore: "Excluded",
};

const ANALYSIS_SEMANTIC_LABEL = {
    numeric: "Numeric",
    binary: "Binary",
    ordinal: "Ordinal",
    nominal: "Nominal",
    free_text: "Text",
    text: "Text",
    datetime: "Date-Time",
    identifier: "Identifier",
};

function analysisTagClass(semantic) {
    const key = semantic === "text" ? "free_text" : semantic || "nominal";
    return "dum-analysis-tag dum-analysis-" + key;
}

/** Nominal / free text (and aliases) are not Core preference-learning inputs. */
function renderAiAnalysisCell(analysis, analysisBusy, hasAnalysisDoc) {
    if (analysisBusy || !hasAnalysisDoc) {
        return <span className="dum-analysis-waiting">Waiting for analysis...</span>;
    }
    const suggestion = (analysis && analysis.suggestion) || "none";
    const targets = (analysis && analysis.extract_targets) || [];
    if (suggestion === "split" && targets.length) {
        return (
            <div className="dum-analysis-tags">
                <span className="dum-analysis-prefix">Suggest split:</span>
                {targets.map((t) => (
                    <span
                        key={t.key || t.label}
                        className={analysisTagClass(t.semantic_type || "numeric")}
                        title={t.description || t.label || t.key}
                    >
                        {t.label || t.key}
                    </span>
                ))}
            </div>
        );
    }
    if (suggestion === "convert") {
        const sem = (analysis && analysis.suggested_semantic) || "numeric";
        return (
            <div className="dum-analysis-tags">
                <span className="dum-analysis-prefix">Suggest convert:</span>
                <span className={analysisTagClass(sem)}>
                    {ANALYSIS_SEMANTIC_LABEL[sem] || sem}
                </span>
            </div>
        );
    }
    if (suggestion === "text") {
        return <span className={analysisTagClass("free_text")}>Text</span>;
    }
    return null;
}

function snakeName(raw) {
    return String(raw || "")
        .trim()
        .replace(/[^a-zA-Z0-9_]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .toLowerCase();
}

const PHYSICAL_LABEL = {
    numeric: "Numeric",
    string: "String",
    boolean: "Boolean",
    datetime: "Date-Time",
    categorical: "String",
    text: "String",
    id: "String",
};

function canonicalSemantic(value) {
    if (value === "continuous_numeric" || value === "discrete_numeric") return "numeric";
    if (value === "text") return "free_text";
    if (value === "categorical") return "nominal";
    return value || "nominal";
}

/** Nominal / free text (and aliases) are not Core preference-learning inputs. */
function isNonPreferenceSemantic(semantic) {
    const s = canonicalSemantic(semantic);
    return s === "nominal" || s === "free_text";
}

function nonPreferenceTypeTag(semantic) {
    if (!isNonPreferenceSemantic(semantic)) return null;
    const s = canonicalSemantic(semantic);
    const label = ANALYSIS_SEMANTIC_LABEL[s] || (s === "free_text" ? "Text" : "Nominal");
    return (
        <span
            className={analysisTagClass(s)}
            title="Not used for preference learning (Core)"
        >
            {label}
        </span>
    );
}

function fmtStat(value) {
    if (value == null || value === "" || Number.isNaN(Number(value))) return "—";
    const n = Number(value);
    if (!Number.isFinite(n)) return String(value);
    const abs = Math.abs(n);
    if (abs >= 1000) return n.toFixed(0);
    if (abs >= 100) return n.toFixed(1);
    if (Number.isInteger(n)) return String(n);
    return n.toFixed(2);
}

function chartTitle(dist) {
    if (dist.chart === "histogram") return "Histogram";
    if (dist.chart === "frequency") return "Frequency";
    if (dist.chart === "text_length") return "Text length";
    if (dist.chart === "datetime") return "Time";
    if (dist.chart === "identifier") return "Uniqueness";
    if (dist.semantic_type === "ordinal") return "Levels";
    if (dist.semantic_type === "binary") return "Binary";
    return "Categories";
}

function niceTicks(min, max, count) {
    const lo = Number(min);
    const hi = Number(max);
    const n = count || 4;
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
    if (hi <= lo) return [lo];
    const step0 = (hi - lo) / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const err = step0 / mag;
    const step = err >= 7.5 ? 10 * mag : err >= 3.5 ? 5 * mag : err >= 1.5 ? 2 * mag : mag;
    const start = Math.ceil(lo / step) * step;
    const ticks = [];
    const cap = Math.max(8, n + 2);
    for (let v = start; v <= hi + step * 0.001; v += step) {
        ticks.push(Number(v.toPrecision(12)));
        if (ticks.length >= cap) break;
    }
    return ticks.length ? ticks : [lo, hi];
}

function FreqBars({ bars }) {
    const rows = bars || [];
    const peak = Math.max(1, ...rows.map((b) => Number(b.count) || 0));
    const short =
        rows.length > 0 &&
        rows.length <= 14 &&
        rows.every((b) => String(b.label).length <= 8);
    if (short) {
        return (
            <div className="dum-plot">
                <div className="dum-y-axis" aria-hidden="true">
                    <span>{peak}</span>
                    <span>{Math.round(peak / 2)}</span>
                    <span>0</span>
                </div>
                <div className="dum-freq-col">
                    {rows.map((b) => (
                        <div className="dum-freq-col-item" key={b.label}>
                            <div className="dum-freq-col-plot">
                                <div
                                    className={
                                        "dum-freq-col-bar" +
                                        (b.label === "Others" ? " is-other" : "")
                                    }
                                    style={{
                                        height: `${Math.max(4, (Number(b.count) / peak) * 100)}%`,
                                    }}
                                    title={`${b.label}: ${b.count} (${Math.round(
                                        (b.share || 0) * 1000
                                    ) / 10}%)`}
                                />
                            </div>
                            <div className="dum-freq-col-lab">{b.label}</div>
                        </div>
                    ))}
                </div>
            </div>
        );
    }
    return (
        <div className="dum-freq-scroll">
            <div className="dum-freq-rows">
                {rows.map((b) => (
                    <div className="dum-freq-row" key={b.label}>
                        <span className="dum-freq-lab" title={b.label}>
                            {b.label}
                        </span>
                        <div className="dum-freq-track">
                            <div
                                className={
                                    "dum-freq-fill" + (b.label === "Others" ? " is-other" : "")
                                }
                                style={{ width: `${Math.max(2, (Number(b.count) / peak) * 100)}%` }}
                                title={`${b.label}: ${b.count}`}
                            />
                        </div>
                        <span className="dum-freq-n">{b.count}</span>
                    </div>
                ))}
            </div>
        </div>
    );
}

function HistBars({ hist }) {
    const counts = (hist && hist.counts) || [];
    const edges = (hist && hist.edge_labels) || (hist && hist.edges) || [];
    const peak = Math.max(1, ...counts.map((n) => Number(n) || 0));
    const first = edges.length ? fmtStat(edges[0]) : "";
    const mid = edges.length ? fmtStat(edges[Math.floor(edges.length / 2)]) : "";
    const last = edges.length ? fmtStat(edges[edges.length - 1]) : "";
    return (
        <div>
            <div className="dum-plot">
                <div className="dum-y-axis" aria-hidden="true">
                    <span>{peak}</span>
                    <span>{Math.round(peak / 2)}</span>
                    <span>0</span>
                </div>
                <div className="dum-hist" title="Count">
                    {counts.map((n, i) => (
                        <div
                            key={i}
                            className="dum-hist-bar"
                            style={{ height: `${Math.max(2, (Number(n) / peak) * 100)}%` }}
                            title={
                                edges[i] != null
                                    ? `${fmtStat(edges[i])} – ${fmtStat(edges[i + 1])}: ${n}`
                                    : String(n)
                            }
                        />
                    ))}
                </div>
            </div>
            <div className="dum-hist-axis">
                <span>{first}</span>
                <span>{mid}</span>
                <span>{last}</span>
            </div>
        </div>
    );
}

function BoxPlot({ box, unit, name, zoom }) {
    if (!box) return null;
    const z = Math.min(16, Math.max(1, Number(zoom) || 1));
    const lo = Number(box.min);
    const hi = Number(box.max);
    const span = Math.max(1e-9, hi - lo);
    const plotL = 78;
    const plotW = 270 * z;
    const plotR = plotL + plotW;
    const vbW = plotR + 16;
    const vbH = 92;
    const x = (v) => plotL + ((Number(v) - lo) / span) * plotW;
    const marks = box.outlier_marks || [];
    const maxCount = Math.max(1, ...marks.map((m) => Number(m.count) || 0));
    const ticks = niceTicks(lo, hi, Math.max(4, Math.round(4 * z)));
    const axisTitle = unit ? `${name || "Value"} (${unit})` : name || "Value";
    return (
        <svg
            className="dum-box-svg"
            viewBox={`0 0 ${vbW} ${vbH}`}
            style={{ width: `${z * 100}%`, aspectRatio: `${vbW} / ${vbH}` }}
            role="img"
            aria-label="Box plot"
        >
            <text className="dum-box-ylabel" x="4" y="32">
                All records
            </text>
            {ticks.map((t) => (
                <line key={"g" + t} className="dum-box-grid" x1={x(t)} x2={x(t)} y1="12" y2="58" />
            ))}
            <line className="dum-box-axis" x1={plotL} x2={plotR} y1="58" y2="58" />
            {ticks.map((t) => (
                <g key={t}>
                    <line className="dum-box-tick" x1={x(t)} x2={x(t)} y1="58" y2="62" />
                    <text className="dum-box-ticklab" x={x(t)} y="72" textAnchor="middle">
                        {fmtStat(t)}
                    </text>
                </g>
            ))}
            <text className="dum-box-xlabel" x={(plotL + plotR) / 2} y="86" textAnchor="middle">
                {axisTitle}
            </text>
            <line
                className="dum-box-whisker-line"
                x1={x(box.whisker_lo)}
                x2={x(box.q1)}
                y1="28"
                y2="28"
            />
            <line
                className="dum-box-whisker-line"
                x1={x(box.q3)}
                x2={x(box.whisker_hi)}
                y1="28"
                y2="28"
            />
            <line className="dum-box-cap" x1={x(box.whisker_lo)} x2={x(box.whisker_lo)} y1="18" y2="38" />
            <line className="dum-box-cap" x1={x(box.whisker_hi)} x2={x(box.whisker_hi)} y1="18" y2="38" />
            <rect
                className="dum-box-body"
                x={Math.min(x(box.q1), x(box.q3))}
                y="16"
                width={Math.max(2, Math.abs(x(box.q3) - x(box.q1)))}
                height="24"
                rx="2"
            >
                <title>{`Q1 ${fmtStat(box.q1)} · median ${fmtStat(box.median)} · Q3 ${fmtStat(box.q3)}`}</title>
            </rect>
            <line className="dum-box-med" x1={x(box.median)} x2={x(box.median)} y1="14" y2="42" />
            {marks.map((m, i) => {
                const count = Number(m.count) || 1;
                const opacity = Math.min(0.9, 0.22 + 0.68 * (count / maxCount));
                const tip =
                    m.lo != null
                        ? `${fmtStat(m.lo)}–${fmtStat(m.hi)}: ${count} potential outliers`
                        : `${fmtStat(m.value)}: ${count} potential outlier${count === 1 ? "" : "s"}`;
                return (
                    <circle
                        key={i}
                        className="dum-box-out"
                        cx={x(m.value)}
                        cy="28"
                        r={2.2 + 2.2 * Math.sqrt(count / maxCount)}
                        fillOpacity={opacity}
                    >
                        <title>{tip}</title>
                    </circle>
                );
            })}
        </svg>
    );
}

class DistCard extends Component {
    state = { fullRange: false, boxZoom: 1 };
    boxViewport = React.createRef();

    componentDidMount() {
        this.bindBoxWheel();
    }

    componentDidUpdate() {
        this.bindBoxWheel();
    }

    componentWillUnmount() {
        this.unbindBoxWheel();
    }

    bindBoxWheel() {
        const el = this.boxViewport.current;
        if (!el || el === this._boxWheelEl) return;
        this.unbindBoxWheel();
        el.addEventListener("wheel", this.onBoxWheel, { passive: false });
        this._boxWheelEl = el;
    }

    unbindBoxWheel() {
        if (!this._boxWheelEl) return;
        this._boxWheelEl.removeEventListener("wheel", this.onBoxWheel);
        this._boxWheelEl = null;
    }

    onBoxWheel = (e) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        const el = this.boxViewport.current;
        if (!el) return;
        const old = this.state.boxZoom;
        const factor = e.deltaY < 0 ? 1.25 : 0.8;
        const next = Math.min(16, Math.max(1, Math.round(old * factor * 100) / 100));
        if (next === old) return;
        const rect = el.getBoundingClientRect();
        const ox = e.clientX - rect.left + el.scrollLeft;
        const oy = e.clientY - rect.top + el.scrollTop;
        const scale = next / old;
        this.setState({ boxZoom: next }, () => {
            el.scrollLeft = ox * scale - (e.clientX - rect.left);
            el.scrollTop = oy * scale - (e.clientY - rect.top);
        });
    };

    setBoxZoom(next) {
        const boxZoom = Math.min(16, Math.max(1, next));
        this.setState({ boxZoom });
    }

    render() {
        const { dist } = this.props;
        const { fullRange, boxZoom } = this.state;
        const histWrap = dist.histogram;
        const preferBody = !!(histWrap && histWrap.prefer_body);
        const hist = histWrap && (fullRange || !preferBody ? histWrap.full : histWrap.body);
        const stats = dist.stats || {};
        const bars = (dist.bars_all || []).length ? dist.bars_all : dist.bars;
        const numeric = dist.chart === "histogram" || dist.chart === "frequency";
        const nonPrefTag = nonPreferenceTypeTag(
            dist.display_semantic || dist.semantic_type
        );
        const fromAccepted = dist.value_source === "accepted_transform";
        return (
            <div className="dum-dist-card">
                <h5 className="dum-dist-title">
                    <span className="dum-dist-title-main">
                        {dist.name}
                        {dist.kind === "derived" ? " · derived" : ""}
                        {dist.unit ? ` (${dist.unit})` : ""}
                    </span>
                    <span className="dum-dist-title-tags">
                        {fromAccepted ? (
                            <span
                                className="dum-analysis-tag dum-analysis-numeric"
                                title="Chart uses Accepted typed values from Step 2"
                            >
                                Accepted
                            </span>
                        ) : null}
                        {nonPrefTag}
                    </span>
                </h5>
                <div className="dum-dist-body">
                    <div className="dum-help">
                        {chartTitle(dist)}
                        {dist.numeric_kind ? ` · ${dist.numeric_kind}` : ""}
                        {" · "}
                        {dist.display_semantic || dist.semantic_type}
                        {fromAccepted ? " · typed" : ""}
                        {" · "}n={dist.n} · missing {dist.missing_pct}%
                    </div>
                    {dist.chart === "identifier" ? (
                        <p className="dum-help">
                            Unique {stats.n_unique} · duplicates {stats.duplicate_count} (
                            {Math.round((stats.duplicate_rate || 0) * 1000) / 10}%)
                        </p>
                    ) : null}
                    {dist.chart === "categorical" && stats.n_categories ? (
                        <div className="dum-help">{stats.n_categories} categories</div>
                    ) : null}
                    {dist.chart === "frequency" || dist.chart === "categorical" ? (
                        <FreqBars bars={bars} />
                    ) : null}
                    {hist &&
                    (dist.chart === "histogram" ||
                        dist.chart === "text_length" ||
                        dist.chart === "datetime") ? (
                        <HistBars hist={hist} />
                    ) : null}
                    {preferBody ? (
                        <button
                            type="button"
                            className="dum-link-btn"
                            onClick={() => this.setState({ fullRange: !fullRange })}
                        >
                            {fullRange
                                ? "Histogram: main range (P1–P99)"
                                : "Histogram: full range"}
                        </button>
                    ) : null}
                    {hist && !fullRange && preferBody ? (
                        <div className="dum-help">
                            Histogram main range hides {hist.hidden_low || 0} below and{" "}
                            {hist.hidden_high || 0} above. Those rows stay in the data and in the
                            box plot.
                        </div>
                    ) : null}
                    {numeric && dist.boxplot ? (
                        <div>
                            <div className="dum-box-tools">
                                <span className="dum-help">
                                    Box plot · whiskers = furthest points within 1.5×IQR
                                </span>
                                <div className="dum-zoom-row">
                                    <button
                                        type="button"
                                        className="dum-zoom-btn"
                                        aria-label="Zoom out"
                                        disabled={boxZoom <= 1}
                                        onClick={() => this.setBoxZoom(boxZoom / 1.25)}
                                    >
                                        −
                                    </button>
                                    <input
                                        type="range"
                                        min="1"
                                        max="16"
                                        step="0.25"
                                        value={boxZoom}
                                        aria-label="Box plot zoom"
                                        onChange={(e) =>
                                            this.setBoxZoom(Number(e.target.value))
                                        }
                                    />
                                    <button
                                        type="button"
                                        className="dum-zoom-btn"
                                        aria-label="Zoom in"
                                        disabled={boxZoom >= 16}
                                        onClick={() => this.setBoxZoom(boxZoom * 1.25)}
                                    >
                                        +
                                    </button>
                                    <span className="dum-zoom-label">{boxZoom.toFixed(1)}×</span>
                                </div>
                            </div>
                            <div className="dum-box-viewport" ref={this.boxViewport}>
                                <BoxPlot
                                    box={dist.boxplot}
                                    unit={dist.unit}
                                    name={dist.name}
                                    zoom={boxZoom}
                                />
                            </div>
                        </div>
                    ) : null}
                    {dist.boxplot && dist.boxplot.outlier_count ? (
                        <div className="dum-help">
                            Potential outliers: {dist.boxplot.outlier_count} (outside 1.5×IQR).
                            Not treated as invalid. Max {fmtStat(dist.boxplot.max)}.
                        </div>
                    ) : null}
                    <div className="dum-help">
                        {numeric
                            ? `min ${fmtStat(stats.min)} · Q1 ${fmtStat(
                                  stats.q1 != null
                                      ? stats.q1
                                      : dist.boxplot && dist.boxplot.q1
                              )} · med ${fmtStat(stats.median)} · Q3 ${fmtStat(
                                  stats.q3 != null
                                      ? stats.q3
                                      : dist.boxplot && dist.boxplot.q3
                              )} · max ${fmtStat(stats.max)} · mean ${fmtStat(stats.mean)}`
                            : null}
                        {dist.chart === "text_length"
                            ? `mean length ${fmtStat(stats.mean_length)} · median ${fmtStat(
                                  stats.median_length
                              )} · ${fmtStat(stats.min_length)}–${fmtStat(stats.max_length)}`
                            : null}
                        {dist.chart === "datetime"
                            ? `${stats.earliest || "—"} → ${stats.latest || "—"}`
                            : null}
                        {dist.chart === "categorical" && stats.n_levels != null
                            ? `${stats.n_levels} levels`
                            : null}
                    </div>
                </div>
            </div>
        );
    }
}

class DatasetUploadModal extends Component {
    state = {
        step: 1,
        file: null,
        uploadId: null,
        upload: null,
        displayName: "",
        description: "",
        entityType: "other",
        idKind: "generate_internal",
        idColumn: "",
        columns: [],
        encoding: "",
        delimiter: "",
        busy: false,
        error: null,
        warningsAck: false,
        dragging: false,
        transformColumn: null,
        transformRule: null,
        transformReport: null,
        transformRows: [],
        transformRowsTotal: 0,
        transformRowsHasMore: false,
        transformRowsLoading: false,
        transformStatusFilter: "all",
        transformHint: "",
        transformHintTone: "info",
        transformBusy: false,
        extractTargets: null,
        selectedExtractTarget: null,
        transformRawLabels: [],
        transformDerivationId: null,
        schemaAnalysis: null,
        derivations: {},
        analysisBusy: false,
        deriveAsNew: false,
        deriveName: "",
        duplicateAck: false,
        ordinalBaseline: [],
        dragFrom: null,
        draftList: [],
        draftsBusy: false,
        deleteDraft: null,
        step3Refreshing: false,
    };

    componentDidMount() {
        this.loadDraftList();
    }

    componentDidUpdate(_prevProps, prevState) {
        if (prevState.step !== this.state.step) {
            this.setState({ error: null });
            this.persistUiStep(this.state.step);
            if (this.state.step === 3) {
                this.ensureStep3Charts();
            }
        }
        if (this.state.error && this.state.error !== prevState.error) {
            this.scrollErrorIntoView();
        }
    }

    scrollErrorIntoView = () => {
        // Tip banner sits at the top of .dum-body — bring it into view after Next.
        const run = () => {
            const el = this.errorBannerRef;
            const body = this.bodyRef;
            if (body) {
                body.scrollTop = 0;
            }
            if (el && typeof el.scrollIntoView === "function") {
                el.scrollIntoView({ behavior: "smooth", block: "start" });
            }
        };
        requestAnimationFrame(() => requestAnimationFrame(run));
    };

    ensureStep3Charts = async (force = false) => {
        const { uploadId, upload, step3Refreshing } = this.state;
        if (!uploadId || step3Refreshing) return;
        const assessment = (upload && upload.assessment) || {};
        const needsRefresh =
            force ||
            !assessment ||
            assessment.distribution_version !== 3 ||
            !Object.prototype.hasOwnProperty.call(assessment, "distributions");
        if (!needsRefresh) return;
        this.setState({ step3Refreshing: true, error: null });
        try {
            await this.saveSchema();
            const res = await assessDatasetUpload(uploadId);
            this.setState({
                step3Refreshing: false,
                upload: (res && res.upload) || {
                    ...(this.state.upload || {}),
                    assessment: (res && res.assessment) || assessment,
                },
            });
        } catch (e) {
            this.setState({
                step3Refreshing: false,
                error: String(e && e.message ? e.message : e),
            });
        }
    };

    persistUiStep = async (step) => {
        const { uploadId } = this.state;
        if (!uploadId) return;
        try {
            localStorage.setItem(
                UPLOAD_DRAFT_LS_KEY,
                JSON.stringify({ uploadId, step, savedAt: Date.now() })
            );
            await saveDatasetUploadUiStep(uploadId, step);
        } catch (_e) {
            /* best-effort */
        }
    };

    loadDraftList = async () => {
        this.setState({ draftsBusy: true });
        try {
            const res = await listDatasetUploadDrafts(20);
            const drafts = ((res && res.drafts) || []).filter(
                (d) => d && /^up_[0-9a-f]{12}$/.test(d.upload_id)
            );
            this.setState({
                draftsBusy: false,
                draftList: drafts,
            });
        } catch (_e) {
            this.setState({ draftsBusy: false, draftList: [] });
        }
    };

    hydrateFromUploadMeta = async (meta, preferredStep) => {
        if (!meta || !meta.upload_id) throw new Error("Invalid upload draft");
        const schema = meta.schema || {};
        const parseCols = (meta.parse_result && meta.parse_result.columns) || [];
        const parseByName = {};
        parseCols.forEach((c) => {
            if (c && c.name) parseByName[c.name] = c;
        });
        const schemaCols = schema.columns || [];
        const byName = {};
        schemaCols.forEach((c) => {
            byName[c.name] = c;
        });
        const analysisCols = ((meta.schema_analysis || {}).columns || {});
        const transforms = meta.transforms || {};
        const nameList = parseCols.length
            ? parseCols.map((c) => c.name)
            : schemaCols.map((c) => c.name);
        const columns = nameList.map((name) => {
            const c = byName[name] || { name };
            const parsed = parseByName[name] || {};
            const semantic = canonicalSemantic(
                c.semantic_type || parsed.semantic_type || "nominal"
            );
            const included = c.included != null ? !!c.included : !c.excluded;
            const slot = transforms[name] || {};
            let transform_status = c.transform_status || "not_applicable";
            if (slot.accepted) transform_status = "accepted";
            else if ((slot.attempts || []).length) transform_status = "reported";
            else if (slot.draft && slot.draft.op) transform_status = "draft";
            else if (TRANSFORMABLE[semantic]) {
                transform_status =
                    parsed.detected_type === "numeric" || c.detected_type === "numeric"
                        ? "ready_raw"
                        : "needs_conversion";
            }             else if (isSuggestSplitAnalysis(analysisCols[name])) {
                transform_status = splitSourceTransformStatus(
                    name,
                    meta.derivations || {}
                );
            }
            return {
                name,
                role: included ? ROLE_FOR_SEMANTIC[semantic] || c.role : "ignore",
                excluded: !included,
                included,
                detected_type: c.detected_type || parsed.detected_type || "string",
                semantic_type: semantic,
                description: c.description || "",
                unit: c.unit || "",
                missing_pct:
                    c.missing_pct != null ? c.missing_pct : parsed.missing_pct,
                sample_values:
                    (c.sample_values && c.sample_values.length
                        ? c.sample_values
                        : parsed.sample_values) || [],
                transform_status,
            };
        });
        const ders = {};
        Object.entries(meta.derivations || {}).forEach(([id, der]) => {
            const slim = slimDerivation(id, der);
            if (slim) ders[id] = slim;
        });
        let step =
            preferredStep != null
                ? preferredStep
                : meta.ui_step ||
                  (meta.assessment ? 3 : meta.schema_analysis || columns.length ? 2 : 1);
        if (!meta.parse_result) step = 1;
        step = Math.max(1, Math.min(4, Number(step) || 1));
        // Prefer the furthest completed stage when ui_step was never saved.
        if (!meta.ui_step) {
            if (meta.assessment) step = Math.max(step, 3);
            else if (meta.schema_analysis || (meta.derivations && Object.keys(meta.derivations).length))
                step = Math.max(step, 2);
        }
        const idKind =
            (schema.id_strategy && schema.id_strategy.kind) || "generate_internal";
        this.setState(
            {
                uploadId: meta.upload_id,
                upload: meta,
                file: {
                    name: meta.original_filename || "draft.csv",
                    size: meta.size_bytes || 0,
                },
                displayName: schema.display_name || "",
                description: schema.description || "",
                entityType: schema.entity_type || "other",
                idKind,
                idColumn: (schema.id_strategy && schema.id_strategy.column) || "",
                columns,
                schemaAnalysis: meta.schema_analysis || null,
                derivations: ders,
                step,
                busy: false,
                error: null,
                transformColumn: null,
                transformRule: null,
                transformReport: null,
            },
            () => {
                this.persistUiStep(step);
                if (step === 2 && !meta.schema_analysis) {
                    this.onRunSchemaAnalysis(false);
                }
            }
        );
    };

    resumeDraft = async (uploadId) => {
        if (!uploadId) return;
        this.setState({ busy: true, error: null });
        try {
            const res = await fetchDatasetUpload(uploadId);
            await this.hydrateFromUploadMeta((res && res.upload) || res);
        } catch (e) {
            this.setState({
                busy: false,
                error: String(e && e.message ? e.message : e),
            });
        }
    };

    confirmDeleteDraft = async () => {
        const draft = this.state.deleteDraft;
        if (!draft || !draft.upload_id) return;
        const uploadId = draft.upload_id;
        this.setState({ busy: true, error: null });
        try {
            try {
                await deleteDatasetUpload(uploadId);
            } catch (e) {
                // Already gone — drop it from the list instead of showing an error.
                const msg = String(e && e.message ? e.message : e);
                if (!/upload not found/i.test(msg)) throw e;
            }
            let cleared = {};
            if (this.state.uploadId === uploadId) {
                cleared = {
                    step: 1,
                    file: null,
                    uploadId: null,
                    upload: null,
                    displayName: "",
                    description: "",
                    columns: [],
                    schemaAnalysis: null,
                    derivations: {},
                    transformColumn: null,
                    transformRule: null,
                    transformReport: null,
                };
                try {
                    const raw = localStorage.getItem(UPLOAD_DRAFT_LS_KEY);
                    const saved = raw ? JSON.parse(raw) : null;
                    if (saved && saved.uploadId === uploadId) {
                        localStorage.removeItem(UPLOAD_DRAFT_LS_KEY);
                    }
                } catch (_e) {
                    /* ignore */
                }
            }
            this.setState(
                {
                    busy: false,
                    deleteDraft: null,
                    draftList: (this.state.draftList || []).filter(
                        (d) => d.upload_id !== uploadId
                    ),
                    ...cleared,
                },
                () => this.loadDraftList()
            );
        } catch (e) {
            this.setState({
                busy: false,
                deleteDraft: null,
                error: String(e && e.message ? e.message : e),
            });
            this.loadDraftList();
        }
    };

    close = () => {
        if (this.state.busy) return;
        // Drafts remain in the Resume list — no discard confirm on backdrop / Cancel.
        this.props.onClose && this.props.onClose();
    };

    onFile = async (file) => {
        if (!file) return;
        this.setState({
            file,
            busy: true,
            error: null,
            uploadId: null,
            upload: null,
            columns: [],
        });
        try {
            const body = await createDatasetUpload(file);
            const upload = body.upload;
            const parsed = await parseDatasetUpload(upload.upload_id, {});
            const u = parsed.upload;
            const cols = ((u.parse_result && u.parse_result.columns) || []).map((c) => {
                const semantic = canonicalSemantic(c.semantic_type);
                return {
                    name: c.name,
                    role: ROLE_FOR_SEMANTIC[semantic] || c.role,
                    excluded: false,
                    included: true,
                    detected_type: c.detected_type,
                    semantic_type: semantic,
                    description: "",
                    unit: "",
                    missing_pct: c.missing_pct,
                    sample_values: c.sample_values,
                    transform_status:
                        TRANSFORMABLE[semantic] && c.detected_type === "numeric"
                            ? "ready_raw"
                            : TRANSFORMABLE[semantic]
                            ? "needs_conversion"
                            : "not_applicable",
                };
            });
            this.setState({
                uploadId: u.upload_id,
                upload: u,
                columns: cols,
                busy: false,
                displayName: this.state.displayName || file.name.replace(/\.[^.]+$/, ""),
                transformColumn: null,
                transformRule: null,
                transformReport: null,
                transformRows: [],
                transformRowsTotal: 0,
                transformRowsHasMore: false,
                transformStatusFilter: "all",
                transformHint: "",
                transformHintTone: "info",
                selectedExtractTarget: null,
            });
        } catch (e) {
            this.setState({
                busy: false,
                error: String(e && e.message ? e.message : e),
                file: null,
                uploadId: null,
            });
        }
    };

    onDrop = (e) => {
        e.preventDefault();
        this.setState({ dragging: false });
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (file) this.onFile(file);
    };

    saveSchema = async () => {
        const {
            uploadId,
            displayName,
            description,
            entityType,
            idKind,
            idColumn,
            columns,
            derivations,
        } = this.state;
        const body = {
            display_name: displayName,
            description,
            entity_type: entityType,
            id_strategy:
                idKind === "source_column"
                    ? { kind: "source_column", column: idColumn }
                    : { kind: "generate_internal" },
            columns: columns.map((c) => {
                const included = c.included != null ? !!c.included : !c.excluded;
                return {
                    name: c.name,
                    role: included ? ROLE_FOR_SEMANTIC[c.semantic_type] || c.role : "ignore",
                    excluded: !included,
                    included,
                    detected_type: c.detected_type,
                    semantic_type: c.semantic_type,
                    description: c.description,
                    unit: c.semantic_type === "numeric" ? c.unit : "",
                };
            }),
            // Flush derived Include checkboxes with the same save as source columns
            // so Next / assess cannot race ahead of in-flight PATCH responses.
            derivations: Object.values(derivations || {})
                .map((d) => {
                    const id = d && (d.derivation_id || d.attribute_id);
                    if (!id) return null;
                    return {
                        derivation_id: id,
                        included: d.included !== false,
                    };
                })
                .filter(Boolean),
        };
        const res = await saveDatasetUploadSchema(uploadId, body);
        this.setState({ upload: res.upload, warningsAck: false });
        return res.upload;
    };

    goNext = async () => {
        const { step, uploadId, displayName, description, file } = this.state;
        this.setState({ error: null, busy: true });
        try {
            if (step === 1) {
                if (!uploadId) throw new Error("Select a CSV, TSV, or XLSX file first.");
                if (!file && !(this.state.upload && this.state.upload.parse_result)) {
                    throw new Error("Select a CSV, TSV, or XLSX file first.");
                }
                if (!String(displayName || "").trim()) throw new Error("Dataset name is required.");
                if (!String(description || "").trim()) throw new Error("Description is required.");
                await this.saveSchema();
                this.setState({ step: 2, busy: false }, () => {
                    this.onRunSchemaAnalysis(false);
                });
                return;
            }
            if (step === 2) {
                await this.saveSchema();
                const dup = await runDuplicateCheck(uploadId, {
                    force: false,
                    ack_warnings: !!this.state.duplicateAck,
                });
                const check = (dup && dup.duplicate_check) || {};
                if (check.blocking && check.blocking.length) {
                    throw new Error(
                        (check.blocking[0] && check.blocking[0].message) ||
                            "Resolve duplicate attributes before continuing."
                    );
                }
                if (check.needs_warning_ack && !this.state.duplicateAck) {
                    this.setState({
                        busy: false,
                        error:
                            "Semantic overlap warnings found. Review them below, then check Acknowledge overlaps to continue.",
                        upload: {
                            ...(this.state.upload || {}),
                            duplicate_check: check,
                        },
                    });
                    return;
                }
                const res = await assessDatasetUpload(uploadId);
                this.setState({
                    upload: res.upload,
                    step: 3,
                    busy: false,
                    warningsAck: false,
                    duplicateAck: false,
                });
                return;
            }
            if (step === 3) {
                const assessment = (this.state.upload && this.state.upload.assessment) || {};
                if (validationStatus(assessment) === "rejected") {
                    throw new Error("Fix errors or replace the file before continuing.");
                }
                if (readinessStatus(assessment) === "not_ready") {
                    throw new Error(
                        "Currently selected attributes do not satisfy Core filtering (need 4 eligible numeric candidates). Go back to Schema and re-select / include attributes."
                    );
                }
                if (validationStatus(assessment) === "passed_with_warnings" && !this.state.warningsAck) {
                    throw new Error("Confirm you have read the warnings before continuing.");
                }
                this.setState({ step: 4, busy: false });
                return;
            }
            this.setState({ busy: false });
        } catch (e) {
            this.setState({ busy: false, error: String(e && e.message ? e.message : e) });
        }
    };

    goBack = () => {
        if (this.state.busy || this.state.step <= 1) return;
        this.setState({ step: this.state.step - 1, error: null });
    };

    doImport = async () => {
        const { uploadId, warningsAck, upload } = this.state;
        const assessment = (upload && upload.assessment) || {};
        const status = validationStatus(assessment) || "";
        this.setState({ busy: true, error: null });
        try {
            if (readinessStatus(assessment) === "not_ready") {
                throw new Error(
                    "Currently selected attributes do not satisfy Core filtering (need 4 eligible numeric candidates). Go back to Schema and re-select / include attributes."
                );
            }
            const res = await importDatasetUpload(uploadId, {
                force_warnings_ack: status === "passed_with_warnings" ? !!warningsAck : true,
            });
            this.setState({ busy: false });
            if (this.props.onImported) {
                this.props.onImported(res.dataset_id, res.profile);
            }
        } catch (e) {
            this.setState({ busy: false, error: String(e && e.message ? e.message : e) });
        }
    };

    updateColumn = (name, patch) => {
        this.setState({
            columns: this.state.columns.map((c) =>
                c.name === name ? { ...c, ...patch } : c
            ),
        });
    };

    scrollTransformPanelToTop = () => {
        const el = this.transformPanelRef;
        if (el && typeof el.scrollIntoView === "function") {
            el.scrollIntoView({ behavior: "smooth", block: "start" });
        }
        const body = el && el.closest ? el.closest(".dum-body") : null;
        if (body && el) {
            const top = el.offsetTop - 8;
            body.scrollTop = Math.max(0, top);
        }
    };

    scrollTransformHintIntoView = () => {
        const el = this.transformHintRef;
        if (!el) return;
        const body = el.closest ? el.closest(".dum-body") : null;
        if (body) {
            const bodyRect = body.getBoundingClientRect();
            const elRect = el.getBoundingClientRect();
            body.scrollTop += elRect.top - bodyRect.top - 8;
            return;
        }
        if (typeof el.scrollIntoView === "function") {
            el.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    };

    seedRuleCategories = async (column, rule) => {
        const { uploadId } = this.state;
        const empty = { rule, extractTargets: null, baseline: [], labels: [] };
        if (!uploadId || !column || !rule) return empty;
        let labels = [];
        let extractTargets = null;
        try {
            const res = await fetchColumnLabels(uploadId, column.name, 500);
            labels = (res && res.labels) || [];
            extractTargets = (res && res.extract_targets) || null;
        } catch (_e) {
            labels = [];
        }
        if (rule.op === "ordinal_map") {
            const extractMode = (rule.params && rule.params.extract) || "none";
            const source =
                extractMode === "before_paren"
                    ? uniqueStrings(labels.map(stripBeforeParen))
                    : labels;
            const existing = ((rule.params || {}).levels || [])
                .map((x) => String((x && x.label) || "").trim())
                .filter(Boolean);
            const same =
                source.length >= 2 &&
                existing.length === source.length &&
                existing.every((label) => source.includes(label));
            const levels = same ? rankScores(existing) : rankScores(source);
            const baseline = (levels.length ? levels : []).map((x) => x.label);
            return {
                rule: {
                    ...rule,
                    params: {
                        ...(rule.params || {}),
                        extract: extractMode,
                        levels: levels.length >= 2 ? levels : (rule.params || {}).levels || [],
                    },
                },
                extractTargets,
                baseline,
                labels,
            };
        }
        if (rule.op === "map_values" && labels.length) {
            const mapping = (rule.params && rule.params.mapping) || {};
            const keys = Object.keys(mapping);
            const looksDefault =
                !keys.length ||
                (keys.length === 2 && keys.map((k) => k.toLowerCase()).sort().join(",") === "no,yes");
            if (!looksDefault) return { rule, extractTargets, baseline: [], labels };
            const nextMap = {};
            labels.forEach((label, i) => {
                nextMap[label] = labels.length <= 2 ? (i === 0 ? 1 : 0) : i;
            });
            return {
                rule: { ...rule, params: { ...(rule.params || {}), mapping: nextMap } },
                extractTargets,
                baseline: [],
                labels,
            };
        }
        return { rule, extractTargets, baseline: [], labels };
    };

    syncRuleToExtractTarget = (targetId, { keepDraft = false } = {}) => {
        const { extractTargets, transformRule, transformRawLabels } = this.state;
        if (!extractTargets || !targetId) return null;
        const target = (extractTargets.targets || []).find(
            (t) => (t.id || t.key) === targetId
        );
        if (!target) return null;
        if (keepDraft && transformRule && transformRule.op) {
            // Keep the user's / LLM-opened level order; only sync extract mode
            // and append any newly seen labels at the end.
            if (transformRule.op === "ordinal_map") {
                const { labels, extractMode } = extractedCategoriesForTarget(
                    target,
                    transformRawLabels
                );
                if (labels.length >= 2) {
                    const levels = mergeOrdinalLevelsPreserveOrder(
                        ((transformRule.params || {}).levels || []).map((x) => x.label),
                        labels
                    );
                    return {
                        transformRule: {
                            ...transformRule,
                            params: {
                                ...(transformRule.params || {}),
                                extract: extractMode || "none",
                                levels,
                            },
                        },
                        ordinalBaseline: levels.map((x) => x.label),
                    };
                }
            }
            return null;
        }
        const nextRule = ruleAlignedToExtractTarget(
            transformRule,
            target,
            transformRawLabels,
            this.state.schemaAnalysis,
            this.state.transformColumn
        );
        const baseline =
            nextRule.op === "ordinal_map"
                ? ((nextRule.params && nextRule.params.levels) || []).map((x) => x.label)
                : [];
        return { transformRule: nextRule, ordinalBaseline: baseline };
    };

    openTransform = async (columnOrDer) => {
        const isDerived = !!(columnOrDer && columnOrDer.kind === "derived");
        const sourceName = isDerived ? columnOrDer.source_column : columnOrDer.name;
        const semantic = canonicalSemantic(columnOrDer.semantic_type);
        const analysisHit =
            !isDerived &&
            ((((this.state.schemaAnalysis || {}).columns || {})[sourceName] || {}).is_composite ||
                (
                    (((this.state.schemaAnalysis || {}).columns || {})[sourceName] || {})
                        .extract_targets || []
                ).length > 0);
        if (!TRANSFORMABLE[semantic] && !analysisHit && !isDerived) {
            this.setState({
                error:
                    "This column is not available for Configure. Set semantic type to Numeric / Binary / Ordinal, or wait for AI Analysis on a composite field.",
            });
            return;
        }
        if (!sourceName) {
            this.setState({ error: "Missing source column for this attribute." });
            return;
        }
        const upload = this.state.upload || {};
        const derivationId = isDerived ? columnOrDer.derivation_id || columnOrDer.attribute_id : null;
        const slot = isDerived
            ? ((this.state.derivations[derivationId] || {}).transform ||
                  ((upload.derivations || {})[derivationId] || {}).transform ||
                  {})
            : (upload.transforms || {})[sourceName] || {};
        const preferredOp = opForSemantic(columnOrDer);
        let saved = null;
        try {
            saved = slot.draft ? JSON.parse(JSON.stringify(slot.draft)) : null;
        } catch (_e) {
            saved = null;
        }
        // Always reopen the saved draft when present (resume/derived near_label).
        // Only fall back to a semantic default when there is no draft yet.
        const keepSaved = !!(saved && saved.op);
        const draft = keepSaved
            ? saved
            : defaultRule(preferredOp, {
                  tokenTexts: [this.state.description, sourceName],
                  schemaAnalysis: this.state.schemaAnalysis,
                  columnName: sourceName,
              });
        const analysisTargets =
            (((this.state.schemaAnalysis || {}).columns || {})[sourceName] || {}).extract_targets ||
            [];
        const analysisExtractTargets = analysisTargets.length
            ? {
                  kind: "llm_schema_analysis",
                  message:
                      (((this.state.schemaAnalysis || {}).columns || {})[sourceName] || {})
                          .reason ||
                      "AI identified multiple independent facts. Choose one target per run.",
                  targets: analysisTargets.map((t) => ({
                      id: t.key,
                      key: t.key,
                      title: t.label || t.key,
                      label: t.label,
                      semantic_type: t.semantic_type,
                      unit: t.unit,
                      description: t.description,
                      how: t.how,
                      extracted_labels: t.extracted_labels,
                      extract_mode: t.extract_mode,
                      preview: (t.examples || []).map((ex) => ({
                          original: ex.raw,
                          extracted: ex.expected,
                      })),
                  })),
              }
            : null;
        const latest = (slot.attempts || []).slice(-1)[0] || null;
        const selectedTargetGuess = isDerived
            ? columnOrDer.extract_target_key || null
            : analysisExtractTargets && (analysisExtractTargets.targets || []).length
            ? analysisExtractTargets.targets[0].id || analysisExtractTargets.targets[0].key
            : null;
        // Open the panel immediately so Resume → Configure is not blocked by
        // the full-column labels scan.
        this.setState(
            {
                transformColumn: sourceName,
                transformDerivationId: derivationId,
                transformRule: draft,
                extractTargets: analysisExtractTargets,
                transformRawLabels: [],
                selectedExtractTarget: selectedTargetGuess,
                deriveAsNew:
                    isDerived ||
                    !!(analysisExtractTargets && (analysisExtractTargets.targets || []).length),
                deriveName: isDerived
                    ? columnOrDer.name || ""
                    : analysisExtractTargets && (analysisExtractTargets.targets || []).length
                    ? snakeName(
                          (analysisExtractTargets.targets[0].key ||
                              analysisExtractTargets.targets[0].id ||
                              analysisExtractTargets.targets[0].label ||
                              "derived")
                      )
                    : "",
                ordinalBaseline:
                    draft.op === "ordinal_map"
                        ? ((draft.params && draft.params.levels) || []).map((x) => x.label)
                        : [],
                dragFrom: null,
                transformReport: latest
                    ? {
                          attempt_id: latest.attempt_id,
                          rule_version: latest.rule_version,
                          rule_hash: latest.rule_hash,
                          summary: latest.summary,
                          rule: latest.rule,
                      }
                    : null,
                transformRows: [],
                transformRowsTotal: 0,
                transformRowsHasMore: false,
                transformStatusFilter: "all",
                transformHint: slot.review_hint
                    ? slot.review_hint
                    : "Loading column labels…",
                transformHintTone: slot.review_hint ? "warning" : "info",
                transformBusy: true,
                error: null,
            },
            () => this.scrollTransformPanelToTop()
        );
        try {
            const seeded = await this.seedRuleCategories({ name: sourceName }, draft);
            const extractTargets = seeded.extractTargets || analysisExtractTargets;
            const selectedTarget = isDerived
                ? columnOrDer.extract_target_key || selectedTargetGuess
                : selectedTargetGuess ||
                  (extractTargets && (extractTargets.targets || []).length
                      ? extractTargets.targets[0].id || extractTargets.targets[0].key
                      : null);
            let initialRule = seeded.rule;
            let initialBaseline = seeded.baseline || [];
            let orderHint = "";
            // Align Levels / Operation to the selected extract target unless a
            // saved draft already exists for this derivation/column.
            if (selectedTarget && extractTargets && !keepSaved) {
                const target = (extractTargets.targets || []).find(
                    (t) => (t.id || t.key) === selectedTarget
                );
                if (target) {
                    initialRule = ruleAlignedToExtractTarget(
                        seeded.rule,
                        target,
                        seeded.labels || [],
                        this.state.schemaAnalysis,
                        sourceName
                    );
                    initialBaseline =
                        initialRule.op === "ordinal_map"
                            ? ((initialRule.params && initialRule.params.levels) || []).map(
                                  (x) => x.label
                              )
                            : [];
                }
            } else if (
                selectedTarget &&
                extractTargets &&
                keepSaved &&
                initialRule.op === "ordinal_map"
            ) {
                const target = (extractTargets.targets || []).find(
                    (t) => (t.id || t.key) === selectedTarget
                );
                if (target) {
                    const { labels, extractMode } = extractedCategoriesForTarget(
                        target,
                        seeded.labels || []
                    );
                    if (labels.length >= 2) {
                        const levels = mergeOrdinalLevelsPreserveOrder(
                            ((initialRule.params || {}).levels || []).map((x) => x.label),
                            labels
                        );
                        initialRule = {
                            ...initialRule,
                            params: {
                                ...(initialRule.params || {}),
                                extract:
                                    extractMode || (initialRule.params || {}).extract || "none",
                                levels,
                            },
                        };
                        initialBaseline = levels.map((x) => x.label);
                    }
                }
            }
            // Fresh ordinal Configure: LLM ranks Levels once here. Suggest later
            // only fills extract/op rules and must not reshuffle this order.
            if (!keepSaved && initialRule && initialRule.op === "ordinal_map") {
                const universe = (
                    ((initialRule.params || {}).levels || []).map((x) => x.label) || []
                ).filter(Boolean);
                if (universe.length >= 2) {
                    try {
                        const ordered = await orderColumnOrdinalLevels(
                            this.state.uploadId,
                            sourceName,
                            {
                                labels: universe,
                                target: selectedTarget,
                                derivationId,
                            }
                        );
                        if (this.state.transformColumn !== sourceName) return;
                        const nextLabels =
                            (ordered && ordered.ordered_labels) || universe;
                        const levels = mergeOrdinalLevelsPreserveOrder(nextLabels, universe);
                        initialRule = {
                            ...initialRule,
                            params: {
                                ...(initialRule.params || {}),
                                levels,
                            },
                        };
                        initialBaseline = levels.map((x) => x.label);
                        orderHint =
                            (ordered && ordered.explanation) ||
                            "Levels ordered by preference (highest first). Drag to adjust; Suggest will not reorder.";
                    } catch (_orderErr) {
                        orderHint =
                            "Could not LLM-order Levels; using appearance order. Drag to adjust.";
                    }
                }
            }
            if (!keepSaved) {
                const tok = defaultTokensFromTexts(
                    [
                        this.state.description,
                        sourceName,
                        ...(seeded.labels || []),
                    ],
                    this.state.schemaAnalysis,
                    sourceName
                );
                initialRule = {
                    ...initialRule,
                    missing_tokens: tok.missing_tokens,
                    review_tokens: tok.review_tokens,
                };
            }
            // Ignore stale responses if the user already switched columns.
            if (this.state.transformColumn !== sourceName) return;
            this.setState(
                {
                    transformRule: initialRule,
                    extractTargets,
                    transformRawLabels: seeded.labels || [],
                    selectedExtractTarget: selectedTarget,
                    ordinalBaseline: initialBaseline,
                    transformHint: slot.review_hint || orderHint || "",
                    transformHintTone: slot.review_hint
                        ? "warning"
                        : orderHint
                        ? "info"
                        : "info",
                    transformBusy: false,
                },
                () => {
                    if (latest && latest.attempt_id) {
                        this.loadTransformRowsPage({ reset: true, attemptId: latest.attempt_id });
                    }
                }
            );
        } catch (e) {
            if (this.state.transformColumn !== sourceName) return;
            this.setState({
                transformBusy: false,
                transformHint: String(e && e.message ? e.message : e),
                transformHintTone: "error",
            });
        }
    };

    closeTransform = () => {
        this.setState({
            transformColumn: null,
            transformDerivationId: null,
            transformRule: null,
            transformReport: null,
            transformRows: [],
            transformRowsTotal: 0,
            transformRowsHasMore: false,
            transformStatusFilter: "all",
            transformHint: "",
            transformHintTone: "info",
            transformBusy: false,
            selectedExtractTarget: null,
            extractTargets: null,
            transformRawLabels: [],
            deriveAsNew: false,
            deriveName: "",
        });
    };

    findDerivationForTarget = (sourceColumn, targetKey) => {
        if (!sourceColumn || !targetKey) return null;
        return (
            Object.values(this.state.derivations || {}).find(
                (d) =>
                    d &&
                    d.source_column === sourceColumn &&
                    String(d.extract_target_key || "") === String(targetKey)
            ) || null
        );
    };

    defaultDeriveNameForTarget = (targetId) => {
        const targets = ((this.state.extractTargets || {}).targets || []);
        const hit = targets.find((t) => (t.id || t.key) === targetId);
        const raw = (hit && (hit.key || hit.id || hit.label || hit.title)) || targetId || "derived";
        return snakeName(raw) || "derived_attr";
    };

    onToggleDeriveAsNew = (checked) => {
        const { transformColumn, selectedExtractTarget, transformDerivationId } = this.state;
        if (!checked) {
            this.setState({
                deriveAsNew: false,
                deriveName: "",
                transformDerivationId: null,
                transformReport: null,
                transformRows: [],
                transformRowsTotal: 0,
                transformRowsHasMore: false,
            });
            return;
        }
        const existing = this.findDerivationForTarget(
            transformColumn,
            selectedExtractTarget
        );
        if (existing) {
            const derId = existing.derivation_id || existing.attribute_id;
            this.setState(
                {
                    deriveAsNew: true,
                    deriveName: existing.name || "",
                },
                () => {
                    if (derId && derId !== transformDerivationId) {
                        this.openTransform({
                            kind: "derived",
                            derivation_id: derId,
                            attribute_id: derId,
                            ...existing,
                        });
                    }
                }
            );
            return;
        }
        this.setState({
            deriveAsNew: true,
            deriveName: this.defaultDeriveNameForTarget(selectedExtractTarget),
            transformDerivationId: null,
        });
    };

    ensureDerivationBeforeRun = async () => {
        const {
            uploadId,
            transformColumn,
            transformDerivationId,
            deriveAsNew,
            deriveName,
            selectedExtractTarget,
            extractTargets,
            columns,
            derivations,
        } = this.state;
        if (!deriveAsNew) return transformDerivationId || null;
        const targetKey =
            selectedExtractTarget ||
            (((extractTargets || {}).targets || [])[0] &&
                (((extractTargets || {}).targets || [])[0].id ||
                    ((extractTargets || {}).targets || [])[0].key)) ||
            snakeName(deriveName) ||
            "derived";
        const current =
            (transformDerivationId && (derivations || {})[transformDerivationId]) || null;
        const currentKey = current ? String(current.extract_target_key || "") : "";
        if (transformDerivationId && current && currentKey === String(targetKey)) {
            const name = snakeName(deriveName);
            if (name && name !== current.name) {
                await updateDerivation(uploadId, transformDerivationId, { name, label: name });
                this.setState({
                    derivations: {
                        ...this.state.derivations,
                        [transformDerivationId]: {
                            ...current,
                            name,
                            label: name,
                        },
                    },
                });
            }
            return transformDerivationId;
        }
        const existing = this.findDerivationForTarget(transformColumn, targetKey);
        if (existing) {
            const derId = existing.derivation_id || existing.attribute_id;
            this.setState({
                transformDerivationId: derId,
                deriveName: existing.name || deriveName,
            });
            return derId;
        }
        const name = snakeName(deriveName) || this.defaultDeriveNameForTarget(targetKey);
        if (!name) throw new Error("Derived column name is required");
        const targets = ((extractTargets || {}).targets || []);
        const hit = targets.find((t) => (t.id || t.key) === targetKey) || {};
        const col = (columns || []).find((c) => c.name === transformColumn) || {};
        const semantic =
            hit.semantic_type ||
            (TRANSFORMABLE[col.semantic_type] ? col.semantic_type : "numeric");
        await this.saveSchema();
        const res = await createDerivation(uploadId, {
            source_column: transformColumn,
            extract_target_key: targetKey,
            name,
            label: hit.label || hit.title || name,
            semantic_type: TRANSFORMABLE[semantic] ? semantic : "numeric",
            unit: hit.unit || "",
            description: hit.description || "",
            included: true,
        });
        const ders = { ...(this.state.derivations || {}) };
        (res.attributes || []).forEach((a) => {
            if (a.kind === "derived") ders[a.attribute_id] = a;
        });
        const created = res.derivation;
        if (created && created.derivation_id) {
            ders[created.derivation_id] = {
                ...created,
                attribute_id: created.derivation_id,
                kind: "derived",
            };
            this.setState({
                derivations: ders,
                transformDerivationId: created.derivation_id,
                deriveName: created.name || name,
                selectedExtractTarget: targetKey,
            });
            return created.derivation_id;
        }
        this.setState({ derivations: ders });
        throw new Error("Failed to create derived attribute");
    };

    refreshAttributes = async () => {
        const { uploadId } = this.state;
        if (!uploadId) return;
        try {
            const res = await runSchemaAnalysis(uploadId, { force: false });
            const analysis = (res && res.schema_analysis) || null;
            const ders = {};
            // list via analysis response is incomplete; fetch attributes separately below
            this.setState({ schemaAnalysis: analysis });
            const attrs = await fetchUploadAttributes(uploadId);
            (attrs.attributes || []).forEach((a) => {
                if (a.kind === "derived") ders[a.attribute_id] = a;
            });
            this.setState({
                schemaAnalysis: attrs.schema_analysis || analysis,
                derivations: ders,
            });
        } catch (_e) {
            /* analysis optional */
        }
    };

    onRunSchemaAnalysis = async (force = true) => {
        const { uploadId } = this.state;
        if (!uploadId) return;
        this.setState({ analysisBusy: true, error: null });
        try {
            await this.saveSchema();
            const res = await runSchemaAnalysis(uploadId, { force });
            const attrs = await fetchUploadAttributes(uploadId);
            const ders = {};
            (attrs.attributes || []).forEach((a) => {
                if (a.kind === "derived") ders[a.attribute_id] = a;
            });
            this.setState({
                analysisBusy: false,
                schemaAnalysis: (res && res.schema_analysis) || attrs.schema_analysis,
                derivations: ders,
                upload: { ...(this.state.upload || {}), schema_analysis: res.schema_analysis },
            });
        } catch (e) {
            this.setState({
                analysisBusy: false,
                error: String(e && e.message ? e.message : e),
            });
        }
    };

    loadTransformRowsPage = async ({ reset = false, attemptId, status } = {}) => {
        const {
            uploadId,
            transformColumn,
            transformReport,
            transformRows,
            transformRowsHasMore,
            transformRowsLoading,
            transformStatusFilter,
        } = this.state;
        const aid = attemptId || (transformReport && transformReport.attempt_id);
        if (!uploadId || !transformColumn || !aid) return;
        if (transformRowsLoading) return;
        if (!reset && !transformRowsHasMore) return;
        const filter = status != null ? status : transformStatusFilter || "all";
        const offset = reset ? 0 : transformRows.length;
        this.setState({ transformRowsLoading: true });
        try {
            const res = await fetchColumnTransformAttempt(uploadId, transformColumn, aid, {
                offset,
                limit: REPORT_PAGE_SIZE,
                status: filter,
                derivationId: this.state.transformDerivationId,
            });
            const pageRows = (res.attempt && res.attempt.rows) || [];
            const page = res.page || {};
            this.setState({
                transformRows: reset ? pageRows : transformRows.concat(pageRows),
                transformRowsTotal: page.total != null ? page.total : pageRows.length,
                transformRowsHasMore: !!page.has_more,
                transformRowsLoading: false,
            });
        } catch (_e) {
            this.setState({ transformRowsLoading: false });
        }
    };

    setReportFilter = (status) => {
        this.setState(
            {
                transformStatusFilter: status,
                transformRows: [],
                transformRowsTotal: 0,
                transformRowsHasMore: false,
                transformRowsLoading: false,
            },
            () => this.loadTransformRowsPage({ reset: true, status })
        );
    };

    onReportScroll = (e) => {
        const el = e.currentTarget;
        if (!el) return;
        if (el.scrollTop + el.clientHeight >= el.scrollHeight - 40) {
            this.loadTransformRowsPage({ reset: false });
        }
    };

    setTransformRule = (patch) => {
        this.setState({
            transformRule: { ...this.state.transformRule, ...patch },
        });
    };

    setTransformOp = async (op) => {
        const prev = this.state.transformRule || {};
        const column = (this.state.columns || []).find((c) => c.name === this.state.transformColumn);
        let next = defaultRule(op, {
            tokenTexts: [this.state.description, ...(this.state.transformRawLabels || [])],
            schemaAnalysis: this.state.schemaAnalysis,
            columnName: this.state.transformColumn,
        });
        next.missing_tokens = prev.missing_tokens || next.missing_tokens;
        next.review_tokens = prev.review_tokens || next.review_tokens;
        next.explanation = prev.explanation || "";
        const seeded = await this.seedRuleCategories(column || { name: this.state.transformColumn }, next);
        this.setState({
            transformRule: seeded.rule,
            extractTargets: seeded.extractTargets || this.state.extractTargets,
            transformRawLabels: seeded.labels || this.state.transformRawLabels || [],
            ordinalBaseline: seeded.baseline || [],
            selectedExtractTarget: null,
        });
    };

    applyExtractTarget = (targetId) => {
        if (!this.state.extractTargets) return;
        const existing = this.findDerivationForTarget(this.state.transformColumn, targetId);
        const alignPatch = () => {
            const aligned = this.syncRuleToExtractTarget(targetId, { keepDraft: false });
            return aligned || {};
        };
        if (existing) {
            const derId = existing.derivation_id || existing.attribute_id;
            if (derId !== this.state.transformDerivationId) {
                this.openTransform({
                    kind: "derived",
                    derivation_id: derId,
                    attribute_id: derId,
                    ...existing,
                });
                return;
            }
            this.setState({
                selectedExtractTarget: targetId,
                deriveAsNew: true,
                deriveName: existing.name || this.defaultDeriveNameForTarget(targetId),
                ...alignPatch(),
            });
            return;
        }
        // New independent derivation task for this target (same source, different fact).
        if (this.state.deriveAsNew || this.state.transformDerivationId) {
            this.setState({
                selectedExtractTarget: targetId,
                transformDerivationId: null,
                deriveAsNew: true,
                deriveName: this.defaultDeriveNameForTarget(targetId),
                transformReport: null,
                transformRows: [],
                transformRowsTotal: 0,
                transformRowsHasMore: false,
                transformHint: "",
                transformHintTone: "info",
                ...alignPatch(),
            });
            return;
        }
        this.setState({
            selectedExtractTarget: targetId,
            ...alignPatch(),
        });
    };

    moveOrdinal = (from, to) => {
        const levels = [
            ...(((this.state.transformRule || {}).params || {}).levels || []),
        ];
        if (from === to || from < 0 || to < 0 || from >= levels.length || to >= levels.length) return;
        const [item] = levels.splice(from, 1);
        levels.splice(to, 0, item);
        const ranked = rankScores(levels.map((x) => x.label));
        this.setTransformRule({
            params: {
                ...((this.state.transformRule || {}).params || {}),
                levels: ranked,
            },
        });
    };

    resetOrdinalOrder = () => {
        const baseline = this.state.ordinalBaseline || [];
        if (baseline.length < 2) return;
        this.setTransformRule({
            params: {
                ...((this.state.transformRule || {}).params || {}),
                levels: rankScores(baseline),
            },
        });
    };

    syncColumnTransformStatus = (transform, extra) => {
        if (!transform) return;
        if (transform.derivation_id) {
            const der = {
                ...(this.state.derivations[transform.derivation_id] || {}),
                transform_status: transform.status,
                transform_hash: (transform.accepted && transform.accepted.rule_hash) || "",
            };
            const nextDers = {
                ...this.state.derivations,
                [transform.derivation_id]: der,
            };
            const source =
                der.source_column ||
                transform.column ||
                (extra && extra.source_column) ||
                "";
            const analysisCols =
                ((this.state.schemaAnalysis || {}).columns || {});
            let columns = this.state.columns;
            if (source && isSuggestSplitAnalysis(analysisCols[source])) {
                const sourceStatus =
                    (extra && extra.source_transform_status) ||
                    splitSourceTransformStatus(source, nextDers);
                columns = columns.map((c) =>
                    c.name === source
                        ? { ...c, transform_status: sourceStatus }
                        : c
                );
            }
            this.setState({ derivations: nextDers, columns });
            return;
        }
        if (!transform.column) return;
        this.updateColumn(transform.column, {
            transform_status: transform.status,
            transform_hash: (transform.accepted && transform.accepted.rule_hash) || "",
        });
    };

    applySourceSplitStatus = (sourceName, derivations, sourceStatus) => {
        if (!sourceName) return this.state.columns;
        const analysisCols = ((this.state.schemaAnalysis || {}).columns || {});
        if (!isSuggestSplitAnalysis(analysisCols[sourceName])) {
            return this.state.columns;
        }
        const status =
            sourceStatus ||
            splitSourceTransformStatus(sourceName, derivations || {});
        return this.state.columns.map((c) =>
            c.name === sourceName ? { ...c, transform_status: status } : c
        );
    };

    onSuggestRule = async () => {
        const { uploadId, transformColumn, selectedExtractTarget } = this.state;
        if (!uploadId || !transformColumn) return;
        this.setState({
            transformBusy: true,
            error: null,
            transformHint: "",
            transformHintTone: "info",
        });
        try {
            await this.saveSchema();
            const derivationId = await this.ensureDerivationBeforeRun();
            const res = await suggestColumnTransform(uploadId, transformColumn, {
                target: selectedExtractTarget,
                derivationId,
            });
            let nextRule = res.rule || null;
            let extractTargets = this.state.extractTargets;
            let ordinalBaseline = this.state.ordinalBaseline;
            const column =
                (this.state.columns || []).find((c) => c.name === transformColumn) || {
                    name: transformColumn,
                };
            const selectedTargetId =
                selectedExtractTarget || this.state.selectedExtractTarget;
            const currentLevels =
                (((this.state.transformRule || {}).params || {}).levels || []).slice();
            // Suggest fills extract/op (and other params) like numeric/binary.
            // Ordinal Levels order stays whatever Configure opened / user dragged.
            if (nextRule && nextRule.op === "ordinal_map") {
                let universe = currentLevels.map((x) => x.label).filter(Boolean);
                let extractMode = (nextRule.params && nextRule.params.extract) || "none";
                if (selectedTargetId && extractTargets) {
                    const target = (extractTargets.targets || []).find(
                        (t) => (t.id || t.key) === selectedTargetId
                    );
                    if (target) {
                        const extracted = extractedCategoriesForTarget(
                            target,
                            this.state.transformRawLabels
                        );
                        if ((extracted.labels || []).length >= 2) {
                            universe = extracted.labels;
                        }
                        extractMode = extracted.extractMode || extractMode;
                    }
                }
                if (universe.length < 2) {
                    const seeded = await this.seedRuleCategories(column, nextRule);
                    universe =
                        (seeded.baseline || []).length >= 2
                            ? seeded.baseline
                            : ((seeded.rule.params || {}).levels || [])
                                  .map((x) => x.label)
                                  .filter(Boolean);
                    if (seeded.extractTargets) extractTargets = seeded.extractTargets;
                }
                const levels = mergeOrdinalLevelsPreserveOrder(
                    currentLevels.map((x) => x.label),
                    universe
                );
                nextRule = {
                    ...nextRule,
                    params: {
                        ...(nextRule.params || {}),
                        extract: extractMode || "none",
                        levels,
                    },
                };
                ordinalBaseline = levels.map((x) => x.label);
            } else if (nextRule && nextRule.op === "map_values") {
                const seeded = await this.seedRuleCategories(column, nextRule);
                nextRule = seeded.rule;
                if (seeded.extractTargets) extractTargets = seeded.extractTargets;
            }
            const tone = nextRule ? "success" : res.llm_unavailable ? "warning" : "error";
            const hint = nextRule
                ? (res.explanation || "Suggestion ready. Review before running.") +
                  (nextRule.op === "ordinal_map"
                      ? " Levels order was kept — drag in Configure to change it."
                      : "")
                : res.explanation || "No suggestion. You can still write the rule by hand.";
            if (res.transform) this.syncColumnTransformStatus(res.transform);
            this.setState(
                {
                    transformBusy: false,
                    transformHint: hint,
                    transformHintTone: tone,
                    extractTargets,
                    ordinalBaseline,
                    ...(nextRule ? { transformRule: nextRule } : {}),
                },
                () => this.scrollTransformHintIntoView()
            );
        } catch (e) {
            this.setState(
                {
                    transformBusy: false,
                    transformHint: String(e && e.message ? e.message : e),
                    transformHintTone: "error",
                },
                () => this.scrollTransformHintIntoView()
            );
        }
    };

    onRunTransform = async () => {
        const { uploadId, transformColumn, transformRule } = this.state;
        if (!uploadId || !transformColumn || !transformRule) return;
        this.setState({ transformBusy: true, error: null });
        try {
            await this.saveSchema();
            const derivationId = await this.ensureDerivationBeforeRun();
            await saveColumnTransformDraft(uploadId, transformColumn, transformRule, {
                derivationId,
            });
            const res = await runColumnTransform(uploadId, transformColumn, transformRule, {
                derivationId,
            });
            const counts = (res.summary && res.summary.counts) || {};
            const needsAttention =
                (counts.failed || 0) + (counts.needs_review || 0) + (counts.missing || 0) > 0 ||
                (res.summary && res.summary.core4_value_ok === false);
            this.setState(
                {
                    transformBusy: false,
                    transformReport: {
                        attempt_id: res.attempt_id,
                        rule_version: res.rule_version,
                        rule_hash: res.rule_hash,
                        summary: res.summary,
                        rule: res.rule,
                    },
                    transformStatusFilter: "all",
                    transformRows: [],
                    transformRowsTotal: 0,
                    transformRowsHasMore: false,
                    transformHint: `Run finished · Attempt ${res.attempt_id} · Success ${
                        counts.success || 0
                    } / Total ${counts.total || 0}`,
                    transformHintTone: needsAttention ? "warning" : "success",
                },
                () => this.scrollTransformHintIntoView()
            );
            if (res.transform) this.syncColumnTransformStatus(res.transform);
            await this.loadTransformRowsPage({
                reset: true,
                attemptId: res.attempt_id,
                status: "all",
            });
        } catch (e) {
            this.setState(
                {
                    transformBusy: false,
                    transformHint: String(e && e.message ? e.message : e),
                    transformHintTone: "error",
                },
                () => this.scrollTransformHintIntoView()
            );
        }
    };

    onAcceptTransform = async () => {
        const { uploadId, transformColumn, transformReport, transformDerivationId } = this.state;
        if (!uploadId || !transformColumn || !transformReport) return;
        this.setState({ transformBusy: true, error: null });
        try {
            const res = await acceptColumnTransform(
                uploadId,
                transformColumn,
                transformReport.attempt_id,
                { derivationId: transformDerivationId }
            );
            this.syncColumnTransformStatus(res.transform, {
                source_column: res.column,
                source_transform_status: res.source_transform_status,
            });
            this.setState(
                {
                    transformBusy: false,
                    transformHint:
                        res.note ||
                        "Accepted. Core will use these typed values after import when eligible.",
                    transformHintTone: "success",
                },
                () => this.scrollTransformHintIntoView()
            );
        } catch (e) {
            this.setState(
                {
                    transformBusy: false,
                    transformHint: String(e && e.message ? e.message : e),
                    transformHintTone: "error",
                },
                () => this.scrollTransformHintIntoView()
            );
        }
    };

    renderStep1() {
        const {
            file,
            upload,
            dragging,
            displayName,
            description,
            entityType,
            draftList,
            draftsBusy,
            uploadId,
        } = this.state;
        const pr = upload && upload.parse_result;
        const resumable = draftList || [];
        return (
            <div>
                {resumable.length || draftsBusy ? (
                    <div className="dum-drafts">
                        <div className="dum-drafts-head">
                            <strong>Continue a previous upload</strong>
                            <button
                                type="button"
                                className="dum-link-btn"
                                disabled={draftsBusy}
                                onClick={this.loadDraftList}
                            >
                                {draftsBusy ? "Loading…" : "Refresh"}
                            </button>
                        </div>
                        <p className="dum-help">
                            Step 2 progress (schema, AI analysis, derivations, Accept) is stored
                            under <code>uploads_tmp/&lt;upload_id&gt;/upload_meta.json</code>. Leave
                            and come back — pick a draft to reload.
                        </p>
                        <div className="dum-draft-list">
                            {resumable.map((d) => (
                                <div className="dum-draft-row" key={d.upload_id}>
                                    <div className="dum-draft-meta">
                                        <div className="dum-draft-title-row">
                                            <strong className="dum-draft-name">
                                                {d.display_name || d.upload_id}
                                            </strong>
                                            {d.imported_dataset_id ? (
                                                <span
                                                    className="dum-draft-imported"
                                                    title={
                                                        "Registered as " + d.imported_dataset_id
                                                    }
                                                >
                                                    Imported
                                                </span>
                                            ) : null}
                                            {d.upload_id === uploadId ? (
                                                <span className="dum-help"> · current</span>
                                            ) : null}
                                        </div>
                                        <div className="dum-help">
                                            <code>{d.upload_id}</code>
                                            {d.row_count != null
                                                ? ` · ${d.row_count}×${d.column_count}`
                                                : ""}
                                            {` · step ${d.ui_step || 1}`}
                                            {d.derivation_count
                                                ? ` · ${d.accepted_derivation_count || 0}/${d.derivation_count} derived accepted`
                                                : ""}
                                            {d.updated_at ? ` · ${d.updated_at}` : ""}
                                        </div>
                                    </div>
                                    <div className="dum-draft-actions">
                                        <button
                                            type="button"
                                            className="styled-button dum-draft-resume"
                                            disabled={this.state.busy}
                                            onClick={() => this.resumeDraft(d.upload_id)}
                                        >
                                            Resume
                                        </button>
                                        <button
                                            type="button"
                                            className="styled-button dum-draft-delete"
                                            disabled={this.state.busy}
                                            onClick={() => this.setState({ deleteDraft: d })}
                                        >
                                            Delete
                                        </button>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                ) : null}
                <div
                    className={"dum-drop" + (dragging ? " is-dragging" : "")}
                    onDragOver={(e) => {
                        e.preventDefault();
                        this.setState({ dragging: true });
                    }}
                    onDragLeave={() => this.setState({ dragging: false })}
                    onDrop={this.onDrop}
                    onClick={() => this.fileInput && this.fileInput.click()}
                >
                    <input
                        ref={(el) => {
                            this.fileInput = el;
                        }}
                        type="file"
                        accept=".csv,.tsv,.txt,.xlsx,text/csv,text/tab-separated-values,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        style={{ display: "none" }}
                        onChange={(e) => {
                            const f = e.target.files && e.target.files[0];
                            if (f) this.onFile(f);
                            e.target.value = "";
                        }}
                    />
                    {file ? (
                        <div>
                            <strong>{file.name}</strong>
                            <div className="dum-help">
                                {(file.size / 1024).toFixed(1)} KB
                                {pr
                                    ? ` · Detected ${pr.row_count} rows × ${pr.column_count} columns`
                                    : ""}
                                {upload && upload.parse_config && upload.parse_config.sheet
                                    ? ` · Sheet ${upload.parse_config.sheet}`
                                    : ""}
                            </div>
                            <div className="dum-help">Click or drop to replace</div>
                        </div>
                    ) : (
                        <div>
                            <strong>Drop CSV / TSV / XLSX here</strong>
                            <div className="dum-help">
                                or click to browse. Excel uses the first non-empty worksheet.
                            </div>
                        </div>
                    )}
                </div>
                <div className="dum-field">
                    <label>
                        Dataset Name<span className="dum-req">*</span>
                    </label>
                    <input
                        type="text"
                        value={upload && upload.parse_result ? displayName : "Waiting for parse"}
                        maxLength={80}
                        disabled={!(upload && upload.parse_result)}
                        onChange={(e) => this.setState({ displayName: e.target.value })}
                    />
                </div>
                <div className="dum-field">
                    <label>
                        Description<span className="dum-req">*</span>
                    </label>
                    <textarea
                        value={description}
                        maxLength={2000}
                        placeholder="Domain, what one row means, units, source…"
                        onChange={(e) => this.setState({ description: e.target.value })}
                    />
                </div>
                <div className="dum-field">
                    <label>Entity Type</label>
                    <select
                        value={entityType}
                        onChange={(e) => this.setState({ entityType: e.target.value })}
                    >
                        <option value="vehicle">vehicle</option>
                        <option value="rental_property">rental_property</option>
                        <option value="product">product</option>
                        <option value="hotel">hotel</option>
                        <option value="other">other</option>
                    </select>
                </div>
                {pr && pr.preview_rows && pr.preview_rows.length ? (
                    <div>
                        <div className="dum-help">Preview (first 5 rows)</div>
                        <div style={{ overflowX: "auto" }}>
                            <table className="dum-schema-table">
                                <thead>
                                    <tr>
                                        {(pr.columns || []).map((c) => (
                                            <th key={c.name}>{c.name}</th>
                                        ))}
                                    </tr>
                                </thead>
                                <tbody>
                                    {pr.preview_rows.map((row, i) => (
                                        <tr key={i}>
                                            {(pr.columns || []).map((c) => (
                                                <td key={c.name}>{row[c.name]}</td>
                                            ))}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </div>
                ) : null}
            </div>
        );
    }

    renderTransformWorkspace() {
        const {
            columns,
            transformColumn,
            transformRule,
            transformReport,
            transformRows,
            transformRowsTotal,
            transformRowsHasMore,
            transformRowsLoading,
            transformStatusFilter,
            transformHint,
            transformHintTone,
            transformBusy,
            extractTargets,
            selectedExtractTarget,
            transformDerivationId,
            deriveAsNew,
            deriveName,
            derivations,
        } = this.state;
        if (!transformColumn || !transformRule) return null;
        const col = columns.find((c) => c.name === transformColumn) || { name: transformColumn };
        const activeDerivation =
            (transformDerivationId && derivations[transformDerivationId]) || null;
        const workspaceTitle = activeDerivation
            ? `${activeDerivation.name} ← ${col.name}`
            : col.name;
        const counts = (transformReport && transformReport.summary && transformReport.summary.counts) || {};
        const filter = transformStatusFilter || "all";
        const mappingText =
            transformRule.op === "map_values"
                ? Object.entries((transformRule.params && transformRule.params.mapping) || {})
                      .map(([k, v]) => `${k}=${v}`)
                      .join("\n")
                : "";
        const previewOriginals = ((extractTargets && extractTargets.targets) || []).flatMap(
            (t) => (t.preview || []).map((row) => row && row.original).filter(Boolean)
        );
        const localeChinese = textsLookChinese([
            this.state.description,
            col.name,
            ...(col.sample_values || []),
            ...(this.state.transformRawLabels || []),
            ...previewOriginals,
        ]);
        const analysisCol =
            (((this.state.schemaAnalysis || {}).columns || {})[transformColumn] || {});
        const analysisGuidance = analysisCol.guidance || {};
        const selectedTargetObj =
            ((extractTargets && extractTargets.targets) || []).find(
                (t) => (t.id || t.key) === selectedExtractTarget
            ) ||
            ((extractTargets && extractTargets.targets) || [])[0] ||
            null;
        const helpSample =
            (selectedTargetObj &&
                ((selectedTargetObj.preview || [])[0] || {}).original) ||
            previewOriginals[0] ||
            (col.sample_values || []).find(Boolean) ||
            "";
        const helpLabel = (transformRule.params && transformRule.params.label) || "";
        const analysisConvertHelp =
            (selectedTargetObj && selectedTargetObj.how) ||
            analysisGuidance.convert ||
            "";
        const analysisTokensHelp = analysisGuidance.tokens || "";
        const domainLabel = (this.state.schemaAnalysis || {}).domain || "";
        const opOptions = localeChinese
            ? OP_OPTIONS
            : OP_OPTIONS.filter(
                  (o) =>
                      o.value !== "parse_chinese_ratio" ||
                      transformRule.op === "parse_chinese_ratio"
              );
        return (
            <div
                className="dum-transform-panel"
                ref={(el) => {
                    this.transformPanelRef = el;
                }}
            >
                <div className="dum-transform-head">
                    <div>
                        <h3>Transform · {workspaceTitle}</h3>
                        <p className="dum-help">
                            AI Suggest only updates the editable rule. Run Transformation executes
                            from the immutable raw column. Accept is required before Core can use
                            typed values. Check “Save as a new derived attribute” to keep multiple
                            independent extractions from the same source field.
                        </p>
                        {domainLabel ? (
                            <p className="dum-help">
                                AI Schema Analysis read this dataset as {domainLabel}. The notes
                                and token lists below come from that pass over each full column.
                            </p>
                        ) : null}
                    </div>
                    <button type="button" className="dum-close" onClick={this.closeTransform}>
                        ×
                    </button>
                </div>
                {transformHint ? (
                    <div
                        className={"dum-transform-hint is-" + (transformHintTone || "info")}
                        ref={(el) => {
                            this.transformHintRef = el;
                        }}
                    >
                        {transformHint}
                    </div>
                ) : null}
                <div className="dum-transform-grid">
                    <div className="dum-rule-editor">
                        <div className="dum-field">
                            <label>Operation</label>
                            <p className="dum-help">
                                {opHelp(transformRule.op, {
                                    sample: helpSample,
                                    label: helpLabel,
                                    analysisConvert: analysisConvertHelp,
                                })}
                            </p>
                            <select
                                value={transformRule.op}
                                onChange={(e) => this.setTransformOp(e.target.value)}
                            >
                                {opOptions.map((o) => (
                                    <option key={o.value} value={o.value}>
                                        {o.label}
                                    </option>
                                ))}
                            </select>
                        </div>
                        {transformRule.op === "map_values" ? (
                            <div className="dum-field">
                                <label>Mapping (label=number, one per line)</label>
                                <textarea
                                    rows={5}
                                    value={mappingText}
                                    onChange={(e) => {
                                        const mapping = {};
                                        e.target.value.split("\n").forEach((line) => {
                                            const t = line.trim();
                                            if (!t || !t.includes("=")) return;
                                            const i = t.lastIndexOf("=");
                                            const key = t.slice(0, i).trim();
                                            const val = Number(t.slice(i + 1).trim());
                                            if (key && Number.isFinite(val)) mapping[key] = val;
                                        });
                                        this.setTransformRule({
                                            params: { ...(transformRule.params || {}), mapping },
                                        });
                                    }}
                                />
                            </div>
                        ) : null}
                        {extractTargets && (extractTargets.targets || []).length ? (
                            <div className="dum-field dum-extract-box">
                                <label>Extract Information</label>
                                <p className="dum-help">{extractTargets.message}</p>
                                <p className="dum-help">
                                    Choose one fact per run. Enable “Save as a new derived
                                    attribute” below to keep several independent typed columns from
                                    this source field.
                                </p>
                                {(extractTargets.targets || []).map((target) => {
                                    const tid = target.id || target.key;
                                    const active = tid === selectedExtractTarget;
                                    const linked = this.findDerivationForTarget(
                                        transformColumn,
                                        tid
                                    );
                                    return (
                                        <div key={tid} className="dum-extract-row">
                                            <button
                                                type="button"
                                                className={
                                                    "dum-extract-target" + (active ? " is-on" : "")
                                                }
                                                onClick={() => this.applyExtractTarget(tid)}
                                            >
                                                {(target.title || target.label || tid) +
                                                    (target.semantic_type
                                                        ? ` · ${target.semantic_type}`
                                                        : "") +
                                                    (linked ? ` · → ${linked.name}` : "")}
                                            </button>
                                        </div>
                                    );
                                })}
                                <div className="dum-report-table-wrap dum-extract-preview">
                                    <table className="dum-schema-table">
                                        <thead>
                                            <tr>
                                                <th>Original</th>
                                                <th>Extracted</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {(
                                                (
                                                    (extractTargets.targets || []).find(
                                                        (t) =>
                                                            (t.id || t.key) ===
                                                            selectedExtractTarget
                                                    ) || extractTargets.targets[0]
                                                ).preview || []
                                            ).map((row, i) => (
                                                <tr key={i}>
                                                    <td>{row.original}</td>
                                                    <td>{row.extracted}</td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        ) : null}
                        {transformRule.op === "ordinal_map" ? (
                            <div className="dum-field">
                                <label>Levels (label=score, one per line)</label>
                                <p className="dum-help">
                                    Categories are initially ranked by the LLM from generally higher value
                                    to lower value, using field semantics and common domain conventions.
                                    The first time you open Configure, an AI ranking is generated;
                                    categories the model missed are appended at the end.
                                    <br />
                                    Drag to adjust using domain knowledge. This order is not a personal
                                    preference. Scores are assigned evenly from K down to 1.
                                    <br />
                                    Core uses higher-is-better normalization on this attribute. The
                                    ranking here is only for numeric encoding in preprocessing; EA/AA
                                    still learn relative preference weights interactively.
                                </p>
                                <div className="dum-order-head">
                                    <span>Value Order</span>
                                    <button
                                        type="button"
                                        className="dum-link-btn"
                                        onClick={this.resetOrdinalOrder}
                                    >
                                        Reset
                                    </button>
                                </div>
                                <ol className="dum-order-list">
                                    {((transformRule.params && transformRule.params.levels) || []).map(
                                        (level, index, arr) => (
                                            <li
                                                key={level.label + "-" + index}
                                                draggable
                                                onDragStart={() => this.setState({ dragFrom: index })}
                                                onDragOver={(e) => e.preventDefault()}
                                                onDrop={() => {
                                                    this.moveOrdinal(this.state.dragFrom, index);
                                                    this.setState({ dragFrom: null });
                                                }}
                                                className="dum-order-item"
                                            >
                                                <span className="dum-order-rank">{index + 1}</span>
                                                <span className="dum-order-label">{level.label}</span>
                                                <span className="dum-order-score">
                                                    {arr.length - index}
                                                </span>
                                            </li>
                                        )
                                    )}
                                </ol>
                                <p className="dum-help">
                                    Mapping Preview ·{" "}
                                    {((transformRule.params && transformRule.params.levels) || [])
                                        .map((level, index, arr) => `${level.label}=${arr.length - index}`)
                                        .join(" · ") || "—"}
                                </p>
                            </div>
                        ) : null}
                        {transformRule.op === "extract_number_near_label" ? (
                            <div className="dum-field">
                                <label>Label &amp; position</label>
                                <p className="dum-help">
                                    {nearLabelFieldHelp(helpSample, helpLabel)}
                                </p>
                                <div style={{ display: "flex", gap: 8 }}>
                                    <input
                                        type="text"
                                        style={{ flex: 1 }}
                                        value={
                                            (transformRule.params && transformRule.params.label) ||
                                            ""
                                        }
                                        placeholder="label"
                                        onChange={(e) =>
                                            this.setTransformRule({
                                                params: {
                                                    ...(transformRule.params || {}),
                                                    label: e.target.value,
                                                },
                                            })
                                        }
                                    />
                                    <select
                                        style={{ width: 140 }}
                                        value={
                                            (transformRule.params &&
                                                transformRule.params.position) ||
                                            "before"
                                        }
                                        onChange={(e) =>
                                            this.setTransformRule({
                                                params: {
                                                    ...(transformRule.params || {}),
                                                    position: e.target.value,
                                                },
                                            })
                                        }
                                    >
                                        <option value="before">before (number first)</option>
                                        <option value="after">after (label first)</option>
                                    </select>
                                </div>
                            </div>
                        ) : null}
                        {transformRule.op === "parse_chinese_ratio" ? (
                            <div className="dum-field">
                                <label>Ratio mode</label>
                                <select
                                    value={
                                        (transformRule.params && transformRule.params.mode) ||
                                        "elevator_per_household"
                                    }
                                    onChange={(e) =>
                                        this.setTransformRule({
                                            params: {
                                                ...(transformRule.params || {}),
                                                mode: e.target.value,
                                            },
                                        })
                                    }
                                >
                                    <option value="elevator_per_household">
                                        Elevators per household (一梯二十户 → 0.05)
                                    </option>
                                    <option value="households_per_elevator">
                                        Households per elevator (一梯二十户 → 20)
                                    </option>
                                </select>
                            </div>
                        ) : null}
                        <div className="dum-field">
                            <label>Missing tokens</label>
                            <p className="dum-help">
                                {missingTokensHelp({
                                    analysisTokens: analysisTokensHelp,
                                    tokens: transformRule.missing_tokens,
                                })}
                            </p>
                            <input
                                type="text"
                                value={(transformRule.missing_tokens || []).join(",")}
                                onChange={(e) =>
                                    this.setTransformRule({
                                        missing_tokens: e.target.value
                                            .split(",")
                                            .map((x) => x.trim()),
                                    })
                                }
                            />
                        </div>
                        <div className="dum-field">
                            <label>Review tokens</label>
                            <p className="dum-help">
                                {reviewTokensHelp({
                                    tokens: Array.isArray(analysisCol.review_tokens)
                                        ? analysisCol.review_tokens
                                        : transformRule.review_tokens,
                                    skipShared: !!analysisTokensHelp,
                                })}
                            </p>
                            <input
                                type="text"
                                value={(transformRule.review_tokens || []).join(",")}
                                onChange={(e) =>
                                    this.setTransformRule({
                                        review_tokens: e.target.value
                                            .split(",")
                                            .map((x) => x.trim())
                                            .filter(Boolean),
                                    })
                                }
                            />
                        </div>
                        <div className="dum-field">
                            <label>Explanation</label>
                            <p className="dum-help">
                                Explain why this rule is set (for people reviewing later). It is
                                not used in the numeric computation.
                            </p>
                            <textarea
                                className="dum-explanation"
                                rows={3}
                                value={transformRule.explanation || ""}
                                onChange={(e) =>
                                    this.setTransformRule({ explanation: e.target.value })
                                }
                            />
                        </div>
                        <div className="dum-derive-option">
                            <label className="dum-derive-option-toggle">
                                <input
                                    type="checkbox"
                                    checked={!!deriveAsNew}
                                    onChange={(e) => this.onToggleDeriveAsNew(e.target.checked)}
                                />
                                <span className="dum-derive-check" aria-hidden="true" />
                                <span className="dum-derive-option-title">
                                    Save as a new derived attribute (keep the source column)
                                </span>
                            </label>
                            {deriveAsNew ? (
                                <div className="dum-derive-name-field">
                                    <label>Derived column name</label>
                                    <input
                                        type="text"
                                        value={deriveName}
                                        placeholder="bedroom_count"
                                        onChange={(e) =>
                                            this.setState({ deriveName: e.target.value })
                                        }
                                    />
                                </div>
                            ) : null}
                        </div>
                        <div className="dum-transform-actions">
                            <button
                                type="button"
                                className="styled-button"
                                disabled={transformBusy}
                                onClick={this.onSuggestRule}
                            >
                                AI Suggest Rule
                            </button>
                            <button
                                type="button"
                                className="styled-button"
                                disabled={transformBusy}
                                onClick={this.onRunTransform}
                            >
                                Run Transformation
                            </button>
                        </div>
                        <p className="dum-help">
                            AI Suggest only drafts an editable rule. Run Transformation executes
                            it on the full source column and writes a report. If you save as a
                            derived attribute, each Extract target on the same source field gets
                            its own task.
                        </p>
                    </div>
                    <div className="dum-transform-report">
                        {transformReport ? (
                            <div className="dum-transform-report-inner">
                                <h3>Transformation Report · {col.name}</h3>
                                <p className="dum-help">
                                    Attempt {transformReport.attempt_id} · Rule version{" "}
                                    {transformReport.rule_version}
                                    {transformReport.summary &&
                                    transformReport.summary.core4_value_ok === false
                                        ? " · Transform ok, not Core-eligible yet"
                                        : ""}
                                </p>
                                <div className="dum-report-stats">
                                    <button
                                        type="button"
                                        className={
                                            "dum-stat-card dum-stat-total" +
                                            (filter === "all" ? " is-on" : "")
                                        }
                                        onClick={() => this.setReportFilter("all")}
                                    >
                                        <div className="dum-stat-inner">
                                            <div className="dum-stat-n">{counts.total || 0}</div>
                                            <div className="dum-help">Total</div>
                                        </div>
                                    </button>
                                    <button
                                        type="button"
                                        className={
                                            "dum-stat-card dum-stat-success" +
                                            (filter === "success" ? " is-on" : "")
                                        }
                                        onClick={() => this.setReportFilter("success")}
                                    >
                                        <div className="dum-stat-inner">
                                            <div className="dum-stat-n">{counts.success || 0}</div>
                                            <div className="dum-help">Success</div>
                                        </div>
                                    </button>
                                    <button
                                        type="button"
                                        className={
                                            "dum-stat-card dum-stat-missing" +
                                            (filter === "missing" ? " is-on" : "")
                                        }
                                        onClick={() => this.setReportFilter("missing")}
                                    >
                                        <div className="dum-stat-inner">
                                            <div className="dum-stat-n">{counts.missing || 0}</div>
                                            <div className="dum-help">Missing</div>
                                        </div>
                                    </button>
                                    <button
                                        type="button"
                                        className={
                                            "dum-stat-card dum-stat-failed" +
                                            (filter === "failed_review" ? " is-on" : "")
                                        }
                                        onClick={() => this.setReportFilter("failed_review")}
                                    >
                                        <div className="dum-stat-inner">
                                            <div className="dum-stat-n">
                                                {(counts.failed || 0) +
                                                    (counts.needs_review || 0)}
                                            </div>
                                            <div className="dum-help">Failed / Review</div>
                                        </div>
                                    </button>
                                </div>
                                <h5>
                                    Original vs Transformed
                                    <span className="dum-help">
                                        {" "}
                                        · {transformRows.length}
                                        {transformRowsTotal
                                            ? ` / ${transformRowsTotal}`
                                            : ""}{" "}
                                        row(s)
                                        {transformRowsHasMore ? " · scroll for more" : ""}
                                    </span>
                                </h5>
                                <div
                                    className="dum-report-table-wrap"
                                    onScroll={this.onReportScroll}
                                >
                                    <table className="dum-schema-table">
                                        <thead>
                                            <tr>
                                                <th>Original</th>
                                                <th>Transformed</th>
                                                <th>Status</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {transformRows.length ? (
                                                transformRows.map((row, i) => (
                                                    <tr
                                                        key={
                                                            row.row_index != null
                                                                ? row.row_index
                                                                : i
                                                        }
                                                        className={
                                                            "dum-row-status-" + (row.status || "")
                                                        }
                                                    >
                                                        <td>
                                                            {row.raw == null
                                                                ? "NULL"
                                                                : String(row.raw)}
                                                        </td>
                                                        <td>
                                                            {row.value == null
                                                                ? "NULL"
                                                                : String(row.value)}
                                                        </td>
                                                        <td>
                                                            <span
                                                                className={
                                                                    "dum-status-pill dum-pill-" +
                                                                    (row.status || "unknown")
                                                                }
                                                            >
                                                                {row.status}
                                                                {row.reason
                                                                    ? ` · ${row.reason}`
                                                                    : ""}
                                                            </span>
                                                        </td>
                                                    </tr>
                                                ))
                                            ) : (
                                                <tr>
                                                    <td colSpan={3} className="dum-muted">
                                                        {transformRowsLoading
                                                            ? "Loading…"
                                                            : "No rows for this status."}
                                                    </td>
                                                </tr>
                                            )}
                                            {transformRowsLoading && transformRows.length ? (
                                                <tr>
                                                    <td colSpan={3} className="dum-muted">
                                                        Loading more…
                                                    </td>
                                                </tr>
                                            ) : null}
                                        </tbody>
                                    </table>
                                </div>
                                <div className="dum-transform-actions">
                                    <button
                                        type="button"
                                        className="dum-btn-edit-rule"
                                        disabled={transformBusy}
                                        onClick={() => {
                                            const editor =
                                                this.transformPanelRef &&
                                                this.transformPanelRef.querySelector(
                                                    ".dum-rule-editor"
                                                );
                                            if (editor && editor.scrollIntoView) {
                                                editor.scrollIntoView({
                                                    behavior: "smooth",
                                                    block: "nearest",
                                                });
                                            }
                                        }}
                                    >
                                        Edit Rule & Rerun
                                    </button>
                                    <button
                                        type="button"
                                        className="styled-button"
                                        disabled={transformBusy}
                                        onClick={this.onAcceptTransform}
                                    >
                                        Accept Transformation
                                    </button>
                                </div>
                            </div>
                        ) : (
                            <p className="dum-help">
                                Run Transformation to generate Attempt stats, original vs
                                transformed samples, and failed-row reasons.
                            </p>
                        )}
                    </div>
                </div>
            </div>
        );
    }

    renderStep2() {
        const {
            columns,
            idKind,
            idColumn,
            transformColumn,
            schemaAnalysis,
            derivations,
            analysisBusy,
            duplicateAck,
            upload,
        } = this.state;
        const analysisCols = (schemaAnalysis && schemaAnalysis.columns) || {};
        const derivedList = Object.values(derivations || {});
        const dup = (upload && upload.duplicate_check) || {};
        const semanticLocked = analysisBusy || !schemaAnalysis;
        return (
            <div>
                <p className="dum-help">
                    After parse, AI Schema Analysis finds composite fields and extract targets
                    (LLM, not domain regex). Include controls the downstream view only — raw CSV
                    stays intact. Derived attributes keep one Run → one numeric output each.
                </p>
                <div className="dum-transform-actions" style={{ marginBottom: 10 }}>
                    <button
                        type="button"
                        className="styled-button"
                        disabled={analysisBusy || this.state.busy}
                        onClick={() => this.onRunSchemaAnalysis(true)}
                    >
                        {analysisBusy ? "Analyzing…" : "Re-run AI Schema Analysis"}
                    </button>
                    {schemaAnalysis && schemaAnalysis.llm_unavailable ? (
                        <span className="dum-help" style={{ color: "#b45309" }}>
                            Analysis LLM unavailable — configure transforms manually.
                        </span>
                    ) : null}
                    {schemaAnalysis && schemaAnalysis.summary ? (
                        <span className="dum-help">{schemaAnalysis.summary}</span>
                    ) : null}
                </div>
                {transformColumn ? this.renderTransformWorkspace() : null}
                <div className="dum-field">
                    <label>Entity ID strategy</label>
                    <select
                        value={idKind}
                        onChange={(e) => this.setState({ idKind: e.target.value })}
                    >
                        <option value="generate_internal">Generate internal row ID</option>
                        <option value="source_column">Use existing unique column</option>
                    </select>
                </div>
                {idKind === "source_column" ? (
                    <div className="dum-field">
                        <label>ID column</label>
                        <select
                            value={idColumn}
                            onChange={(e) => this.setState({ idColumn: e.target.value })}
                        >
                            <option value="">Select…</option>
                            {columns.map((c) => (
                                <option key={c.name} value={c.name}>
                                    {c.name}
                                </option>
                            ))}
                        </select>
                    </div>
                ) : null}
                {(dup.blocking || []).length || (dup.warnings || []).length ? (
                    <div className="dum-field" style={{ marginBottom: 10 }}>
                        <label>Duplicate check</label>
                        {(dup.blocking || []).map((item, i) => (
                            <div key={"b" + i} className="dum-transform-hint is-error">
                                {item.message}
                                {item.suggestion ? ` · ${item.suggestion}` : ""}
                            </div>
                        ))}
                        {(dup.warnings || []).map((item, i) => (
                            <div key={"w" + i} className="dum-transform-hint is-warning">
                                {item.message}
                                {item.suggestion ? ` · ${item.suggestion}` : ""}
                            </div>
                        ))}
                        {(dup.warnings || []).length ? (
                            <label className="dum-check">
                                <input
                                    type="checkbox"
                                    checked={!!duplicateAck}
                                    onChange={(e) =>
                                        this.setState({ duplicateAck: e.target.checked })
                                    }
                                />
                                <span>Acknowledge semantic overlaps and continue</span>
                            </label>
                        ) : null}
                    </div>
                ) : null}
                <div style={{ overflowX: "auto" }}>
                    <table className="dum-schema-table">
                        <thead>
                            <tr>
                                <th>Column</th>
                                <th>Detected</th>
                                <th className="dum-col-analysis">AI Analysis</th>
                                <th className="dum-col-semantic">Semantic type</th>
                                <th>Unit</th>
                                <th>Role</th>
                                <th>Description</th>
                                <th>Transform</th>
                                <th>Include</th>
                            </tr>
                        </thead>
                        <tbody>
                            {columns.map((c) => {
                                const included =
                                    c.included != null ? !!c.included : !c.excluded;
                                const analysis = analysisCols[c.name] || {};
                                const suggestSplit =
                                    analysis.suggestion === "split" &&
                                    ((analysis.extract_targets || []).length > 0 ||
                                        !!analysis.is_composite);
                                // Configure follows semantic type (and split suggestions),
                                // not Include. After Resume, excluded columns that the user
                                // switches to numeric/binary/ordinal must still show Configure.
                                const showTransform =
                                    TRANSFORMABLE[c.semantic_type] || suggestSplit;
                                const transformStatus = TRANSFORMABLE[c.semantic_type]
                                    ? c.transform_status &&
                                      c.transform_status !== "not_applicable"
                                        ? c.transform_status
                                        : "needs_conversion"
                                    : suggestSplit
                                    ? c.transform_status &&
                                      c.transform_status !== "not_applicable"
                                        ? c.transform_status
                                        : "needs_conversion"
                                    : c.transform_status;
                                return (
                                    <tr key={c.name}>
                                        <td>
                                            <code>{c.name}</code>
                                            <div className="dum-help">
                                                {(c.sample_values || [])
                                                    .filter(Boolean)
                                                    .slice(0, 3)
                                                    .join(", ")}
                                            </div>
                                        </td>
                                        <td>
                                            <span className="dum-detected">
                                                {PHYSICAL_LABEL[c.detected_type] ||
                                                    c.detected_type}
                                            </span>
                                        </td>
                                        <td className="dum-col-analysis">
                                            {renderAiAnalysisCell(
                                                analysis,
                                                analysisBusy,
                                                !!schemaAnalysis
                                            )}
                                        </td>
                                        <td className="dum-col-semantic">
                                            {suggestSplit ? (
                                                <div className="dum-semantic-locked">
                                                    <span
                                                        className={
                                                            "dum-semantic-pill dum-sem-" +
                                                            (c.semantic_type || "free_text")
                                                        }
                                                    >
                                                        Composite
                                                    </span>
                                                    <div className="dum-help">
                                                        Types come from Configure → derived
                                                        attributes
                                                    </div>
                                                </div>
                                            ) : (
                                                <React.Fragment>
                                                <select
                                                    className={
                                                        "dum-semantic-select dum-sem-" +
                                                        c.semantic_type
                                                    }
                                                    value={c.semantic_type}
                                                    disabled={semanticLocked}
                                                    title={
                                                        semanticLocked
                                                            ? "Semantic type is locked until AI Schema Analysis finishes"
                                                            : "Semantic type"
                                                    }
                                                    aria-label={
                                                        semanticLocked
                                                            ? "Semantic type (locked until analysis finishes)"
                                                            : "Semantic type"
                                                    }
                                                    onChange={(e) => {
                                                        const semantic = canonicalSemantic(
                                                            e.target.value
                                                        );
                                                        const status = !TRANSFORMABLE[semantic]
                                                            ? "not_applicable"
                                                            : c.detected_type === "numeric" &&
                                                              (semantic === "numeric" ||
                                                                  semantic === "binary")
                                                            ? "ready_raw"
                                                            : "needs_conversion";
                                                        this.updateColumn(c.name, {
                                                            semantic_type: semantic,
                                                            role: included
                                                                ? ROLE_FOR_SEMANTIC[semantic] ||
                                                                  c.role
                                                                : "ignore",
                                                            unit:
                                                                semantic === "numeric"
                                                                    ? c.unit || ""
                                                                    : "",
                                                            transform_status: status,
                                                        });
                                                    }}
                                                >
                                                    {SEMANTIC_OPTIONS.map((o) => (
                                                        <option key={o.value} value={o.value}>
                                                            {o.label}
                                                        </option>
                                                    ))}
                                                </select>
                                                {semanticLocked ? (
                                                    <div className="dum-help">
                                                        Locked until AI analysis finishes
                                                    </div>
                                                ) : null}
                                                </React.Fragment>
                                            )}
                                        </td>
                                        <td>
                                            {suggestSplit ? (
                                                <span className="dum-muted">—</span>
                                            ) : c.semantic_type === "numeric" ? (
                                                <input
                                                    type="text"
                                                    value={c.unit || ""}
                                                    placeholder="m²"
                                                    disabled={semanticLocked}
                                                    onChange={(e) =>
                                                        this.updateColumn(c.name, {
                                                            unit: e.target.value,
                                                        })
                                                    }
                                                />
                                            ) : (
                                                <span className="dum-muted">—</span>
                                            )}
                                        </td>
                                        <td>
                                            {suggestSplit ? (
                                                <div className="dum-semantic-locked">
                                                    <span
                                                        className={
                                                            "dum-role-badge dum-role-locked dum-role-" +
                                                            (included ? c.role : "ignore")
                                                        }
                                                    >
                                                        {ROLE_LABEL[
                                                            included ? c.role : "ignore"
                                                        ] || c.role}
                                                    </span>
                                                    <div className="dum-help">
                                                        Role follows Configure → derived
                                                        attributes
                                                    </div>
                                                </div>
                                            ) : (
                                                <span
                                                    className={
                                                        "dum-role-badge dum-role-" +
                                                        (included ? c.role : "ignore")
                                                    }
                                                >
                                                    {ROLE_LABEL[
                                                        included ? c.role : "ignore"
                                                    ] || c.role}
                                                </span>
                                            )}
                                        </td>
                                        <td>
                                            <input
                                                type="text"
                                                value={c.description || ""}
                                                onChange={(e) =>
                                                    this.updateColumn(c.name, {
                                                        description: e.target.value,
                                                    })
                                                }
                                            />
                                        </td>
                                        <td>
                                            {showTransform ? (
                                                <div className="dum-transform-cell">
                                                    <span
                                                        className={
                                                            "dum-tf-status dum-tf-" +
                                                            (transformStatus ||
                                                                "needs_conversion")
                                                        }
                                                    >
                                                        {transformStatusLabel(transformStatus)}
                                                    </span>
                                                    <button
                                                        type="button"
                                                        className="dum-link-btn"
                                                        onClick={() => this.openTransform(c)}
                                                    >
                                                        Configure
                                                    </button>
                                                </div>
                                            ) : (
                                                <span className="dum-muted">—</span>
                                            )}
                                        </td>
                                        <td>
                                            <input
                                                type="checkbox"
                                                className="dum-include-check"
                                                checked={included}
                                                title="Include in downstream processing view"
                                                onChange={(e) => {
                                                    const next = e.target.checked;
                                                    this.updateColumn(c.name, {
                                                        included: next,
                                                        excluded: !next,
                                                        role: next
                                                            ? ROLE_FOR_SEMANTIC[c.semantic_type]
                                                            : "ignore",
                                                    });
                                                }}
                                            />
                                        </td>
                                    </tr>
                                );
                            })}
                            {derivedList.map((d) => {
                                const derSemantic = canonicalSemantic(
                                    d.semantic_type || "numeric"
                                );
                                const derIncluded = d.included !== false;
                                const derRole = derIncluded
                                    ? ROLE_FOR_SEMANTIC[derSemantic] ||
                                      "preference_candidate"
                                    : "ignore";
                                return (
                                <tr key={d.attribute_id || d.derivation_id}>
                                    <td>
                                        <code>{d.name}</code>
                                        <div className="dum-help">
                                            derived from {d.source_column}
                                            {d.extract_target_key
                                                ? ` · ${d.extract_target_key}`
                                                : ""}
                                        </div>
                                    </td>
                                    <td>
                                        <span className="dum-detected">derived</span>
                                    </td>
                                    <td className="dum-col-analysis">
                                        <span
                                            className={analysisTagClass(
                                                derSemantic || "numeric"
                                            )}
                                        >
                                            Derived
                                        </span>
                                    </td>
                                    <td className="dum-col-semantic">
                                        <div className="dum-semantic-locked">
                                            <select
                                                className={
                                                    "dum-semantic-select dum-sem-" +
                                                    derSemantic
                                                }
                                                value={derSemantic}
                                                disabled
                                                title="Set when creating / configuring this derived attribute"
                                                aria-label="Semantic type (locked)"
                                            >
                                                {SEMANTIC_OPTIONS.map((o) => (
                                                    <option key={o.value} value={o.value}>
                                                        {o.label}
                                                    </option>
                                                ))}
                                            </select>
                                            <div className="dum-help">
                                                Set in Configure → derived attribute
                                            </div>
                                        </div>
                                    </td>
                                    <td>{d.unit || "—"}</td>
                                    <td>
                                        <span
                                            className={
                                                "dum-role-badge dum-role-" + derRole
                                            }
                                        >
                                            {ROLE_LABEL[derRole] || derRole}
                                        </span>
                                    </td>
                                    <td>{d.description || "—"}</td>
                                    <td>
                                        <div className="dum-transform-cell">
                                            <span
                                                className={
                                                    "dum-tf-status dum-tf-" +
                                                    (d.transform_status || "needs_conversion")
                                                }
                                            >
                                                {transformStatusLabel(d.transform_status)}
                                            </span>
                                            <button
                                                type="button"
                                                className="dum-link-btn"
                                                onClick={() =>
                                                    this.openTransform({
                                                        kind: "derived",
                                                        derivation_id:
                                                            d.derivation_id || d.attribute_id,
                                                        attribute_id:
                                                            d.attribute_id || d.derivation_id,
                                                        ...d,
                                                    })
                                                }
                                            >
                                                Configure
                                            </button>
                                            <button
                                                type="button"
                                                className="dum-link-btn"
                                                onClick={async () => {
                                                    try {
                                                        const sourceName =
                                                            d.source_column || "";
                                                        const res = await deleteDerivation(
                                                            this.state.uploadId,
                                                            d.derivation_id || d.attribute_id
                                                        );
                                                        const ders = {};
                                                        (res.attributes || []).forEach((a) => {
                                                            if (a.kind === "derived") {
                                                                ders[a.attribute_id] = a;
                                                            }
                                                        });
                                                        const columns = this.applySourceSplitStatus(
                                                            res.source_column || sourceName,
                                                            ders,
                                                            res.source_transform_status
                                                        );
                                                        this.setState({
                                                            derivations: ders,
                                                            columns,
                                                        });
                                                    } catch (e) {
                                                        this.setState({
                                                            error: String(
                                                                e && e.message ? e.message : e
                                                            ),
                                                        });
                                                    }
                                                }}
                                            >
                                                Remove
                                            </button>
                                        </div>
                                    </td>
                                    <td>
                                        <input
                                            type="checkbox"
                                            className="dum-include-check"
                                            checked={d.included !== false}
                                            title="Include in downstream processing view"
                                            onChange={async (e) => {
                                                const derId =
                                                    d.derivation_id || d.attribute_id;
                                                const nextIncluded = e.target.checked;
                                                const prevIncluded = d.included !== false;
                                                // Optimistic single-row update only.
                                                // Never replace the whole derivations map from
                                                // list_attributes — concurrent Include toggles
                                                // would otherwise overwrite each other.
                                                this.setState({
                                                    derivations: {
                                                        ...(this.state.derivations || {}),
                                                        [derId]: {
                                                            ...((this.state.derivations ||
                                                                {})[derId] || d),
                                                            derivation_id: derId,
                                                            attribute_id: derId,
                                                            included: nextIncluded,
                                                        },
                                                    },
                                                    error: null,
                                                });
                                                try {
                                                    await updateDerivation(
                                                        this.state.uploadId,
                                                        derId,
                                                        { included: nextIncluded }
                                                    );
                                                } catch (err) {
                                                    this.setState({
                                                        derivations: {
                                                            ...(this.state.derivations || {}),
                                                            [derId]: {
                                                                ...((this.state.derivations ||
                                                                    {})[derId] || d),
                                                                derivation_id: derId,
                                                                attribute_id: derId,
                                                                included: prevIncluded,
                                                            },
                                                        },
                                                        error: String(
                                                            err && err.message
                                                                ? err.message
                                                                : err
                                                        ),
                                                    });
                                                }
                                            }}
                                        />
                                    </td>
                                </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            </div>
        );
    }

    renderStep3() {
        const assessment = (this.state.upload && this.state.upload.assessment) || null;
        const { step3Refreshing } = this.state;
        if (!assessment && step3Refreshing) {
            return <p className="dum-help">Refreshing quality diagnosis…</p>;
        }
        if (!assessment) {
            return (
                <div>
                    <p className="dum-help">No assessment yet.</p>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={() => this.ensureStep3Charts(true)}
                    >
                        Run quality diagnosis
                    </button>
                </div>
            );
        }
        const status = validationStatus(assessment) || "rejected";
        const readiness = readinessStatus(assessment);
        const dists = assessment.distributions || [];
        return (
            <div>
                <div className="dum-transform-actions" style={{ marginBottom: 10 }}>
                    <button
                        type="button"
                        className="styled-button"
                        disabled={step3Refreshing || this.state.busy}
                        onClick={() => this.ensureStep3Charts(true)}
                    >
                        {step3Refreshing
                            ? "Refreshing…"
                            : "Refresh quality + charts"}
                    </button>
                    <span className="dum-help">
                        Numeric fields (continuous and discrete) show a distribution chart and a
                        box plot. Potential outliers are flagged, not removed.
                    </span>
                </div>
                <div className="dum-status-row">
                    <div>
                        <div className="dum-help">Dataset validation</div>
                        <div className={`dum-status dum-status-${status}`}>
                            {String(status).replace(/_/g, " ")}
                        </div>
                    </div>
                    {readiness ? (
                        <div>
                            <div className="dum-help">Core readiness</div>
                            <div className={`dum-status dum-status-${readiness}`}>
                                {String(readiness).replace(/_/g, " ")}
                            </div>
                        </div>
                    ) : null}
                </div>
                <div className="dum-help">
                    {assessment.row_count} rows · {assessment.column_count} columns ·{" "}
                    {assessment.included_attribute_count != null
                        ? `${assessment.included_attribute_count} included · `
                        : ""}
                    {(assessment.potential_core4_candidates || []).length} numeric candidates ·{" "}
                    {assessment.errors || 0} errors · {assessment.warnings || 0} warnings
                </div>
                <p className="dum-help">
                    Quality charts for <strong>Included</strong> attributes from Step 2
                    (source + derived). Where you Accepted a transform, charts use those typed
                    values (not raw cells). Split composites without Accept still show source
                    text until Configure → Accept. Core runs after import.
                </p>
                {readiness === "not_ready" ? (
                    <div className="dum-transform-hint is-warning" style={{ marginBottom: 12 }}>
                        Currently selected attributes do not satisfy Core filtering (need 4
                        eligible numeric candidates). Go back to Schema and re-select / include
                        attributes (Include, semantic type, or Configure transforms). Next is
                        disabled until Core readiness is ready.
                    </div>
                ) : null}
                {(assessment.missing_overview || []).slice(0, 12).length ? (
                    <div className="dum-miss-bar-wrap">
                        <strong style={{ fontSize: 13 }}>
                            Missing rate (top · included attributes)
                        </strong>
                        {(assessment.missing_overview || []).slice(0, 12).map((row) => {
                            const typeTag = nonPreferenceTypeTag(row.semantic_type);
                            return (
                            <div className="dum-miss-row" key={row.name + "-" + (row.kind || "")}>
                                <span className="dum-miss-name" title={row.name}>
                                    {row.name}
                                    {row.kind === "derived" ? " · derived" : ""}
                                </span>
                                <span className="dum-miss-tag">{typeTag}</span>
                                <div className="dum-miss-track">
                                    <div
                                        className="dum-miss-fill"
                                        style={{ width: `${Math.min(100, row.missing_pct || 0)}%` }}
                                    />
                                </div>
                                <span>{row.missing_pct}%</span>
                            </div>
                            );
                        })}
                    </div>
                ) : null}
                {dists.length ? (
                    <div>
                        <strong style={{ fontSize: 13 }}>Attribute distributions</strong>
                        <p className="dum-help">
                            Charts follow semantic type. Green “Accepted” means Step 2 typed
                            values. Continuous charts can switch P1–P99 vs full range. Outliers
                            are counted, not deleted.
                        </p>
                        <div className="dum-dist-grid">
                            {dists.map((dist) => (
                                <DistCard key={dist.name + "-" + dist.kind} dist={dist} />
                            ))}
                        </div>
                    </div>
                ) : (
                    <div className="dum-transform-hint is-warning" style={{ marginBottom: 12 }}>
                        {step3Refreshing
                            ? "Loading distribution charts…"
                            : "No distribution charts yet. Click “Refresh quality + charts”."}
                    </div>
                )}
                {(assessment.issues || []).length ? (
                    (assessment.issues || []).map((issue, i) => (
                        <div
                            key={i}
                            className={
                                "dum-issue" +
                                (issue.severity === "error"
                                    ? " dum-issue-error"
                                    : issue.severity === "info"
                                      ? " dum-issue-info"
                                      : " dum-issue-warning")
                            }
                        >
                            <strong>
                                [{issue.severity}] {issue.code}
                            </strong>
                            <div>{issue.message}</div>
                            {issue.fields && issue.fields.length ? (
                                <div className="dum-help">Fields: {issue.fields.join(", ")}</div>
                            ) : null}
                            {issue.examples && issue.examples.length ? (
                                <div className="dum-help">
                                    Example row indexes: {issue.examples.join(", ")}
                                </div>
                            ) : null}
                        </div>
                    ))
                ) : (
                    <p className="dum-help">No issues reported.</p>
                )}
                {status === "passed_with_warnings" ? (
                    <label className="dum-check">
                        <input
                            type="checkbox"
                            checked={!!this.state.warningsAck}
                            onChange={(e) => this.setState({ warningsAck: e.target.checked })}
                        />
                        <span>I have read the warnings and want to continue without cleaning.</span>
                    </label>
                ) : null}
                {status === "rejected" ? (
                    <p className="dum-error">
                        Import is disabled. Replace the file or adjust schema roles, then re-run
                        assessment.
                    </p>
                ) : null}
            </div>
        );
    }

    renderStep4() {
        const { upload, displayName, description, entityType, warningsAck } = this.state;
        const assessment = (upload && upload.assessment) || {};
        const schema = (upload && upload.schema) || {};
        return (
            <div>
                <div className="dum-summary-grid">
                    <div>
                        <strong>Name</strong>
                        <span>{displayName || schema.display_name}</span>
                    </div>
                    <div>
                        <strong>Entity type</strong>
                        <span>{entityType || schema.entity_type}</span>
                    </div>
                    <div>
                        <strong>File</strong>
                        <span>
                            {(upload && upload.original_filename) || "—"} ·{" "}
                            {(upload && upload.sha256 && upload.sha256.slice(0, 12)) || ""}…
                        </span>
                    </div>
                    <div>
                        <strong>Validation</strong>
                        <span>{validationStatus(assessment) || "—"}</span>
                    </div>
                    <div>
                        <strong>Core readiness</strong>
                        <span>{readinessStatus(assessment) || "—"}</span>
                    </div>
                    <div>
                        <strong>Size</strong>
                        <span>
                            {assessment.row_count} × {assessment.column_count}
                        </span>
                    </div>
                    <div>
                        <strong>Potential Core</strong>
                        <span>
                            {(assessment.potential_core4_candidates || []).join(", ") || "—"}
                        </span>
                    </div>
                </div>
                <p className="dum-help">{description || schema.description}</p>
                <p className="dum-help">
                    Original values remain unchanged. Upload does not drop rows. Core selection
                    still requires exactly four monotonic numeric columns with confirmed directions.
                    Car-specific validators may not apply to other domains.
                </p>
                {readinessStatus(assessment) === "not_ready" ? (
                    <div className="dum-transform-hint is-warning" style={{ marginBottom: 12 }}>
                        Currently selected attributes do not satisfy Core filtering. Go back to
                        Schema and re-select / include attributes before importing.
                    </div>
                ) : null}
                {validationStatus(assessment) === "passed_with_warnings" && !warningsAck ? (
                    <label className="dum-check">
                        <input
                            type="checkbox"
                            checked={!!warningsAck}
                            onChange={(e) => this.setState({ warningsAck: e.target.checked })}
                        />
                        <span>I acknowledge warnings and proceed to import.</span>
                    </label>
                ) : null}
            </div>
        );
    }

    render() {
        const { step, busy, error, upload } = this.state;
        const assessment = upload && upload.assessment;
        const rejected = assessment && validationStatus(assessment) === "rejected";
        const core4NotReady = assessment && readinessStatus(assessment) === "not_ready";
        return (
            <div className="dum-back" role="presentation" onClick={this.close}>
                <div
                    className="dum-modal"
                    role="dialog"
                    aria-modal="true"
                    onClick={(e) => e.stopPropagation()}
                >
                    <div className="dum-header">
                        <div className="dum-header-text">
                            <h2>Upload Dataset</h2>
                            <p>
                                Parse, confirm schema, diagnose quality — then register a version
                                for Prepare Data Step 1.
                            </p>
                        </div>
                        <button type="button" className="dum-close" onClick={this.close} aria-label="Close">
                            ×
                        </button>
                    </div>
                    <div className="dum-steps">
                        {STEPS.map((s) => (
                            <span
                                key={s.id}
                                className={
                                    "dum-step-pill" +
                                    (s.id === step ? " is-on" : "") +
                                    (s.id < step ? " is-done" : "")
                                }
                            >
                                {s.id}. {s.title}
                            </span>
                        ))}
                    </div>
                    <div
                        className="dum-body"
                        ref={(el) => {
                            this.bodyRef = el;
                        }}
                    >
                        {error ? (
                            <div
                                className="dum-error"
                                ref={(el) => {
                                    this.errorBannerRef = el;
                                }}
                            >
                                {error}
                            </div>
                        ) : null}
                        {!error && step === 3 && core4NotReady ? (
                            <div
                                className="dum-error"
                                ref={(el) => {
                                    this.errorBannerRef = el;
                                }}
                            >
                                Currently selected attributes do not satisfy Core filtering
                                (need 4 eligible numeric candidates). Please go back and re-select
                                attributes.
                            </div>
                        ) : null}
                        {busy ? <p className="dum-help">Working…</p> : null}
                        {step === 1 ? this.renderStep1() : null}
                        {step === 2 ? this.renderStep2() : null}
                        {step === 3 ? this.renderStep3() : null}
                        {step === 4 ? this.renderStep4() : null}
                    </div>
                    <div className="dum-footer">
                        <button type="button" onClick={this.close} disabled={busy}>
                            Cancel
                        </button>
                        <div className="dum-footer-right">
                            <button
                                type="button"
                                className="dum-btn-back"
                                onClick={this.goBack}
                                disabled={busy || step <= 1}
                            >
                                Back
                            </button>
                            {step < 4 ? (
                                <button
                                    type="button"
                                    className="styled-button"
                                    onClick={this.goNext}
                                    disabled={
                                        busy ||
                                        (step === 3 && rejected) ||
                                        (step === 3 && core4NotReady)
                                    }
                                    title={
                                        step === 3 && core4NotReady
                                            ? "Core is not ready — go back and re-select attributes"
                                            : undefined
                                    }
                                >
                                    Next
                                </button>
                            ) : (
                                <button
                                    type="button"
                                    className="styled-button"
                                    onClick={this.doImport}
                                    disabled={
                                        busy ||
                                        rejected ||
                                        core4NotReady ||
                                        (assessment &&
                                            validationStatus(assessment) === "passed_with_warnings" &&
                                            !this.state.warningsAck)
                                    }
                                    title={
                                        core4NotReady
                                            ? "Core is not ready — go back and re-select attributes"
                                            : undefined
                                    }
                                >
                                    Import
                                </button>
                            )}
                        </div>
                    </div>
                </div>
                {this.state.deleteDraft ? (
                    <div
                        className="dum-confirm-back"
                        role="dialog"
                        aria-modal="true"
                        onClick={(e) => e.stopPropagation()}
                    >
                        <div className="dum-confirm">
                            <h4>Delete this draft?</h4>
                            <p>
                                Delete{" "}
                                <strong>
                                    {this.state.deleteDraft.display_name ||
                                        this.state.deleteDraft.upload_id}
                                </strong>{" "}
                                (<code>{this.state.deleteDraft.upload_id}</code>)? The saved
                                upload draft will be removed. This cannot be undone.
                            </p>
                            <div className="dum-confirm-actions">
                                <button
                                    type="button"
                                    className="dum-btn-back dum-confirm-cancel"
                                    disabled={busy}
                                    onClick={() => this.setState({ deleteDraft: null })}
                                >
                                    Cancel
                                </button>
                                <button
                                    type="button"
                                    className="styled-button dum-draft-delete"
                                    disabled={busy}
                                    onClick={this.confirmDeleteDraft}
                                >
                                    Delete
                                </button>
                            </div>
                        </div>
                    </div>
                ) : null}
            </div>
        );
    }
}

export default DatasetUploadModal;
