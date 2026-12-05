// src/components/InteractionPage.js
import React, { Component } from "react";
import Chart from "chart.js";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";
import "../css/InteractionPage.css";
import "../css/ComparisonExperiment.css";
import PreferenceSpace from "./PreferenceSpace";
import AlgHelpIcon, { ALG_TOOLTIP_AA, ALG_TOOLTIP_EA } from "./AlgHelpIcon";
import PairExplanationCard from "./PairExplanationCard";
import PreferencePortraitCard from "./PreferencePortraitCard";
import FinalCredibilityPanel from "./FinalCredibilityPanel";
import CandidateQuestionsPanel from "./CandidateQuestionsPanel";
import {
    setActiveComponent,
    updateConvexHull,
    setInferenceAlgorithm,
    setPendingModelRunId,
    setTrainingAlgorithm,
    setTrainingPrefill,
    setReturnToComparison,
} from "../actions";
import { connect } from "react-redux";
import {
    fetchTrainingRuns,
    fetchTrainingRun,
    fetchRuns,
    fetchEnhancedPools,
    createComparisonExperiment,
    fetchComparisonExperiment,
    fetchComparisonArm,
    continueComparisonExperiment,
} from "../api/preprocessApi";
import ComparisonReport from "./ComparisonReport";
import ComparisonDual from "./ComparisonDual";
import { choiceFor, frameFor, maxRound } from "./comparisonPlayback";
import {
    buildTrainingPrefill,
    formatPoolUpdated,
    groupComparisonConfigs,
} from "./comparisonConfigTable";
import { loadLastTrainingDataset } from "./lastTrainingDataset";
import { groupTableColPercents } from "./groupTableLayout";
import "../css/TrainingPage.css";
import "../css/SupplementAttrModal.css";
const ATTR_FALLBACK = ["year", "price", "mileage", "tax", "mpg", "engineSize"];

function datasetSourceLabel(id) {
    const d = String(id || "").toLowerCase();
    if (!d) return "—";
    if (d === "ukaudi" || d === "uk_audi" || d === "audi") return "uk-audi";
    return String(id);
}

function filterAttrsOf(run) {
    const named = ((run && run.filter_attrs) || [])
        .map((a) => String(a).trim())
        .filter(Boolean);
    if (named.length) return named;
    const fv = (run && run.filter_values) || {};
    return Object.keys(fv).filter((k) => Array.isArray(fv[k]) && fv[k].length);
}

function filterValuesOf(run, attr) {
    const fv = (run && run.filter_values) || {};
    const vals = fv[attr];
    return Array.isArray(vals) ? vals.map((v) => String(v)) : [];
}

function enrichRunWithFilters(run) {
    if (!run) return run;
    if (filterAttrsOf(run).length) return run;
    const last = loadLastTrainingDataset();
    if (!last) return run;
    const sameConfig = last.config_id && run.config_id && last.config_id === run.config_id;
    const samePool =
        last.enhanced_pool_id &&
        run.enhanced_pool_id &&
        last.enhanced_pool_id === run.enhanced_pool_id;
    const sameDataset =
        last.dataset_id && run.dataset_id && last.dataset_id === run.dataset_id;
    if (!sameConfig && !samePool && !sameDataset) return run;
    const fa = last.filter_attrs || [];
    const fv = last.filter_values || {};
    if (!fa.length && !Object.keys(fv).length) return run;
    return { ...run, filter_attrs: fa, filter_values: fv };
}

function formatAttrLabels(attrs) {
    const special = {
        mpg: "MPG",
        enginesize: "EngineSize",
        year: "Year",
        price: "Price",
        mileage: "Mileage",
        tax: "Tax",
        economy_score: "Economy",
        condition_score: "Condition",
        comfort_score: "Comfort",
        maintenance_score: "Maintenance",
        family_score: "Family",
        sportiness_score: "Sportiness",
        tech_score: "Technology",
        appearance_score: "Appearance",
        safety_score: "Safety",
        reliability_score: "Reliability",
    };
    return (attrs || []).map((a) => {
        const key = String(a || "").trim();
        const low = key.toLowerCase();
        if (special[low]) return special[low];
        if (key.endsWith("_score")) {
            const base = key.slice(0, -"_score".length);
            return base ? base.charAt(0).toUpperCase() + base.slice(1) : key;
        }
        if (!key) return key;
        return key.charAt(0).toUpperCase() + key.slice(1);
    });
}

/** Ensure header count matches data dimensionality (pad mpg / engineSize when needed). */
function resolveAttrLabels(labels, attrs, dataLen) {
    let labs = labels && labels.length
        ? [...labels]
        : formatAttrLabels(attrs && attrs.length ? attrs : ATTR_FALLBACK);
    const fallback = formatAttrLabels(ATTR_FALLBACK);
    if (dataLen != null && dataLen > 0) {
        while (labs.length < dataLen) {
            labs.push(fallback[labs.length] || `Attr${labs.length + 1}`);
        }
        if (labs.length > dataLen) labs = labs.slice(0, dataLen);
    }
    return labs;
}

function EntityAttrHeader({ labels, trailing }) {
    const cols = labels && labels.length ? labels : formatAttrLabels(ATTR_FALLBACK);
    const cell = (text, key) => (
        <th key={key}>
            <div className="attr-th-scroll">{text}</div>
        </th>
    );
    return (
        <tr>
            {cell("Entity", "entity")}
            {cols.map((lab, i) => cell(lab, `${lab}-${i}`))}
            {trailing ? cell("", "choose") : null}
        </tr>
    );
}

const TreeNode = ({ node, path, highlightPath, attributeLabels, leafCaption }) => {
    if (!node) return null;
    const dataLen = (node.p1 && node.p1.length) || (node.p2 && node.p2.length) || 0;
    const labels = resolveAttrLabels(attributeLabels, null, dataLen);
    const isHighlighted =
        Array.isArray(highlightPath) &&
        path.length <= highlightPath.length &&
        path.every((dir, i) => highlightPath[i] === dir);

    const tableBody = (p1, p2) => (
        <table className="car-table">
            <thead>
                <EntityAttrHeader labels={labels} />
                            </thead>
                            <tbody>
                                <tr>
                                    <td>1</td>
                    {(p1 || []).map((attribute, index) => (
                                        <td key={index}>{attribute}</td>
                                    ))}
                                </tr>
                {p2 ? (
                                <tr>
                                    <td>2</td>
                        {p2.map((attribute, index) => (
                                        <td key={index}>{attribute}</td>
                                    ))}
                                </tr>
                ) : null}
                            </tbody>
                        </table>
    );

    if (node.left && node.right) {
        return (
            <ul>
                <li>
                    <a
                        href="#"
                        style={{
                            backgroundColor: isHighlighted ? "#ffb581" : "",
                            color: isHighlighted ? "#000" : ""
                        }}
                    >
                    {node.p1 && node.p2 ? (
                        <>
                        <p>Question</p>
                        {tableBody(node.p1, node.p2)}
                        </>
                    ) : node.p1 ? (
                        <>
                        <p>{leafCaption || "Preview entity"}</p>
                        {tableBody(node.p1, null)}
                        </>
                    ) : (
                        "No Entity Information Available"
                    )}
                    </a>
                    <ul>
                        {node.left && (
                            <li>
                                <TreeNode
                                    node={node.left}
                                    path={[...path, "left"]}
                                    highlightPath={highlightPath}
                                    attributeLabels={labels}
                                    leafCaption={leafCaption}
                                />
                            </li>
                        )}
                        {node.right && (
                            <li>
                                <TreeNode
                                    node={node.right}
                                    path={[...path, "right"]}
                                    highlightPath={highlightPath}
                                    attributeLabels={labels}
                                    leafCaption={leafCaption}
                                />
                            </li>
                        )}
                    </ul>
                </li>
            </ul>
        );
    }
        return (
            <ul>
                <li>
                    <a
                        href="#"
                        style={{
                            backgroundColor: isHighlighted ? "#ffb581" : "",
                            color: isHighlighted ? "#000" : ""
                        }}
                    >
                    {node.p1 && node.p2 ? (
                        <>
                        <p>Question</p>
                    {tableBody(node.p1, node.p2)}
                        </>
                    ) : node.p1 ? (
                        <>
                    <p>{leafCaption || "Preview entity"}</p>
                    {tableBody(node.p1, null)}
                        </>
                    ) : (
                        "No Entity Information Available"
                    )}
                    </a>
                </li>
            </ul>
        );
};

/** Renders LLM-style **bold** segments; unclosed ** at end of stream stays literal until closed. */
function renderTextWithBold(text) {
    if (text == null || text === "") return null;
    const s = String(text);
    const parts = s.split(/\*\*/);
    const nodes = [];
    for (let i = 0; i < parts.length; i++) {
        const key = `mb-${i}`;
        if (i % 2 === 0) {
            nodes.push(<span key={key}>{parts[i]}</span>);
        } else if (i === parts.length - 1) {
            nodes.push(
                <span key={key}>
                    **{parts[i]}
                </span>
            );
        } else {
            nodes.push(<strong key={key}>{parts[i]}</strong>);
        }
    }
    return nodes;
}

class InteractionPage extends Component {
    constructor(props) {
        super(props);
        this.state = {
            description: "No description available yet.",
            analysis: "No analysis available yet.",
            distanceHistory: [],
            treeData: null,
            highlightPath: [],
            dataGroup1: [],
            dataGroup2: [],
            questionNumber: null,
            path: [],
            extVec: [],
            inferenceComplete: false, 
            hyperplanes: [],
            serverAlgorithm: null,
            sessionStarted: false,
            modelParams: {
                threshold: 0.25,
                trainingSize: 1000,
                actionSpaceSize: 5
            },
            inferenceError: null,
            treeLoading: false,
            treeZoom: 1,
            modelRuns: [],
            selectedModelRunId: null,
            selectedModelRun: null,
            coreDetailsOpen: false,
            modelRunsError: null,
            displayAttributes: ["year", "price", "mileage", "tax"],
            displayAttributeLabels: ["Year", "Price", "Mileage", "Tax"],
            pairExplanation: null,
            preferencePortrait: null,
            candidateQuestions: null,
            finalCredibility: null,
            showingFinalResult: false,
            comparisonSetupOpen: false,
            comparisonViewOpen: false,
            comparisonSetupStep: "select",
            comparisonReadyOnly: false,
            comparisonCatalogLoading: false,
            comparisonGroups: [],
            comparisonAllRuns: [],
            comparisonPools: [],
            comparisonExpandedPools: {},
            selectedComparisonSignature: null,
            selectedComparisonRow: null,
            comparisonStatus: null,
            comparisonExperimentId: null,
            comparisonMeta: null,
            comparisonError: null,
            comparisonPlaying: false,
            comparisonRound: 1,
            comparisonPhaseInRound: "before",
            comparisonArm: null,
            comparisonTrace: null,
            comparisonOrder: ["AA", "EA"],
            replayChoice: null,
            armTraces: {},
            dualFocus: "both",
            dualRound: 1,
            dualPhase: "before",
            cmpAaId: "",
            cmpEaId: "",
            hiddenUtility: {},
        };
        this.distanceChartRef = React.createRef();
        this.utilityRangeChartRef = React.createRef();
        this.treeContainerRef = React.createRef();
        this.socket = null;
        this.distanceChart = null;
        this.descriptionRef = React.createRef();
        this.analysisRef = React.createRef();
    }

    /** Scroll I-Tree viewport so the root node sits in the horizontal center. */
    centerTreeRootInView = () => {
        const el = this.treeContainerRef.current;
        if (!el) return;
        const run = () => {
            const rootLink =
                el.querySelector(".tree-inner > ul > li > a") ||
                el.querySelector("ul > li > a");
            if (!rootLink) return;
            const elRect = el.getBoundingClientRect();
            const rootRect = rootLink.getBoundingClientRect();
            const delta =
                rootRect.left + rootRect.width / 2 - (elRect.left + elRect.width / 2);
            el.scrollLeft += delta;
        };
        requestAnimationFrame(() => requestAnimationFrame(run));
        setTimeout(run, 80);
    };

    setTreeZoom = (next) => {
        const z = Math.min(2, Math.max(0.2, Math.round(next * 100) / 100));
        this.setState({ treeZoom: z });
    };

    zoomTreeIn = () => this.setTreeZoom(this.state.treeZoom + 0.1);
    zoomTreeOut = () => this.setTreeZoom(this.state.treeZoom - 0.1);
    resetTreeZoom = () => this.setTreeZoom(1);

    /** Shrink until the whole tree roughly fits the viewport. */
    fitTreeToView = () => {
        const el = this.treeContainerRef.current;
        if (!el) return;
        const inner = el.querySelector(".tree-inner");
        if (!inner) return;
        const prev = inner.style.transform;
        inner.style.transform = "scale(1)";
        const sw = inner.scrollWidth || inner.offsetWidth;
        const sh = inner.scrollHeight || inner.offsetHeight;
        inner.style.transform = prev;
        const pad = 24;
        const zx = (el.clientWidth - pad) / Math.max(sw, 1);
        const zy = (el.clientHeight - pad) / Math.max(sh, 1);
        const z = Math.min(1, zx, zy);
        this.setTreeZoom(Math.max(0.2, z));
        setTimeout(() => this.centerTreeRootInView(), 60);
    };

    componentDidMount() {
        this.loadModelRuns();
    }

    componentDidUpdate(prevProps, prevState) {
        // Scroll the description pane to the bottom
        if (this.state.description !== prevState.description && this.descriptionRef.current) {
            this.descriptionRef.current.scrollTop = this.descriptionRef.current.scrollHeight;
        }
        
        // Scroll the analysis pane to the bottom
        if (this.state.analysis !== prevState.analysis && this.analysisRef.current) {
            this.analysisRef.current.scrollTop = this.analysisRef.current.scrollHeight;
        }

        if (this.state.treeData !== prevState.treeData) {
            this.centerTreeRootInView();
        }
        if (
            this.state.treeZoom !== prevState.treeZoom ||
            (this.state.treeData && this.state.treeData !== prevState.treeData)
        ) {
            // Re-center after zoom / layout settle
            setTimeout(() => this.centerTreeRootInView(), 40);
        }
        if (
            this.props.returnToComparison &&
            this.props.returnToComparison !== prevProps.returnToComparison &&
            this.props.returnToComparison.reopen
        ) {
            this.restoreComparisonReturn();
        }
    }

    loadModelRuns = async () => {
        try {
            const data = await fetchTrainingRuns({ status: "completed" });
            const runs = ((data && data.runs) || []).map(enrichRunWithFilters);
            const pending = this.props.pendingModelRunId;
            let selectedId = null;
            let selected = null;
            if (pending && runs.some((r) => r.model_run_id === pending)) {
                selectedId = pending;
            } else if (runs.length) {
                selectedId = runs[0].model_run_id;
            }
            if (selectedId) {
                selected = enrichRunWithFilters(await fetchTrainingRun(selectedId));
            }
            this.setState(
                {
                    modelRuns: runs,
                    selectedModelRunId: selectedId,
                    selectedModelRun: selected,
                    modelRunsError: null,
                },
                () => {
                    if (selected) this.applyModelRunToState(selected);
                    if (pending && this.props.clearPendingModelRunId) {
                        this.props.clearPendingModelRunId();
                    }
                }
            );
        } catch (e) {
            this.setState({
                modelRunsError: String(e && e.message ? e.message : e),
            });
        }
    };

    applyModelRunToState = (run) => {
        if (!run) return;
        const attrs =
            run.attributes && run.attributes.length
                ? run.attributes
                : [
                      ...(run.selected_core_attributes || []),
                      ...(run.selected_supplement_attributes || []),
                  ];
        const fallback = attrs.length ? attrs : ATTR_FALLBACK;
        this.setState({
            modelParams: {
                threshold: Number(run.epsilon),
                trainingSize: Number(run.epochs),
                actionSpaceSize: Number(run.action_space),
            },
            displayAttributes: fallback,
            displayAttributeLabels: formatAttrLabels(fallback),
        });
        if (run.algorithm && this.props.setInferenceAlgorithm) {
            this.props.setInferenceAlgorithm(run.algorithm);
        }
    };

    selectModelRun = async (modelRunId) => {
        if (this.state.sessionStarted) return;
        this.setState({ selectedModelRunId: modelRunId });
        try {
            const run = enrichRunWithFilters(await fetchTrainingRun(modelRunId));
            this.setState({ selectedModelRun: run, modelRunsError: null });
            this.applyModelRunToState(run);
        } catch (e) {
            this.setState({
                modelRunsError: String(e && e.message ? e.message : e),
            });
        }
    };

    formatDirection = (attr, dirs) => {
        const raw = (dirs && dirs[attr]) || "";
        if (raw === "higher_is_better" || raw === "higher_better") return "higher is better";
        if (raw === "lower_is_better" || raw === "lower_better") return "lower is better";
        return raw || "direction not set";
    };

    strategyLabel = (mode) => {
        if (mode === "strict") return "strict skyline";
        if (!mode) return "—";
        return mode === "near_skyline" || String(mode).includes("near")
            ? "near-skyline ×2.5"
            : String(mode);
    };

    beginInference = () => {
        if (this.state.sessionStarted) return;
        if (!this.state.selectedModelRunId) {
            this.setState({
                inferenceError: "Select a completed model run first.",
            });
            return;
        }
        this.setState(
            {
                sessionStarted: true,
                inferenceError: null,
                treeLoading: true,
                treeData: null,
                treeZoom: 1,
                pairExplanation: null,
                preferencePortrait: null,
                candidateQuestions: null,
                finalCredibility: null,
                showingFinalResult: false,
            },
            () => this.startWebSocket()
        );
    };

    attrsOf = (run) => {
        if (!run) return [];
        if (run.attributes && run.attributes.length) return run.attributes;
        return [
            ...(run.selected_core_attributes || []),
            ...(run.selected_supplement_attributes || []),
        ];
    };

    equalUtility = (attrs) => {
        const utility = {};
        attrs.forEach((attr) => {
            utility[attr] = 50;
        });
        return utility;
    };

    setHiddenUtilitySlider = (attr, raw) => {
        const v = Math.max(0, Math.min(100, Number(raw)));
        this.setState({
            hiddenUtility: {
                ...this.state.hiddenUtility,
                [attr]: Number.isNaN(v) ? 0 : v,
            },
        });
    };

    hiddenUtilityShare = (attr) => {
        const values = Object.values(this.state.hiddenUtility || {});
        const total = values.reduce((s, v) => s + Math.max(0, Number(v) || 0), 0);
        if (total <= 0) return 0;
        return Math.max(0, Number(this.state.hiddenUtility[attr]) || 0) / total;
    };

    restoreComparisonReturn = () => {
        const ret = this.props.returnToComparison;
        if (!ret || !ret.signature || !ret.reopen) return;
        this.setState(
            {
                comparisonSetupOpen: true,
                comparisonSetupStep: "select",
                comparisonError: null,
                selectedComparisonSignature: ret.signature,
            },
            () => {
                this.loadComparisonCatalog().then(() => {
                    if (this.props.clearReturnToComparison) {
                        this.props.clearReturnToComparison();
                    }
                });
            }
        );
    };

    loadComparisonCatalog = async () => {
        this.setState({ comparisonCatalogLoading: true });
        try {
            const datasetLabel = (id) => {
                const d = String(id || "ukaudi").toLowerCase();
                if (d === "ukaudi" || d === "uk_audi" || d === "audi") return "uk-audi";
                return d;
            };
            const [trainData, reg, legacy] = await Promise.all([
                fetchTrainingRuns().catch(() => ({ runs: [] })),
                fetchRuns(null, { runType: "enhanced_pool", status: "completed" }).catch(
                    () => ({ runs: [] })
                ),
                fetchEnhancedPools().catch(() => ({ pools: [] })),
            ]);
            const runs = (trainData && trainData.runs) || [];
            const fromReg = (reg.runs || []).map((r) => ({
                id: r.run_id,
                display_name: r.display_name || r.run_id,
                status: r.status,
                created_at: r.created_at,
                updated_at: r.updated_at || r.created_at,
                dataset_id: r.dataset_id || "ukaudi",
                dataset_label: datasetLabel(r.dataset_id || "ukaudi"),
            }));
            const seen = new Set(fromReg.map((x) => x.id));
            const fromLegacy = (legacy.pools || [])
                .filter((p) => (p.source === "legacy" || p.file) && !seen.has(p.enhanced_pool_id || p.file))
                .map((p) => ({
                    id: p.enhanced_pool_id || p.file,
                    display_name: p.display_name || p.file,
                    status: p.status || "completed",
                    created_at: p.created_at,
                    updated_at: p.updated_at || p.created_at,
                    dataset_id: p.dataset_id || "ukaudi",
                    dataset_label: datasetLabel(p.dataset_id || "ukaudi"),
                }));
            const pools = fromReg.concat(fromLegacy);
            const { groups } = groupComparisonConfigs(runs, pools, {
                readyOnly: this.state.comparisonReadyOnly,
            });
            const expanded = { ...(this.state.comparisonExpandedPools || {}) };
            groups.forEach((g) => {
                if (expanded[g.key] == null) expanded[g.key] = false;
            });
            let selectedRow = null;
            const sig = this.state.selectedComparisonSignature;
            if (sig) {
                groups.forEach((g) => {
                    g.rows.forEach((row) => {
                        if (row.signature === sig) selectedRow = row;
                    });
                });
            }
            const selectedGroup = selectedRow && groups.find((g) => g.rows.includes(selectedRow));
            if (selectedGroup && expanded[selectedGroup.key] == null) expanded[selectedGroup.key] = false;
            this.setState({
                comparisonAllRuns: runs,
                comparisonPools: pools,
                comparisonGroups: groups,
                comparisonExpandedPools: expanded,
                comparisonCatalogLoading: false,
                selectedComparisonRow: selectedRow,
                cmpAaId:
                    selectedRow && selectedRow.aa && selectedRow.aa.model_run_id
                        ? selectedRow.aa.model_run_id
                        : "",
                cmpEaId:
                    selectedRow && selectedRow.ea && selectedRow.ea.model_run_id
                        ? selectedRow.ea.model_run_id
                        : "",
            });
        } catch (e) {
            this.setState({
                comparisonCatalogLoading: false,
                comparisonError: String(e && e.message ? e.message : e),
            });
        }
    };

    rebuildComparisonGroups = (readyOnly) => {
        const { groups } = groupComparisonConfigs(
            this.state.comparisonAllRuns,
            this.state.comparisonPools,
            { readyOnly }
        );
        this.setState({ comparisonReadyOnly: readyOnly, comparisonGroups: groups });
    };

    openComparisonSetup = () => {
        this.setState(
            {
                comparisonSetupOpen: true,
                comparisonSetupStep: "select",
                comparisonError: null,
                comparisonOrder: ["AA", "EA"],
            },
            () => this.loadComparisonCatalog()
        );
    };

    selectComparisonRow = (row) => {
        if (!row || !row.ready) return;
        this.setState({
            selectedComparisonSignature: row.signature,
            selectedComparisonRow: row,
            cmpAaId: row.aa.model_run_id,
            cmpEaId: row.ea.model_run_id,
            hiddenUtility: this.equalUtility(row.attributes || []),
        });
    };

    continueComparisonPreference = () => {
        const row = this.state.selectedComparisonRow;
        if (!row || !row.ready) {
            this.setState({ comparisonError: "Select a ready AA/EA configuration first." });
            return;
        }
        this.setState({
            comparisonSetupStep: "preference",
            comparisonError: null,
            hiddenUtility: this.equalUtility(row.attributes || []),
        });
    };

    trainMissingArm = (row, algorithm) => {
        const prefill = buildTrainingPrefill(row, algorithm);
        if (this.props.setTrainingAlgorithm) {
            this.props.setTrainingAlgorithm(algorithm);
        }
        if (this.props.setTrainingPrefill) {
            this.props.setTrainingPrefill(prefill);
        }
        if (this.props.setReturnToComparison) {
            this.props.setReturnToComparison({
                signature: row.signature,
                enhanced_pool_id: row.enhanced_pool_id,
                config_id: row.config_id,
                algorithm,
                reopen: false,
            });
        }
        this.setState({ comparisonSetupOpen: false });
        if (this.props.goTraining) {
            this.props.goTraining();
        }
    };

    runStatusClass = (status) => {
        const s = String(status || "").toLowerCase();
        if (s === "completed") return "run-status run-status-completed";
        if (s === "running" || s === "pending") return "run-status run-status-running";
        if (s === "failed" || s === "cancelled") return "run-status run-status-failed";
        if (s === "incompatible") return "run-status run-status-partial";
        return "run-status";
    };

    renderArmStatusCell = (row, algorithm) => {
        const arm = algorithm === "EA" ? row.ea : row.aa;
        if (!arm || arm.kind === "missing") {
            return (
                <button
                    type="button"
                    className="cmp-train-link"
                    onClick={() => this.trainMissingArm(row, algorithm)}
                >
                    Train {algorithm}
                </button>
            );
        }
        if (arm.kind === "completed") {
            return (
                <div className="cmp-arm-cell">
                    <span className={this.runStatusClass("completed")}>Completed</span>
                    <code className="cmp-run-id">{arm.model_run_id}</code>
                </div>
            );
        }
        if (arm.kind === "running") {
            return (
                <div className="cmp-arm-cell">
                    <span className={this.runStatusClass("running")}>Running</span>
                    <code className="cmp-run-id">{arm.model_run_id}</code>
                </div>
            );
        }
        if (arm.kind === "failed") {
            return (
                <div className="cmp-arm-cell">
                    <span className={this.runStatusClass("failed")}>Failed</span>
                    <button
                        type="button"
                        className="cmp-train-link"
                        onClick={() => this.trainMissingArm(row, algorithm)}
                    >
                        Retry Training
                    </button>
                </div>
            );
        }
        return (
            <div className="cmp-arm-cell">
                <span className={this.runStatusClass("incompatible")}>Incompatible</span>
                <button
                    type="button"
                    className="cmp-train-link"
                    onClick={() => this.trainMissingArm(row, algorithm)}
                >
                    Train {algorithm}
                </button>
            </div>
        );
    };

    clearReplayTimer = () => {
        if (this._replayTimer) {
            window.clearTimeout(this._replayTimer);
            this._replayTimer = null;
        }
    };

    clearCmpPoll = () => {
        if (this._cmpPoll) {
            window.clearInterval(this._cmpPoll);
            this._cmpPoll = null;
        }
    };

    startComparison = async () => {
        if (!this.state.cmpAaId || !this.state.cmpEaId) {
            this.setState({ comparisonError: "Select a completed AA run and a compatible EA run." });
            return;
        }
        this.setState({ comparisonError: null });
        try {
            const meta = await createComparisonExperiment({
                aa_model_run_id: this.state.cmpAaId,
                ea_model_run_id: this.state.cmpEaId,
                hidden_utility: this.state.hiddenUtility,
                order: this.state.comparisonOrder,
            });
            this._replayStartedFor = null;
            this.setState({
                comparisonSetupOpen: false,
                comparisonViewOpen: false,
                comparisonStatus: "running",
                comparisonExperimentId: meta.experiment_id,
                comparisonMeta: { ...meta, progress_round: 0 },
                comparisonShared: meta.shared,
                comparisonPlaying: false,
                comparisonRound: 1,
                highlightPath: [],
                replayChoice: null,
                sessionStarted: true,
                treeLoading: true,
                treeData: null,
                treeZoom: 1,
                serverAlgorithm: (this.state.comparisonOrder || ["AA"])[0] || "AA",
            }, () => {
                const section = document.querySelector(".infer-root .content-wrapper");
                if (section && section.scrollIntoView) {
                    section.scrollIntoView({ behavior: "smooth", block: "start" });
                }
            });
            this.clearCmpPoll();
            this._cmpPoll = window.setInterval(() => this.pollComparison(), 1500);
            this.pollComparison();
        } catch (e) {
            this.setState({ comparisonError: String(e && e.message ? e.message : e) });
        }
    };

    pollComparison = async () => {
        const id = this.state.comparisonExperimentId;
        if (!id) return;
        try {
            const meta = await fetchComparisonExperiment(id);
            const status = this.state.comparisonStatus;
            const expectedAlg = this.state.serverAlgorithm;
            const nextMeta = { ...meta };
            // Drop stale polls from the previous arm (e.g. AA finished at round 3)
            // after Continue has already switched the UI to the next algorithm.
            if (status === "running" && expectedAlg) {
                const stalePrevArm =
                    meta.status === "arm_ready" &&
                    meta.current_algorithm &&
                    meta.current_algorithm !== expectedAlg &&
                    !(meta.completed_algorithms || []).includes(expectedAlg);
                if (stalePrevArm) {
                    nextMeta.status = "running";
                    nextMeta.current_algorithm = expectedAlg;
                    nextMeta.phase = "loading_model";
                    nextMeta.progress_round = 0;
                } else if (
                    meta.phase === "loading_model" ||
                    meta.phase === "building_tree" ||
                    (meta.current_algorithm === expectedAlg && !(meta.progress_round > 0))
                ) {
                    nextMeta.progress_round = 0;
                }
            }
            this.setState({
                comparisonMeta: nextMeta,
                comparisonShared: meta.shared || this.state.comparisonShared,
            });
            if (meta.status === "failed") {
                this.clearCmpPoll();
                this.setState({
                    comparisonStatus: null,
                    comparisonSetupOpen: true,
                    comparisonSetupStep: "preference",
                    comparisonViewOpen: false,
                    comparisonError: meta.error || "Comparison failed",
                });
                return;
            }
            if (status === "running" && (meta.status === "arm_ready" || meta.status === "completed")) {
                const arm = (meta.completed_algorithms || []).slice(-1)[0];
                // Skip stale arm_ready from the previous algorithm after Continue.
                const stalePrev =
                    meta.status === "arm_ready" &&
                    expectedAlg &&
                    arm &&
                    arm !== expectedAlg &&
                    !(meta.completed_algorithms || []).includes(expectedAlg);
                if (arm && arm !== this._replayStartedFor && !stalePrev) {
                    this._replayStartedFor = arm;
                    this.beginReplay(arm);
                }
            }
        } catch (e) {
            this.setState({ comparisonError: String(e && e.message ? e.message : e) });
        }
    };

    beginReplay = async (algorithm) => {
        const id = this.state.comparisonExperimentId;
        let trace;
        try {
            trace = await fetchComparisonArm(id, algorithm);
        } catch (e) {
            this._replayStartedFor = null;
            this.setState({ comparisonError: String(e && e.message ? e.message : e) });
            return;
        }
        this.clearReplayTimer();
        this.setState(
            {
                comparisonStatus: "replaying",
                comparisonViewOpen: false,
                comparisonArm: algorithm,
                comparisonTrace: trace,
                comparisonRound: 1,
                comparisonPhaseInRound: "before",
                comparisonPlaying: true,
                replayChoice: null,
                sessionStarted: true,
                serverAlgorithm: algorithm,
                treeData: null,
                treeZoom: 1,
                treeLoading: true,
                showingFinalResult: false,
                armTraces: { ...this.state.armTraces, [algorithm]: trace },
            },
            () => {
                this.applyRoundPhase("before");
                this.scheduleReplay();
                const section = document.querySelector(".infer-root .content-wrapper");
                if (section && section.scrollIntoView) {
                    section.scrollIntoView({ behavior: "smooth", block: "start" });
                }
            }
        );
    };

    applyFrame = (frame, initialTree) => {
        if (!frame) return;
        const tree = frame.use_initial_tree ? initialTree : frame.tree;
        const isFinal = frame.phase === "final";
        const prevTree = this.state.treeData;
        const patch = {
            displayAttributes: frame.attributes || this.state.displayAttributes,
            displayAttributeLabels: frame.attribute_labels || this.state.displayAttributeLabels,
            highlightPath: frame.path || [],
            hyperplanes: frame.hyperplanes || [],
            dataGroup1: frame.data_group_1 || [],
            dataGroup2: frame.data_group_2 || [],
            questionNumber: frame.integer_value || frame.interaction_rounds || null,
            pairExplanation: frame.pair_explanation || null,
            candidateQuestions: isFinal ? null : (frame.candidate_questions || null),
            preferencePortrait: frame.preference_portrait || (isFinal ? null : this.state.preferencePortrait),
            finalCredibility: frame.final_credibility || null,
            showingFinalResult: isFinal,
            description: isFinal
                ? "Recorded recommendation from the completed algorithm run."
                : "Replaying a recorded choice. Generated narration is not part of the algorithm.",
            analysis: "",
            treeLoading: false,
            serverAlgorithm: frame.algorithm || this.state.comparisonArm,
        };
        if (tree) {
            patch.treeData = tree;
        } else if (!this.state.treeData) {
            patch.treeLoading = true;
        }
        this.setState(patch, () => {
            if (frame.dist_history && frame.dist_history.length) this.updateChart(frame.dist_history);
            if (frame.vertices && frame.vertices.length) this.props.updateConvexHull(frame.vertices);
            if (tree && tree !== prevTree) {
                const alg = frame.algorithm || this.state.comparisonArm || this.state.serverAlgorithm;
                if (alg === "AA") {
                    setTimeout(() => this.fitTreeToView(), 100);
                } else {
                    this.centerTreeRootInView();
                }
            }
        });
    };

    applyRoundPhase = (phase) => {
        const trace = this.state.comparisonTrace;
        const snaps = (trace && trace.visualization_snapshots) || {};
        if (phase === "final") {
            this.applyFrame(snaps.final, snaps.initial_tree);
            this.setState({ replayChoice: null });
            return;
        }
        // Entities come from the before-answer frame; path highlight uses after once a choice is shown.
        const before = frameFor(trace, this.state.comparisonRound, "before");
        const after = frameFor(trace, this.state.comparisonRound, "after");
        const frame = phase === "before" ? before : (phase === "after" ? after : before);
        this.applyFrame(frame, snaps.initial_tree);
        const choice = phase === "before" ? null : choiceFor(trace, this.state.comparisonRound);
        const pathFrame = phase === "before" ? before : (after || before);
        this.setState({
            replayChoice: choice,
            highlightPath: (pathFrame && pathFrame.path) || [],
        });
    };

    scheduleReplay = () => {
        this.clearReplayTimer();
        if (!this.state.comparisonPlaying || this.state.comparisonStatus !== "replaying") return;
        const phase = this.state.comparisonPhaseInRound;
        const wait = phase === "before" ? 1100 : phase === "chosen" ? 800 : 1300;
        this._replayTimer = window.setTimeout(() => this.advanceReplay(), wait);
    };

    advanceReplay = () => {
        const phase = this.state.comparisonPhaseInRound;
        const trace = this.state.comparisonTrace;
        if (phase === "before") {
            this.setState({ comparisonPhaseInRound: "chosen" }, () => {
                this.applyRoundPhase("chosen");
                this.scheduleReplay();
            });
            return;
        }
        if (phase === "chosen") {
            this.setState({ comparisonPhaseInRound: "after" }, () => {
                this.applyRoundPhase("after");
                this.scheduleReplay();
            });
            return;
        }
        if (phase === "after") {
            const limit = maxRound(trace);
            if (this.state.comparisonRound < limit) {
                this.setState(
                    {
                        comparisonRound: this.state.comparisonRound + 1,
                        comparisonPhaseInRound: "before",
                        replayChoice: null,
                    },
                    () => {
                        this.applyRoundPhase("before");
                        this.scheduleReplay();
                    }
                );
            } else {
                this.setState({ comparisonPhaseInRound: "final" }, () => {
                    this.applyRoundPhase("final");
                    this.scheduleReplay();
                });
            }
            return;
        }
        this.clearReplayTimer();
        const done = ((this.state.comparisonMeta || {}).completed_algorithms || []).length;
        const total = ((this.state.comparisonMeta || {}).order || []).length || 2;
        this.setState({
            comparisonPlaying: false,
            comparisonViewOpen: true,
            comparisonStatus: done < total ? "stage" : "report",
        });
    };

    pauseReplay = () => {
        this.clearReplayTimer();
        this.setState({ comparisonPlaying: false });
    };

    resumeReplay = () => {
        if (this.state.comparisonStatus === "dual") {
            if (this.state.dualPhase === "final") {
                this.restartDual();
                return;
            }
            this.setState({ comparisonPlaying: true }, () => this.scheduleDual());
            return;
        }
        this.setState({ comparisonPlaying: true }, () => this.scheduleReplay());
    };

    stepReplay = () => {
        this.clearReplayTimer();
        this.setState({ comparisonPlaying: false }, () => {
            if (this.state.comparisonStatus === "dual") this.advanceDual();
            else this.advanceReplay();
        });
    };

    continueComparison = async () => {
        this.clearReplayTimer();
        const order = (this.state.comparisonMeta && this.state.comparisonMeta.order) || this.state.comparisonOrder || ["AA", "EA"];
        const done = (this.state.comparisonMeta && this.state.comparisonMeta.completed_algorithms) || [];
        const upcoming = order.find((alg) => !done.includes(alg)) || "EA";
            this.setState({
                comparisonStatus: "running",
                comparisonViewOpen: false,
                comparisonPlaying: false,
                comparisonError: null,
                comparisonRound: 1,
                highlightPath: [],
                replayChoice: null,
                sessionStarted: true,
                treeLoading: true,
                treeData: null,
                treeZoom: 1,
                serverAlgorithm: upcoming,
                comparisonMeta: {
                    ...(this.state.comparisonMeta || {}),
                    current_algorithm: upcoming,
                    phase: "loading_model",
                    progress_round: 0,
                },
            });
        try {
            const meta = await continueComparisonExperiment(this.state.comparisonExperimentId);
            this.setState({
                comparisonMeta: {
                    ...meta,
                    current_algorithm: meta.current_algorithm || upcoming,
                    progress_round: meta.progress_round != null ? meta.progress_round : 0,
                },
            });
            if (!this._cmpPoll) {
                this._cmpPoll = window.setInterval(() => this.pollComparison(), 1500);
            }
            this.pollComparison();
        } catch (e) {
            this.setState({
                comparisonStatus: "stage",
                comparisonViewOpen: true,
                comparisonError: String(e && e.message ? e.message : e),
            });
        }
    };

    openDual = async () => {
        const id = this.state.comparisonExperimentId;
        const armTraces = { ...this.state.armTraces };
        if (!armTraces.AA) armTraces.AA = await fetchComparisonArm(id, "AA");
        if (!armTraces.EA) armTraces.EA = await fetchComparisonArm(id, "EA");
        this.clearReplayTimer();
        this.setState(
            {
                armTraces,
                comparisonStatus: "dual",
                comparisonViewOpen: true,
                dualFocus: "both",
                dualRound: 1,
                dualPhase: "before",
                comparisonPlaying: true,
                replayChoice: null,
            },
            () => this.scheduleDual()
        );
    };

    scheduleDual = () => {
        this.clearReplayTimer();
        if (!this.state.comparisonPlaying || this.state.comparisonStatus !== "dual") return;
        const wait = this.state.dualPhase === "before" ? 1100 : this.state.dualPhase === "chosen" ? 800 : 1300;
        this._replayTimer = window.setTimeout(() => this.advanceDual(), wait);
    };

    applyFocusedDual = (round, phase, focus) => {
        if (focus === "both") return;
        const trace = this.state.armTraces[focus];
        const limit = maxRound(trace);
        const usePhase = round > limit ? "final" : phase === "after" ? "after" : "before";
        const frame = frameFor(trace, Math.min(round, limit || round), usePhase);
        const initial = trace && trace.visualization_snapshots && trace.visualization_snapshots.initial_tree;
        this.applyFrame(frame, initial);
        const choice = usePhase === "before" || usePhase === "final" ? null : choiceFor(trace, round);
        this.setState({ replayChoice: choice, comparisonArm: focus });
    };

    advanceDual = () => {
        const phase = this.state.dualPhase;
        const limit = Math.max(maxRound(this.state.armTraces.AA), maxRound(this.state.armTraces.EA));
        const focus = this.state.dualFocus;
        if (phase === "before") {
            this.setState({ dualPhase: "chosen" }, () => {
                this.applyFocusedDual(this.state.dualRound, "chosen", focus);
                this.scheduleDual();
            });
            return;
        }
        if (phase === "chosen") {
            this.setState({ dualPhase: "after" }, () => {
                this.applyFocusedDual(this.state.dualRound, "after", focus);
                this.scheduleDual();
            });
            return;
        }
        if (this.state.dualRound < limit) {
            const next = this.state.dualRound + 1;
            this.setState({ dualRound: next, dualPhase: "before", replayChoice: null }, () => {
                this.applyFocusedDual(next, "before", focus);
                this.scheduleDual();
            });
            return;
        }
        this.clearReplayTimer();
        this.setState({ comparisonPlaying: false, dualPhase: "final" });
    };

    restartDual = () => {
        this.clearReplayTimer();
        this.setState(
            {
                dualRound: 1,
                dualPhase: "before",
                comparisonPlaying: true,
                replayChoice: null,
            },
            () => {
                this.applyFocusedDual(1, "before", this.state.dualFocus);
                this.scheduleDual();
            }
        );
    };

    returnFromDual = () => {
        this.clearReplayTimer();
        this.setState({
            comparisonStatus: "report",
            comparisonViewOpen: true,
            comparisonPlaying: false,
            dualPhase: "before",
            dualRound: 1,
            replayChoice: null,
        });
    };

    setDualFocus = (focus) => {
        this.setState({ dualFocus: focus }, () => {
            this.applyFocusedDual(this.state.dualRound, this.state.dualPhase, focus);
        });
    };

    cancelComparison = () => {
        this.clearReplayTimer();
        this.clearCmpPoll();
        this._replayStartedFor = null;
        this.setState({
            comparisonSetupOpen: false,
            comparisonStatus: null,
            comparisonExperimentId: null,
            comparisonMeta: null,
            comparisonPlaying: false,
            comparisonTrace: null,
            comparisonArm: null,
            replayChoice: null,
            armTraces: {},
            sessionStarted: false,
            treeLoading: false,
        });
    };

    componentWillUnmount() {
        this.clearReplayTimer();
        this.clearCmpPoll();
        if (this.socket) {
            try {
                this.socket.onmessage = null;
                this.socket.onopen = null;
                this.socket.onclose = null;
                this.socket.onerror = null;
                this.socket.close();
            } catch (_e) {
                /* ignore */
            }
            this.socket = null;
        }
        if (this.distanceChart) {
            try {
                this.distanceChart.destroy();
            } catch (_e) {
                /* ignore */
            }
            this.distanceChart = null;
        }
        this._pendingDistanceHistory = null;
    }

    startWebSocket = () => {
        if (this.socket) {
            try {
                this.socket.onmessage = null;
                this.socket.onopen = null;
                this.socket.onclose = null;
                this.socket.onerror = null;
                this.socket.close();
            } catch (_e) {
                /* ignore */
            }
            this.socket = null;
        }
        this.socket = new WebSocket("ws://localhost:8000/");
        this.socket.onopen = () => {
            const { threshold, trainingSize, actionSpaceSize } = this.state.modelParams;
            const run = this.state.selectedModelRun || {};
            this.socket.send(
                JSON.stringify({
                    type: "inference",
                    algorithm: run.algorithm || this.props.inferenceAlgorithm || "AA",
                    model_run_id: this.state.selectedModelRunId,
                    params: {
                        model_run_id: this.state.selectedModelRunId,
                        threshold,
                        trainingSize,
                        actionSpaceSize,
                        config_id: run.config_id,
                        brand_id: run.brand_id,
                        sample_n: run.sample_n,
                        seed: run.seed,
                        extra_attrs: run.selected_supplement_attributes || [],
                        filter_attrs: run.filter_attrs || [],
                        filter_values: run.filter_values || {},
                        core_attrs: run.selected_core_attributes || [],
                        enhanced_pool_id: run.enhanced_pool_id,
                        dataset_id: run.dataset_id,
                        pool_mode: run.pool_mode || run.candidate_pool_strategy,
                    },
                })
            );
        };
        this.socket.onmessage = (event) => {
            try {
            const data = JSON.parse(event.data);
            this.handleWebSocketData(data);
            } catch (e) {
                console.warn("Inference websocket message parse failed:", e);
            }
        };
        this.socket.onerror = () => {
            this.setState({
                inferenceError:
                    "Inference connection failed. Check that the backend is running on ws://localhost:8000.",
                sessionStarted: false,
                treeLoading: false,
            });
        };
        this.socket.onclose = () => {
            console.log("Connection closed");
        };
    };

    handleWebSocketData = (data) => {
        if (data.type === "inference_error") {
            this.setState({
                inferenceError: data.message,
                sessionStarted: false,
                treeLoading: false,
            });
            if (this.socket) {
                try {
                    this.socket.close();
                } catch (_) {
                    /* ignore */
                }
                this.socket = null;
            }
            return;
        }

        if (data.type === "dataset_ready" && data.attributes && data.attributes.length) {
            this.setState({
                displayAttributes: data.attributes,
                displayAttributeLabels: data.attribute_labels || formatAttrLabels(data.attributes),
            });
        }

        if (data.dist_history) {
            this.updateChart(data.dist_history);
        }

        if (data.algorithm) {
            this.setState({ serverAlgorithm: data.algorithm });
        }

        if (Object.prototype.hasOwnProperty.call(data, "tree")) {
            const tree = data.tree;
            const dataLen = (tree && tree.p1 && tree.p1.length) || 0;
            const attrs = data.attributes && data.attributes.length
                ? data.attributes
                : this.state.displayAttributes;
            const patch = {
                treeData: tree,
                treeLoading: false,
                displayAttributes: attrs && attrs.length ? attrs : this.state.displayAttributes,
                displayAttributeLabels: resolveAttrLabels(
                    data.attribute_labels || this.state.displayAttributeLabels,
                    attrs,
                    dataLen || undefined
                ),
            };
            this.setState(patch, () => {
                // AA full trees: auto-fit once so the whole policy is visible
                const alg = data.algorithm || this.state.serverAlgorithm || this.props.inferenceAlgorithm;
                if (alg === "AA" && tree) {
                    setTimeout(() => this.fitTreeToView(), 100);
                } else {
                    this.centerTreeRootInView();
                }
            });
        }

        if (data.attributes && data.attributes.length && !Object.prototype.hasOwnProperty.call(data, "tree")) {
            this.setState({
                displayAttributes: data.attributes,
                displayAttributeLabels: data.attribute_labels || formatAttrLabels(data.attributes),
            });
        }

        if (data.analysis_clear) {
            this.setState({ analysis: "" });
        }

        // Highlight the path when path information arrives
        if (data.path) {
            this.setState({ highlightPath: data.path });
        }

        if (data.vertices)
        {
            console.log(data.vertices)
            this.setState({ extVec: data.vertices }, () => {
                    this.props.updateConvexHull(this.state.extVec);
            });
        }

        if (data.hyperplanes)
        {
            this.setState({ hyperplanes: data.hyperplanes });
            if (this.state.questionNumber >= 1)
            {
                this.setState({  analysis: "" });             
            }
        }

        if (data.preference_portrait) {
            this.setState({ preferencePortrait: data.preference_portrait });
        }

        if (data.message === "final result" || data.final_credibility) {
            this.setState({
                showingFinalResult: true,
                finalCredibility: data.final_credibility || this.state.finalCredibility,
                dataGroup2: [],
                candidateQuestions: null,
            });
        }

        if (data.data_group_1 || data.data_group_2) {
            const g1 = data.data_group_1 || [];
            const g2 = data.data_group_2 || [];
            const dataLen = Math.max(g1.length, g2.length);
            const attrs = data.attributes && data.attributes.length
                ? data.attributes
                : this.state.displayAttributes;
            const labels = resolveAttrLabels(
                data.attribute_labels || this.state.displayAttributeLabels,
                attrs,
                dataLen
            );
            const isPair = g2 && g2.length > 0;
            const isFinal = data.message === "final result" || !!data.final_credibility;
            this.setState({
                dataGroup1: g1,
                dataGroup2: g2,
                questionNumber: data.integer_value, 
                description: "",
                displayAttributes: attrs && attrs.length ? attrs : this.state.displayAttributes,
                displayAttributeLabels: labels,
                pairExplanation: isPair ? (data.pair_explanation || null) : this.state.pairExplanation,
                candidateQuestions: isPair ? (data.candidate_questions || null) : null,
                finalCredibility: data.final_credibility || this.state.finalCredibility,
                showingFinalResult: isFinal && !isPair,
            });
        }

        if (data.description_update) {
            this.setState((prevState) => ({
                description: prevState.description + data.description_update
            }));
        }

        if (data.analysis_update) {
            this.setState((prevState) => ({
                analysis: prevState.analysis + data.analysis_update
            }));
        }

        if (data.analysis_finish) this.setState({ inferenceComplete: true });
        //if (data.path) this.highlightPath(data.path);
    };

    startAgain = () => {
        if (this.socket) this.socket.close();
        this.props.restartedAgain();
    };

    updateChart = (distanceHistory) => {
        if (!Array.isArray(distanceHistory) || !distanceHistory.length) return;
        const canvas = this.distanceChartRef && this.distanceChartRef.current;
        if (!canvas || typeof canvas.getContext !== "function") {
            // Canvas not mounted yet (or page already leaving) — retry after paint.
            this._pendingDistanceHistory = distanceHistory;
            if (typeof window !== "undefined" && window.requestAnimationFrame) {
                window.requestAnimationFrame(() => {
                    if (this._pendingDistanceHistory) {
                        const pending = this._pendingDistanceHistory;
                        this._pendingDistanceHistory = null;
                        this.updateChart(pending);
                    }
                });
            }
            return;
        }
        this._pendingDistanceHistory = null;
        const labels = distanceHistory.map((_, i) => String(i));
        if (!this.distanceChart) {
            try {
                this.distanceChart = new Chart(canvas, {
                type: "line",
                data: {
                        labels,
                        datasets: [
                            {
                        label: "Distance",
                        data: distanceHistory,
                        borderColor: "rgba(75, 192, 192, 1)",
                        borderWidth: 2, 
                        fill: false,
                                tension: 0,
                            },
                        ],
                },
                options: { 
                    responsive: true,
                    scales: {
                            xAxes: [
                                {
                                    scaleLabel: { display: false },
                                    ticks: {
                                        autoSkip: false,
                                        maxRotation: 60,
                                        minRotation: 45,
                                    },
                                },
                            ],
                            yAxes: [
                                {
                                    scaleLabel: {
                                display: true,
                                        labelString: "Distance",
                                    },
                                },
                            ],
                        },
                    },
                });
            } catch (e) {
                this.distanceChart = null;
                console.warn("Distance chart init failed:", e);
            }
            return;
        }
        try {
            this.distanceChart.data.labels = labels;
            this.distanceChart.data.datasets[0].data = distanceHistory;
            this.distanceChart.update();
        } catch (e) {
            console.warn("Distance chart update failed:", e);
            try {
                this.distanceChart.destroy();
            } catch (_e) {
                /* ignore */
            }
            this.distanceChart = null;
            this.updateChart(distanceHistory);
        }
    };

    sendChoiceToServer = (choice) => {
        if (this.socket && this.socket.readyState === WebSocket.OPEN) {
            this.socket.send(JSON.stringify({ choice }));
        }
    };

    handleInferenceModelParam = (field, raw) => {
        let v;
        if (field === "threshold") {
            v = parseFloat(raw);
        } else {
            v = parseInt(raw, 10);
        }
        if (Number.isNaN(v)) return;
        this.setState((prev) => ({
            modelParams: { ...prev.modelParams, [field]: v }
        }));
    };

    gotoComparisonStep = (index) => {
        if (!this.state.comparisonSetupOpen) return;
        if (index === 1) {
            this.setState({ comparisonSetupStep: "select", comparisonError: null });
            return;
        }
        if (this.state.selectedComparisonRow && this.state.selectedComparisonRow.ready) {
            this.continueComparisonPreference();
        }
    };

    dismissComparisonModal = () => {
        if (this.state.comparisonSetupOpen) {
            this.setState({ comparisonSetupOpen: false, comparisonError: null });
            return;
        }
        this.setState({ comparisonViewOpen: false });
    };

    renderComparisonStep(index, label, active) {
        const setup = this.state.comparisonSetupOpen;
        const done = !setup || active > index;
        const current = setup && active === index;
        const status = current ? "active" : done ? "completed" : "pending";
        return (
            <button
                type="button"
                className={`cmp-step is-${status}`}
                onClick={() => this.gotoComparisonStep(index)}
                disabled={
                    setup &&
                    !current &&
                    !done &&
                    index === 2 &&
                    !(this.state.selectedComparisonRow && this.state.selectedComparisonRow.ready)
                }
            >
                <span className="cmp-step-index">{done && !current ? "✓" : index}</span>
                <span className="cmp-step-label">{label}</span>
            </button>
        );
    }

    renderComparisonSetup() {
        const groups = this.state.comparisonGroups || [];
        const expanded = this.state.comparisonExpandedPools || {};
        const selected = this.state.selectedComparisonRow;
        return (
            <>
                    <h3>Select comparison versions</h3>
                    <p className="cmp-help">
                        Select a compatible training configuration to run a controlled comparison.
                        A row is one candidate set, query config, and shared training setup.
                    </p>
                    <div className="cmp-setup-toolbar">
                        <span>Grouped by Enhanced Pool</span>
                        <label className="cmp-ready-filter">
                            <input
                                type="checkbox"
                                checked={!!this.state.comparisonReadyOnly}
                                onChange={(e) => this.rebuildComparisonGroups(e.target.checked)}
                            />
                            Ready only
                        </label>
                    </div>
                    {this.state.comparisonError ? <p role="alert">{this.state.comparisonError}</p> : null}
                    {this.state.comparisonCatalogLoading ? (
                        <p className="cmp-help">Loading training runs and enhanced pools…</p>
                    ) : null}
                    {!this.state.comparisonCatalogLoading && !groups.length ? (
                        <p className="cmp-help">No training configurations are registered yet.</p>
                    ) : null}
                    {groups.map((group) => (
                        <section key={group.key} className="cmp-pool-group">
                            <button
                                type="button"
                                className="enhanced-pool-toggle"
                                onClick={() =>
                                    this.setState({
                                        comparisonExpandedPools: {
                                            ...expanded,
                                            [group.key]: !expanded[group.key],
                                        },
                                    })
                                }
                            >
                                <span className="enhanced-pool-caret" aria-hidden="true">
                                    {expanded[group.key] ? "▼" : "▶"}
                                </span>
                                <span className="enhanced-pool-toggle-text">
                                    Enhanced Pool · <code>{group.pool_id || "—"}</code>
                                    {" · "}
                                    {group.dataset_label || "ukaudi"}
                                    {" · Updated "}
                                    {formatPoolUpdated(group.updated_at)}
                                    {" · "}
                                    {group.readyCount} ready
                                </span>
                            </button>
                            {expanded[group.key] ? (
                                group.rows.length ? (
                                    <div className="enhanced-pool-table-wrap cmp-config-table-wrap">
                                        <table className="enhanced-pool-table cmp-config-table">
                                            <thead>
                                                <tr>
                                                    <th>Training Configuration</th>
                                                    <th>Candidate Set</th>
                                                    <th>Training Parameters</th>
                                                    <th>AA Status</th>
                                                    <th>EA Status</th>
                                                    <th>Action</th>
                                                </tr>
                                            </thead>
                                            <tbody>
                                                {group.rows.map((row) => (
                                                    <tr
                                                        key={row.signature}
                                                        className={
                                                            selected &&
                                                            selected.signature === row.signature
                                                                ? "is-selected"
                                                                : ""
                                                        }
                                                    >
                                                        <td>
                                                            <div className="cmp-attr-summary">
                                                                <div>{row.attrCount} attrs</div>
                                                                <div>
                                                                    <strong>core</strong>:{" "}
                                                                    {(row.coreAttributes || []).join(", ") || "—"}
                                                                </div>
                                                                <div>
                                                                    <strong>suppl</strong>:{" "}
                                                                    {(row.supplementAttributes || []).join(", ") || "—"}
                                                                </div>
                                                            </div>
                                                            <code className="cmp-file-name">{row.config_id}</code>
                                                        </td>
                                                        <td>
                                                            {row.candidateLabel}
                                                            <div className="cmp-file-name">
                                                                {row.algorithm_input_path || "—"}
                                                            </div>
                                                        </td>
                                                        <td title={row.paramsLabel}>{row.paramsLabel}</td>
                                                        <td>{this.renderArmStatusCell(row, "AA")}</td>
                                                        <td>{this.renderArmStatusCell(row, "EA")}</td>
                                                        <td>
                                                            {row.ready ? (
                                                                <button
                                                                    type="button"
                                                                    className="styled-button"
                                                                    onClick={() =>
                                                                        this.selectComparisonRow(row)
                                                                    }
                                                                >
                                                                    Select
                                                                </button>
                                                            ) : (
                                                                <span className="cmp-not-ready">
                                                                    Not ready
                                                                </span>
                                                            )}
                                                        </td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                ) : (
                                    <p className="cmp-help">No configurations in this pool match the filter.</p>
                                )
                            ) : null}
                        </section>
                    ))}
                    <p className="cmp-help">
                        Selected:{" "}
                        {selected && selected.ready ? (
                            <code>{selected.config_id}</code>
                        ) : (
                            "none"
                        )}
                    </p>
                    <div className="cmp-actions">
                        <button
                            type="button"
                            className="styled-button"
                            disabled={!selected || !selected.ready}
                            onClick={this.continueComparisonPreference}
                        >
                            Continue
                        </button>
                        <button
                            type="button"
                            onClick={() =>
                                this.setState({ comparisonSetupOpen: false, comparisonError: null })
                            }
                        >
                            Close
                        </button>
                    </div>
            </>
        );
    }

    renderComparisonPreference() {
        const attrs = Object.keys(this.state.hiddenUtility || {});
        const nextFirst = (this.state.comparisonOrder || ["AA"])[0];
        const row = this.state.selectedComparisonRow || {};
        return (
            <>
                    <h3>Order and preference</h3>
                    <p className="cmp-help">
                        Configuration <code>{row.config_id || "—"}</code>. AA{" "}
                        <code>{this.state.cmpAaId || "—"}</code> and EA{" "}
                        <code>{this.state.cmpEaId || "—"}</code>. The hidden preference only answers
                        pairs. Weights are normalized to sum to 1.
                    </p>
                    {this.state.comparisonError ? <p role="alert">{this.state.comparisonError}</p> : null}
                    <div className="cmp-field">
                        <label>Order</label>
                        <select
                            value={(this.state.comparisonOrder || []).join(",")}
                            onChange={(e) => this.setState({ comparisonOrder: e.target.value.split(",") })}
                        >
                            <option value="AA,EA">AA then EA</option>
                            <option value="EA,AA">EA then AA</option>
                        </select>
                    </div>
                    <div className="cmp-field">
                        <label>Hidden test preference (0–100)</label>
                        <p className="cmp-help">
                            Same slider style as training supplement recommendation. Values are
                            normalized to sum to 1 before the experiment starts.
                        </p>
                        <div className="cmp-pref-sliders">
                            {attrs.map((attr) => {
                                const value = Number(this.state.hiddenUtility[attr]) || 0;
                                const share = this.hiddenUtilityShare(attr);
                                return (
                                    <div key={attr} className="sam-slider-block">
                                        <div className="sam-slider-label">
                                            <span>{attr}</span>
                                            <strong>{value}</strong>
                                        </div>
                                        <input
                                            type="range"
                                            min={0}
                                            max={100}
                                            value={value}
                                            onChange={(e) =>
                                                this.setHiddenUtilitySlider(attr, e.target.value)
                                            }
                                        />
                                        <div className="sam-slider-hint">
                                            Normalized weight {(share * 100).toFixed(1)}%
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                    <div className="cmp-actions">
                        <button type="button" className="styled-button" onClick={this.startComparison}>
                            Start {nextFirst}
                        </button>
                        <button
                            type="button"
                            onClick={() => this.setState({ comparisonSetupStep: "select", comparisonError: null })}
                        >
                            Back
                        </button>
                    </div>
            </>
        );
    }

    renderStageWindow() {
        const meta = this.state.comparisonMeta || {};
        const order = meta.order || ["AA", "EA"];
        const done = meta.completed_algorithms || [];
        const finished = done[done.length - 1];
        const upcoming = order.find((alg) => !done.includes(alg)) || "EA";
        const summary = (meta.arms && meta.arms[finished]) || {};
        return (
            <>
                    <h3>Checkpoint</h3>
                    <p>{done.length} / {order.length} completed</p>
                    <p><strong>{finished} Inference</strong> completed</p>
                    <p>Rounds: {summary.interaction_rounds != null ? summary.interaction_rounds : "—"}</p>
                    <p>Termination: {summary.termination_reason || "—"}</p>
                    <p>Theoretical guarantee: {summary.guarantee_label || "—"}</p>
                    <p>Recommendation id: {summary.final_recommendation_id != null ? summary.final_recommendation_id : "—"}</p>
                    <p>Actual regret ratio: {summary.actual_regret_ratio != null ? Number(summary.actual_regret_ratio).toFixed(4) : "—"}</p>
                    <p className="cmp-help">
                        {upcoming} has not run. Continuing uses the same hidden preference, candidate pool, and epsilon.
                    </p>
                    {this.state.comparisonError ? <p role="alert">{this.state.comparisonError}</p> : null}
                    <div className="cmp-actions">
                        <button type="button" className="styled-button" onClick={this.continueComparison}>
                            Continue to {upcoming}
                        </button>
                        <button type="button" onClick={this.dismissComparisonModal}>Close</button>
                    </div>
            </>
        );
    }

    renderComparisonProgress() {
        const status = this.state.comparisonStatus;
        const meta = this.state.comparisonMeta || {};
        const trace = this.state.comparisonTrace;
        const phase = this.state.comparisonPhaseInRound;
        const round = this.state.comparisonRound;
        const frame = status === "replaying"
            ? frameFor(trace, round, phase === "final" || phase === "after" || phase === "chosen" ? (phase === "final" ? "final" : "after") : "before")
            : null;
        const decision = (frame && frame.decision) || {};
        return (
            <>
                <h3>{status === "running" ? "Running experiment" : "Recorded replay"}</h3>
                <p>
                    {status === "running"
                        ? `${meta.current_algorithm || ""} ${meta.phase || ""} · round ${meta.progress_round || 0}`
                        : `${this.state.comparisonArm || ""} · round ${round} · ${phase}`}
                </p>
                {frame ? (
                    <p className="cmp-help">
                        Pair: entity {decision.left_id != null ? decision.left_id : "—"} vs entity{" "}
                        {decision.right_id != null ? decision.right_id : "—"}
                        {this.state.replayChoice ? ` · automated choice ${this.state.replayChoice}` : ""}
                    </p>
                ) : (
                    <p className="cmp-help">
                        The algorithm is still running. This dialog stays off the inference page.
                        AA can spend this time building the preview tree before round 1.
                    </p>
                )}
                <div className="cmp-actions">
                    {status === "replaying" ? (
                        this.state.comparisonPlaying ? (
                            <button type="button" onClick={this.pauseReplay}>Pause</button>
                        ) : (
                            <button type="button" onClick={this.resumeReplay}>Resume</button>
                        )
                    ) : null}
                    {status === "replaying" ? (
                        <button type="button" onClick={this.stepReplay}>Step</button>
                    ) : null}
                    <button type="button" onClick={this.cancelComparison}>Cancel</button>
                    <button type="button" onClick={this.dismissComparisonModal}>Hide</button>
                </div>
            </>
        );
    }

    renderComparisonModal() {
        const setup = this.state.comparisonSetupOpen;
        const status = this.state.comparisonStatus;
        const open = setup || (!!status && this.state.comparisonViewOpen);
        if (!open) return null;
        const step = !setup ? 3 : (this.state.comparisonSetupStep === "preference" ? 2 : 1);
        let body = null;
        if (setup && step === 1) body = this.renderComparisonSetup();
        else if (setup && step === 2) body = this.renderComparisonPreference();
        else if (status === "running" || status === "replaying") body = this.renderComparisonProgress();
        else if (status === "stage") body = this.renderStageWindow();
        else if (status === "report") {
            body = (
                <ComparisonReport
                    shared={(this.state.comparisonMeta && this.state.comparisonMeta.shared) || {}}
                    summaries={(this.state.comparisonMeta && this.state.comparisonMeta.arms) || {}}
                    onReplay={this.openDual}
                />
            );
        } else if (status === "dual") {
            body = (
                <ComparisonDual
                    aaTrace={this.state.armTraces.AA}
                    eaTrace={this.state.armTraces.EA}
                    round={this.state.dualRound}
                    phase={this.state.dualPhase}
                    focus={this.state.dualFocus}
                    playing={this.state.comparisonPlaying}
                    onFocus={this.setDualFocus}
                    onPause={this.pauseReplay}
                    onResume={this.resumeReplay}
                    onStep={this.stepReplay}
                    onRestart={this.restartDual}
                    onReturn={this.returnFromDual}
                />
            );
        }
        return (
            <div className="cmp-modal-back">
                <div className="cmp-modal cmp-setup-modal" role="dialog" aria-modal="true">
                    <div className="cmp-shell-header">
            <div>
                            <h2>Comparison Experiment</h2>
                            <p>AA and EA share one candidate set and one hidden test preference.</p>
                        </div>
                        <button type="button" className="cmp-shell-close" onClick={this.dismissComparisonModal} aria-label="Close">
                            ×
                        </button>
                    </div>
                    <div className="cmp-shell-body">
                        <aside className="cmp-steps">
                            {this.renderComparisonStep(1, "Select versions", step)}
                            {this.renderComparisonStep(2, "Order and preference", step)}
                        </aside>
                        <div className="cmp-shell-main">{body}</div>
                    </div>
                </div>
            </div>
        );
    }

    render() {
        const {
            description,
            analysis,
            treeData,
            highlightPath,
            dataGroup1,
            dataGroup2,
            questionNumber,
            hyperplanes,
            serverAlgorithm,
            modelParams,
            inferenceError,
            displayAttributeLabels,
            treeLoading,
            treeZoom,
            pairExplanation,
            candidateQuestions,
            preferencePortrait,
            finalCredibility,
            showingFinalResult,
            sessionStarted,
            modelRuns,
            selectedModelRunId,
            selectedModelRun,
            comparisonStatus,
            comparisonMeta,
            comparisonPlaying,
            comparisonRound,
            comparisonArm,
            replayChoice,
            coreDetailsOpen,
            modelRunsError,
        } = this.state;
        const run = selectedModelRun || {};
        const algLabel =
            serverAlgorithm || run.algorithm || this.props.inferenceAlgorithm || "AA";
        const attrLabels = resolveAttrLabels(
            displayAttributeLabels,
            this.state.displayAttributes,
            Math.max(
                (dataGroup1 && dataGroup1.length) || 0,
                (dataGroup2 && dataGroup2.length) || 0,
                (treeData && treeData.p1 && treeData.p1.length) || 0
            ) || undefined
        );
        const cores = run.selected_core_attributes || [];
        const supplements = run.selected_supplement_attributes || [];
        const filterNames = filterAttrsOf(run);
        const dirs = run.preference_directions || {};
        const questionTrailing = dataGroup2.length > 0;
        const questionColPercents = groupTableColPercents(
            attrLabels,
            questionTrailing ? [dataGroup1, dataGroup2] : [dataGroup1],
            questionTrailing
        );

        return (
            <div className="infer-root">
                <h1 className="cool-title">INFERENCE</h1>
                <p className="infer-run-intro">
                    config_id, enhanced pool, attributes, sampling settings, model parameters, and
                    checkpoint to ensure consistency with training.
                </p>

                <div className="infer-run-block">
                    <h5 className="qc-block-title">A. Select Trained Model Run</h5>
                    {modelRunsError ? (
                        <p className="qc-legacy-warn">{modelRunsError}</p>
                    ) : null}
                    {modelRuns && modelRuns.length ? (
                        <div className="enhanced-pool-table-wrap infer-run-table-wrap">
                            <table className="enhanced-pool-table">
                                <thead>
                                    <tr>
                                        <th>Select</th>
                                        <th>Status</th>
                                        <th>Model run</th>
                                        <th>Config ID</th>
                                        <th>Dataset source</th>
                                        <th>Enhanced Pool</th>
                                        <th>Algorithm</th>
                                        <th>Supplements</th>
                                        <th>Checkpoint</th>
                                        <th>Created at</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {modelRuns.map((r) => (
                                        <tr
                                            key={r.model_run_id}
                                            className={
                                                selectedModelRunId === r.model_run_id
                                                    ? "is-selected"
                                                    : ""
                                            }
                                        >
                                            <td>
                                                <input
                                                    type="radio"
                                                    name="model-run"
                                                    disabled={sessionStarted}
                                                    checked={
                                                        selectedModelRunId === r.model_run_id
                                                    }
                                                    onChange={() =>
                                                        this.selectModelRun(r.model_run_id)
                                                    }
                                                />
                                            </td>
                                            <td>{r.status}</td>
                                            <td>
                                                <code>{r.model_run_id}</code>
                                            </td>
                                            <td>
                                                <code style={{ fontSize: 11 }}>
                                                    {r.config_id || "—"}
                                                </code>
                                            </td>
                                            <td>{datasetSourceLabel(r.dataset_id)}</td>
                                            <td>{r.enhanced_pool_id || "—"}</td>
                                            <td>{r.algorithm || "—"}</td>
                                            <td>
                                                {(r.selected_supplement_attributes || []).join(
                                                    ", "
                                                ) || "none"}
                                            </td>
                                            <td>
                                                {r.checkpoint_available
                                                    ? "available"
                                                    : "missing"}
                                            </td>
                                            <td>
                                                {r.created_at
                                                    ? String(r.created_at)
                                                          .replace("T", " ")
                                                          .slice(0, 16)
                                                    : "—"}
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    ) : (
                        <p className="qc-empty-hint">
                            No completed model runs yet. Finish Training first.
                        </p>
                    )}
                </div>

                <div className="infer-run-block">
                    <h5 className="qc-block-title">B. Model Run Summary</h5>
                    {selectedModelRunId && run.model_run_id ? (
                        <div className="train-run-summary__grid">
                            <div>
                                <strong>Model run:</strong> <code>{run.model_run_id}</code>
                            </div>
                            <div>
                                <strong>Dataset:</strong> {datasetSourceLabel(run.dataset_id)}
                            </div>
                            <div>
                                <strong>Enhanced pool:</strong> {run.enhanced_pool_id || "—"}
                            </div>
                            <div style={{ gridColumn: "1 / -1" }}>
                                <strong>Attributes:</strong>{" "}
                                core ({cores.length ? cores.join(", ") : "—"}) · supplements (
                                {supplements.length ? supplements.join(", ") : "none"})
                                {filterNames.length
                                    ? ` · filter (${filterNames.join(", ")})`
                                    : ""}{" "}
                                <button
                                    type="button"
                                    className="qc-link-btn"
                                    onClick={() =>
                                        this.setState({ coreDetailsOpen: !coreDetailsOpen })
                                    }
                                >
                                    {coreDetailsOpen ? "Hide details" : "View details"}
                                </button>
                            </div>
                            {coreDetailsOpen ? (
                                <ul className="qc-core-list" style={{ gridColumn: "1 / -1" }}>
                                    {cores.map((a) => (
                                        <li key={a}>
                                            {a} — {this.formatDirection(a, dirs)}
                                        </li>
                                    ))}
                                    {supplements.map((a) => (
                                        <li key={`sup-${a}`}>
                                            {a} (supplement) — {this.formatDirection(a, dirs)}
                                        </li>
                                    ))}
                                    {filterNames.map((a) => {
                                        const vals = filterValuesOf(run, a);
                                        return (
                                            <li key={`flt-${a}`}>
                                                {a} (filter)
                                                {vals.length
                                                    ? ` — ${vals.join(", ")}`
                                                    : " — (no values recorded)"}
                                            </li>
                                        );
                                    })}
                                </ul>
                            ) : null}
                            <div>
                                <strong>Brand:</strong> {run.brand || run.brand_id || "—"}
                            </div>
                            <div>
                                <strong>Sample n:</strong> {run.sample_n != null ? run.sample_n : "—"}
                            </div>
                            <div>
                                <strong>Candidate pool strategy:</strong>{" "}
                                {this.strategyLabel(
                                    run.candidate_pool_strategy || run.pool_mode
                                )}
                            </div>
                            <div>
                                <strong>Algorithm:</strong> {run.algorithm || "—"}
                            </div>
                        </div>
                    ) : (
                        <p className="qc-empty-hint">Select a completed model run above.</p>
                    )}
                </div>

                <div className="infer-cd-row">
                    <div className="infer-run-block">
                        <h5 className="qc-block-title">C. Inference Settings</h5>
                        <p className="qc-block-help">
                            These parameters are restored from the selected model run and kept
                            read-only so inference matches training.
                        </p>
                        <div className="infer-run-settings-row">
                            <span>
                                Algorithm: <strong>{run.algorithm || algLabel}</strong>
                                <AlgHelpIcon
                                    title={
                                        (run.algorithm || algLabel) === "EA"
                                            ? ALG_TOOLTIP_EA
                                            : ALG_TOOLTIP_AA
                                    }
                                    ariaLabel="algorithm description"
                                />
                            </span>
                            <span>
                                epsilon: <strong>{modelParams.threshold}</strong>
                            </span>
                            <span>
                                epochs: <strong>{modelParams.trainingSize}</strong>
                            </span>
                            <span>
                                action space: <strong>{modelParams.actionSpaceSize}</strong>
                            </span>
                        </div>
                    </div>

                    <div className="infer-run-block infer-run-start">
                        <h5 className="qc-block-title">D. Start Inference</h5>
                        <p className="qc-block-help">
                            Start Inference will use the selected model_run_id. Core attributes and
                            supplement attributes cannot be changed here.
                        </p>
                        {!sessionStarted ? (
                            <div className="cmp-actions">
                                <button
                                    type="button"
                                    className="styled-button"
                                    disabled={!selectedModelRunId}
                                    onClick={this.beginInference}
                                >
                                    Start Inference
                                </button>
                                <button
                                    type="button"
                                    className="styled-button"
                                    onClick={this.openComparisonSetup}
                                >
                                    Comparison Experiment
                                </button>
                            </div>
                        ) : (
                            <span style={{ fontSize: "14px", color: "#666" }}>
                                Connected. Click Return below when finished.
                            </span>
                        )}
                    </div>
                </div>
                {inferenceError && (
                    <div
                        role="alert"
                        style={{
                            margin: "0 5px 12px",
                            padding: "12px 14px",
                            maxWidth: "960px",
                            whiteSpace: "pre-wrap",
                            background: "#fff5f5",
                            border: "1px solid #feb2b2",
                            borderRadius: "6px",
                            color: "#c53030",
                            fontSize: "14px",
                            lineHeight: 1.5
                        }}
                    >
                        {inferenceError}
                    </div>
                )}
                
                <div className="content-wrapper">
                    {/* Column 1 */}
                    <div className="column left-column">
                        {comparisonStatus === "running" || comparisonStatus === "replaying" ? (
                            <div className="cmp-banner">
                                <strong>
                                    {comparisonStatus === "running"
                                        ? `Running ${(comparisonMeta && comparisonMeta.current_algorithm) || comparisonArm || "AA"}`
                                        : `Replaying ${comparisonArm || "AA"}`}
                                </strong>
                                <span>
                                    {comparisonStatus === "running"
                                        ? `${(comparisonMeta && comparisonMeta.phase) || "starting"} · round ${(comparisonMeta && comparisonMeta.progress_round) != null ? comparisonMeta.progress_round : 0}`
                                        : `round ${comparisonRound}`}
                                </span>
                                {comparisonStatus === "replaying" ? (
                                    comparisonPlaying ? (
                                        <button type="button" onClick={this.pauseReplay}>Pause</button>
                                    ) : (
                                        <button type="button" onClick={this.resumeReplay}>Resume</button>
                                    )
                                ) : null}
                                {comparisonStatus === "replaying" ? (
                                    <button type="button" onClick={this.stepReplay}>Step</button>
                                ) : null}
                            </div>
                        ) : null}
                        <div className="section-title">Interaction</div>
                        <p className="infer-note-banner">
                            <strong>NOTE: </strong>There are three parts showing the interaction process. In the first part, you can see 
                            the interactive question. The second part provides a description of the two entities in the interactive 
                            question (including similarities and differences). The third part shows a summary of the learned
                            information based on the interaction with you. 
                        </p>
                        <div className="left-column-scroll">
                        <div className="info-title">Interactive Question</div>
                        <div className="question-section">
                        <div className="question-title">
                            {showingFinalResult
                                ? "Final recommendation"
                                : (questionNumber
                                    ? `Question ${questionNumber}: ${comparisonStatus ? "Recorded comparison" : "Please choose the entity you prefer."}`
                                    : "Here is the returned entity.")}
                        </div>
                        <table className="group-table">
                            <colgroup>
                                {questionColPercents.map((p, i) => (
                                    <col key={i} style={{ width: `${p}%` }} />
                                ))}
                            </colgroup>
                            {dataGroup2.length > 0 ? (
                                <>
                                    <thead>
                                        <EntityAttrHeader labels={attrLabels} trailing />
                                    </thead>
                                    <tbody>
                                        <tr className={replayChoice === 1 ? "cmp-chosen" : ""}>
                                            <td>1</td>
                                            {dataGroup1.map((item, index) => (
                                                <td key={index}>{item}</td>
                                            ))}
                                            <td>
                                                {comparisonStatus ? (
                                                    replayChoice === 1 ? <span className="cmp-choice-tag">Automated choice</span> : null
                                                ) : (
                                                <button
                                                    className="styled-button"
                                                    onClick={() => this.sendChoiceToServer(1)}
                                                >
                                                    Choose
                                                </button>
                                                )}
                                            </td>
                                        </tr>
                                        <tr className={replayChoice === 2 ? "cmp-chosen" : ""}>
                                            <td>2</td>
                                            {dataGroup2.map((item, index) => (
                                                <td key={index}>{item}</td>
                                            ))}
                                            <td>
                                                {comparisonStatus ? (
                                                    replayChoice === 2 ? <span className="cmp-choice-tag">Automated choice</span> : null
                                                ) : (
                                                <button
                                                    className="styled-button"
                                                    onClick={() => this.sendChoiceToServer(2)}
                                                >
                                                    Choose
                                                </button>
                                                )}
                                            </td>
                                        </tr>
                                    </tbody>
                                </>
                            ) : (
                                <>
                                    <thead>
                                        <EntityAttrHeader labels={attrLabels} />
                                    </thead>
                                    <tbody>
                                        <tr>
                                            <td>1</td>
                                            {dataGroup1.map((item, index) => (
                                                <td key={index}>{item}</td>
                                            ))}
                                        </tr>
                                    </tbody>
                                </>
                            )}
                        </table>
                        </div>

                        {showingFinalResult && finalCredibility ? (
                            <>
                                <div className="info-title">Result Credibility</div>
                                <FinalCredibilityPanel data={finalCredibility} attrLabels={attrLabels} />
                            </>
                        ) : null}

                        <div className="info-title">Description of Entities</div>
                        <div id="infoContainer">
                            <div
                                className="info-block"
                                ref={this.descriptionRef}
                                style={{ overflowY: "auto", maxHeight: "220px" }}
                            >
                                {dataGroup2.length > 0 && pairExplanation ? (
                                    <PairExplanationCard explanation={pairExplanation} />
                                ) : null}
                                <div className="llm-followup">{renderTextWithBold(description)}</div>
                            </div>
                        </div>

                        <div className="info-title">Summary of Learned Information</div>
                        <div id="infoContainer">
                            <div
                                className="info-block"
                                ref={this.analysisRef}
                                style={{ overflowY: "auto", maxHeight: "220px" }}
                            >
                                {preferencePortrait ? (
                                    <PreferencePortraitCard portrait={preferencePortrait} />
                                ) : null}
                                <div className="llm-followup">{renderTextWithBold(analysis)}</div>
                            </div>
                            </div>
                        </div>
                    </div>

                    {/* Column 2 */}
                    <div className="column right-column">
                        <div className="section-title">I-Tree</div>
                        <p className="itree-note">
                            <strong>NOTE: </strong>
                            {algLabel === "AA"
                                ? "AA shows a precomputed policy preview. The highlight follows your answers on that preview. The preview leaf is not the final recommendation, and a highlighted node is not proof of the live utility range."
                                : "EA draws the interaction tree from this session. Highlighted branches follow your answers. The final recommendation is the algorithm return value, shown separately when the session ends."}
                        </p>
                        {dataGroup2.length > 0 && candidateQuestions ? (
                            <CandidateQuestionsPanel data={candidateQuestions} />
                        ) : null}
                        <div className="tree-viewport">
                            <div
                                className={`tree${algLabel === "AA" ? " tree-aa" : ""}`}
                                ref={this.treeContainerRef}
                            >
                                {treeData && (
                                    <div
                                        className="tree-inner"
                                        style={{
                                            transform: `scale(${treeZoom})`,
                                            transformOrigin: "top center",
                                        }}
                                    >
                                        <TreeNode
                                            node={treeData}
                                            path={[]}
                                            highlightPath={highlightPath}
                                            attributeLabels={attrLabels}
                                            leafCaption={algLabel === "AA" ? "Preview entity" : "Recorded leaf entity"}
                                        />
                        </div>
                                )}
                                {!treeData && treeLoading && (
                                    <div className="tree-loading" role="status" aria-live="polite">
                                        <div className="tree-loading-spinner" />
                                        <div className="tree-loading-text">
                                            {algLabel === "AA"
                                                ? "Loading model & building I-Tree…"
                                                : "Loading model & preparing I-Tree…"}
                                        </div>
                                        <div className="tree-loading-hint">
                                            This may take a moment for larger trees.
                                        </div>
                                    </div>
                                )}
                                {!treeData && sessionStarted && !treeLoading && (
                                    <p style={{ padding: "12px", maxWidth: "720px", lineHeight: 1.5 }}>
                                        No tree payload yet (check server logs / model path). Path highlight and utility plots still update during interaction.
                                    </p>
                                )}
                            </div>
                            {treeData && (
                                <div className="tree-zoom-controls" title="Zoom I-Tree">
                                    <button
                                        type="button"
                                        className="tree-zoom-btn"
                                        onClick={this.zoomTreeOut}
                                        aria-label="Zoom out"
                                    >
                                        −
                                    </button>
                                    <button
                                        type="button"
                                        className="tree-zoom-btn tree-zoom-pct"
                                        onClick={this.resetTreeZoom}
                                        title="Reset to 100%"
                                    >
                                        {Math.round(treeZoom * 100)}%
                                    </button>
                                    <button
                                        type="button"
                                        className="tree-zoom-btn"
                                        onClick={this.zoomTreeIn}
                                        aria-label="Zoom in"
                                    >
                                        +
                                    </button>
                                    <button
                                        type="button"
                                        className="tree-zoom-btn"
                                        onClick={this.fitTreeToView}
                                        title="Fit tree to view"
                                        aria-label="Fit to view"
                                    >
                                        Fit
                                    </button>
                                </div>
                            )}
                        </div>
                    </div>
                </div>

                <br/>
                <div className="middle-results-section">
                    <h4 className="section-title">Middle Results</h4>
                    <p style={{ 'width': '100%', 'maxWidth': '100%', 'boxSizing': 'border-box', 'background': 'gainsboro', 'borderRadius': '5px',  'padding': '10px',
                            'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-6px', 'margin-bottom': '0px'}}>
                            <strong>NOTE: </strong>This part shows the details of the utility range that contains your utility vector. 
                            The first and third figures offer critical information about the utility range, while the second figure 
                            shows a visualization of the utility range. 
                    </p>
                    <div className="three-column-section">
                        <div className="column">
                            <div className="info-title">Distance</div><br/>
                            <p style={{ 'width': '100%', 'maxWidth': '100%', 'boxSizing': 'border-box', 'background': 'white', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-20px', 'margin-bottom': '0px'}}>
                                The outer rectangle is the smallest axis-aligned rectangle containing the utility range. This figure
                                shows the largest Euclidean distance between two vertices of the outer rectangle after each interactive round.
                                The interaction process stops if the distance is smaller than 1.2.
                            </p>
                            <canvas ref={this.distanceChartRef} id="distanceChart"></canvas>
                        </div>

                        
                        <div className="column">
                            <div className="info-title">Utility Range</div><br/>
                            <p style={{ 'width': '100%', 'maxWidth': '100%', 'boxSizing': 'border-box', 'background': 'white', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-20px', 'margin-bottom': '0px'}}>
                                The utility range is the possible domain of your utility vector. Adjust the dimensions below to 
                                visualize it. 
                            </p>
                            <PreferenceSpace attributeLabels={attrLabels} />
                        </div>

                        
                        <div className="column">
                            <div className="info-title">Hyperplanes</div><br/>
                            <p style={{ 'width': '100%', 'maxWidth': '100%', 'boxSizing': 'border-box', 'background': 'white', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-20px', 'margin-bottom': '0px'}}>
                                This table shows the hyperplanes that bounds the utility range. 
                            </p>
                            <div className="table-container hyperplanes-scroll">
                                <table>
                                    <thead>
                                        <tr>
                                            {Array.from({
                                                length: Math.max(
                                                    (hyperplanes[0] && hyperplanes[0].length) || 0,
                                                    attrLabels.length,
                                                    4
                                                )
                                            }, (_, i) => (
                                                <th key={i} title={attrLabels[i] || `Dim ${i + 1}`}>
                                                    Dim {i + 1}
                                                </th>
                                            ))}
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {hyperplanes.map((entry, index) => (
                                            <tr key={index}>
                                                {entry.map((value, i) => (
                                                    <td key={i} title={value}>{value.toFixed(4)}</td>
                                                ))}
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </div>
                <button className="styled-button layout-return-btn" onClick={() => this.startAgain()}>
                    Return
                </button>
                {this.renderComparisonModal()}
            </div>
        );
    }
}

const mapStateToProps = ({ inferenceAlgorithm, pendingModelRunId, returnToComparison }) => ({
    inferenceAlgorithm,
    pendingModelRunId,
    returnToComparison,
});

const mapDispatchToProps = dispatch => ({
    restartedAgain: () => {
        dispatch(setActiveComponent("Welcome"));
    },
    updateConvexHull: vertices => dispatch(updateConvexHull(vertices)),
    setInferenceAlgorithm: alg => dispatch(setInferenceAlgorithm(alg)),
    clearPendingModelRunId: () => dispatch(setPendingModelRunId(null)),
    setTrainingAlgorithm: (alg) => dispatch(setTrainingAlgorithm(alg)),
    setTrainingPrefill: (prefill) => dispatch(setTrainingPrefill(prefill)),
    setReturnToComparison: (payload) => dispatch(setReturnToComparison(payload)),
    clearReturnToComparison: () => dispatch(setReturnToComparison(null)),
    goTraining: () => dispatch(setActiveComponent("TrainingPage")),
});

export default connect(mapStateToProps, mapDispatchToProps)(InteractionPage);
