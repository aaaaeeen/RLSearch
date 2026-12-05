// src/components/TrainingPage.js
import React, { Component } from "react";
import Chart from "chart.js";
import { createQuestionChart, QUESTION_WINDOW, trainingChartAxes } from "./questionChart";
import "../css/TrainingPage.css";
import {
    setActiveComponent,
    setPendingModelRunId,
    setTrainingAlgorithm,
    setInferenceAlgorithm,
    setTrainingPrefill,
    setReturnToComparison,
} from "../actions";
import { connect } from "react-redux";
import AlgHelpIcon, { ALG_TOOLTIP_AA, ALG_TOOLTIP_EA } from "./AlgHelpIcon";
import DatasetConfigPicker from "./DatasetConfigPicker";
import {
    fetchEnhancedPools,
    fetchRuns,
    fetchQueryConfigAttrs,
    createTrainingRun,
} from "../api/preprocessApi";



class TrainingPage extends Component {
    constructor(props) {
        super(props);
        this.state = {
            params: {
                threshold: 0.25,
                gamma: 0.8,
                epsilonTrain: 0.5,
                alpha: 0.05,
                maxMemorySize: 5000,
                batchSize: 64,
                actionSpaceSize: 5,
                trainingSize: 1000,
                utility_vector: { Year: 0.25, Price: 0.25, Mileage: 0.25, Tax: 0.25 }
            },
            datasetSel: {
                brand_id: "audi",
                sample_n: 100,
                seed: 42,
                extra_attrs: [],
                config_id: "ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax",
                use_legacy_car: false,
                attributes: ["year", "price", "mileage", "tax"],
            },
            memory: [],
            timeHistory: [],
            numQuestionHistory: [],
            checkpointEpochs: [],
            trainingEpoch: null,
            trainingTotal: null,
            isTraining: false,
            enhancedPools: [],
            selectedEnhancedPoolId: null,
            selectedDatasetId: null,
            enhancedPoolOpen: true,
            queryPoolAttrs: null,
            modelRunId: null,
            modelRunStatus: null,
            modelRunCheckpoint: null,
            trainingCreateError: null,
            prefillBanner: null,
        };
        this.timeChartRef = React.createRef();
        this.questionChartRef = React.createRef();
        this.tableContainerRef = React.createRef();
        this.socket = null;
    }

    componentDidMount() {
        this.applyTrainingPrefill();
        this.loadEnhancedPools();
    }

    applyTrainingPrefill = () => {
        const prefill = this.props.trainingPrefill;
        if (!prefill) return;
        if (prefill.algorithm && this.props.setTrainingAlgorithm) {
            this.props.setTrainingAlgorithm(prefill.algorithm);
        }
        const params = { ...this.state.params };
        if (prefill.epsilon != null) params.threshold = Number(prefill.epsilon);
        if (prefill.epochs != null) params.trainingSize = Number(prefill.epochs);
        if (prefill.action_space != null) params.actionSpaceSize = Number(prefill.action_space);
        this.setState({
            params,
            selectedEnhancedPoolId: prefill.enhanced_pool_id || this.state.selectedEnhancedPoolId,
            prefillBanner: prefill,
        });
        if (this.props.clearTrainingPrefill) {
            this.props.clearTrainingPrefill();
        }
    };

    loadEnhancedPools = async () => {
        try {
            const [reg, legacy] = await Promise.all([
                fetchRuns(null, {
                    runType: "enhanced_pool",
                    status: "completed",
                }).catch(() => ({ runs: [] })),
                fetchEnhancedPools().catch(() => ({ pools: [] })),
            ]);
            const datasetLabel = (id) => {
                const d = String(id || "ukaudi").toLowerCase();
                if (d === "ukaudi" || d === "uk_audi" || d === "audi") return "uk-audi";
                return d;
            };
            const fromReg = (reg.runs || []).map((r) => ({
                id: r.run_id,
                display_name: r.display_name || r.run_id,
                status: r.status,
                created_at: r.created_at,
                lineage: r.lineage || {},
                dataset_id: r.dataset_id || "ukaudi",
                dataset_label: datasetLabel(r.dataset_id || "ukaudi"),
                source: "registry",
            }));
            const fromLegacy = (legacy.pools || [])
                .filter((p) => p.source === "legacy" || p.file)
                .map((p) => ({
                    id: p.enhanced_pool_id || p.file,
                    display_name: p.display_name || p.file,
                    status: p.status || "completed",
                    created_at: p.created_at,
                    lineage: p.lineage || {},
                    dataset_id: p.dataset_id || "ukaudi",
                    dataset_label: datasetLabel(p.dataset_id || "ukaudi"),
                    source: p.source || "legacy",
                    file: p.file,
                }));
            // Prefer registry rows; keep unique legacy files
            const seen = new Set(fromReg.map((x) => x.id));
            const merged = fromReg.concat(
                fromLegacy.filter((x) => x.source === "legacy" && !seen.has(x.id))
            );
            const prefillPool =
                (this.state.prefillBanner && this.state.prefillBanner.enhanced_pool_id) ||
                null;
            const selected =
                this.state.selectedEnhancedPoolId ||
                prefillPool ||
                (merged[0] && merged[0].id) ||
                null;
            const selectedPool = merged.find((p) => p.id === selected);
            this.setState(
                {
                    enhancedPools: merged,
                    selectedEnhancedPoolId: selected,
                    selectedDatasetId: (selectedPool && selectedPool.dataset_id) || null,
                },
                () => {
                    if (selected) this.loadQueryPoolAttrs(selected);
                }
            );
        } catch (e) {
            this.setState({ enhancedPools: [] });
        }
    };

    loadQueryPoolAttrs = async (poolId) => {
        if (!poolId) {
            this.setState({ queryPoolAttrs: null });
            return;
        }
        try {
            const pool = (this.state.enhancedPools || []).find((p) => p.id === poolId);
            const datasetId =
                (pool && pool.dataset_id) || this.state.selectedDatasetId || "ukaudi";
            const data = await fetchQueryConfigAttrs(datasetId, poolId);
            this.setState({ queryPoolAttrs: data });
        } catch (e) {
            this.setState({
                queryPoolAttrs: {
                    enhanced_pool_id: poolId,
                    legacy_fallback: true,
                    error: String(e && e.message ? e.message : e),
                },
            });
        }
    };

    selectEnhancedPool = (poolId) => {
        const pool = (this.state.enhancedPools || []).find((p) => p.id === poolId);
        this.setState(
            {
                selectedEnhancedPoolId: poolId,
                selectedDatasetId: (pool && pool.dataset_id) || this.state.selectedDatasetId,
            },
            () => this.loadQueryPoolAttrs(poolId)
        );
    };

    /** Same chip classes as Prepare Data Step 5/6 run-status. */
    runStatusClass = (status) => {
        const s = String(status || "").toLowerCase();
        if (s === "completed") return "run-status run-status-completed";
        if (s === "running") return "run-status run-status-running";
        if (s === "partial") return "run-status run-status-partial";
        if (s === "failed") return "run-status run-status-failed";
        if (s === "cancelled") return "run-status run-status-cancelled";
        if (s === "pending") return "run-status run-status-pending";
        if (s === "archived") return "run-status run-status-archived";
        return "run-status";
    };

    /** Step-5 style: texts generated / n and texts matched / texts generated */
    poolFunnelCounts = (qa) => {
        const q = qa || {};
        const poolSize =
            q.pool_size != null ? Number(q.pool_size) : null;
        const matched =
            q.reliable_matched_entities != null
                ? Number(q.reliable_matched_entities)
                : null;
        let matchable =
            q.matchable_left_count != null
                ? Number(q.matchable_left_count)
                : null;
        if (
            matchable == null &&
            matched != null &&
            q.unmatched_or_missing_text_entities != null
        ) {
            matchable =
                matched + Number(q.unmatched_or_missing_text_entities);
        }
        return { poolSize, matchable, matched };
    };

    componentDidUpdate(_, prevState) {
        // Initialize charts if they haven't been created
        if (!this.timeChart && !this.questionChart && this.timeChartRef.current && this.questionChartRef.current) {
            this.initializeCharts();
        }

        if (this.timeChart && this.questionChart) {
            if (
                prevState.timeHistory !== this.state.timeHistory ||
                prevState.numQuestionHistory !== this.state.numQuestionHistory ||
                prevState.checkpointEpochs !== this.state.checkpointEpochs
            ) {
                this.refreshTrainingCharts();
            }
        }

        if (prevState.memory !== this.state.memory) {
            const container = this.tableContainerRef.current;
            container.scrollTop = container.scrollHeight;
        }
        
    }

    componentWillUnmount() {
        if (this.socket) {
            this.socket.close();
        }
    }

    startWebSocket = () => {
        this.socket = new WebSocket("ws://localhost:8000/");
        this.socket.onopen = this.sendTrainingParams;
        this.socket.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.type === "training_progress") {
                this.setState({
                    trainingEpoch: data.epoch,
                    trainingTotal: data.total,
                    modelRunStatus: "running",
                });
            } else if (data.type === "training_data") {
                this.setState({
                    timeHistory: data.time_history,
                    numQuestionHistory: data.num_question_history,
                    checkpointEpochs: data.checkpoint_epochs || [],
                    memory: data.memory
                });
            } else if (data.type === "training_finished") {
                this.setState({
                    modelRunStatus: data.status || "completed",
                    modelRunId: data.model_run_id || this.state.modelRunId,
                    isTraining: false,
                });
                if (this.props.returnToComparison && this.props.returnToComparison.signature) {
                    this.props.setReturnToComparison({
                        ...this.props.returnToComparison,
                        completed_model_run_id: data.model_run_id || this.state.modelRunId,
                        completed_algorithm: this.props.trainingAlgorithm,
                    });
                }
            } else if (data.type === "training_error") {
                this.setState({
                    trainingCreateError: data.message,
                    modelRunStatus: "failed",
                    isTraining: false,
                });
            } else if (data.type === "training_stopped") {
                this.setState({
                    modelRunStatus: "cancelled",
                    isTraining: false,
                });
            }
        };
        this.socket.onclose = (event) => {
            this.setState((prev) => ({
                isTraining: false,
                trainingCreateError:
                    prev.isTraining && prev.modelRunStatus === "running"
                        ? `Training connection closed (code ${event.code}${event.reason ? `: ${event.reason}` : ""}). Check the backend training log for the current run.`
                        : prev.trainingCreateError,
                modelRunStatus:
                    prev.isTraining && prev.modelRunStatus === "running"
                        ? "failed"
                        : prev.modelRunStatus,
            }));
        };
    };

    sendTrainingParams = () => {
        const { params, datasetSel, modelRunId } = this.state;
        const ds = datasetSel || {};
        const trainingParams = {
            ...params,
            utility_vector: Object.values(params.utility_vector),
            algorithm: this.props.trainingAlgorithm,
            model_run_id: modelRunId || undefined,
            config_id: ds.config_id,
            brand_id: ds.brand_id,
            sample_n: ds.sample_n,
            seed: ds.seed,
            extra_attrs: ds.extra_attrs || [],
            filter_attrs: ds.filter_attrs || [],
            core_attrs: ds.core_attrs || ds.selected_core_attributes || undefined,
            selected_core_attributes: ds.selected_core_attributes || ds.core_attrs || undefined,
            enhanced_pool_id: ds.enhanced_pool_id || this.state.selectedEnhancedPoolId || undefined,
            filter_values: ds.filter_values || {},
            dataset_id: ds.dataset_id || this.state.selectedDatasetId || "ukaudi",
            use_legacy_car: !!ds.use_legacy_car,
            pool_mode: ds.pool_mode || "near_skyline",
            pool_target: ds.pool_target,
            pool_multiplier: ds.pool_multiplier,
            attribute_recommendation: ds.attribute_recommendation || undefined,
        };
        this.socket.send(JSON.stringify({ type: "training", params: trainingParams }));
    };

    brandLabel = () => {
        const ds = this.state.datasetSel || {};
        if (ds.brand_label) return ds.brand_label;
        if (ds.brand_id === "audi") return "UK Used Car — Audi";
        return ds.brand_id || "—";
    };

    strategyLabel = () => {
        const mode = (this.state.datasetSel && this.state.datasetSel.pool_mode) || "near_skyline";
        return mode === "strict" ? "strict skyline" : "near-skyline ×2.5";
    };

    openInferenceWithRun = () => {
        const id = this.state.modelRunId;
        if (!id) return;
        if (this.props.setPendingModelRunId) {
            this.props.setPendingModelRunId(id);
        }
        if (this.props.setInferenceAlgorithm && this.props.trainingAlgorithm) {
            this.props.setInferenceAlgorithm(this.props.trainingAlgorithm);
        }
        if (this.props.goInference) {
            this.props.goInference();
        }
    };

    returnToComparisonSetup = () => {
        if (this.props.returnToComparison && this.props.setReturnToComparison) {
            this.props.setReturnToComparison({
                ...this.props.returnToComparison,
                completed_model_run_id: this.state.modelRunId,
                completed_algorithm: this.props.trainingAlgorithm,
                reopen: true,
            });
        }
        if (this.props.goInference) {
            this.props.goInference();
        }
    };

    handleDatasetChange = (sel) => {
        const attrs = (sel.attributes && sel.attributes.length)
            ? sel.attributes
            : ["year", "price", "mileage", "tax"];
        const equal = 1 / attrs.length;
        const utility_vector = {};
        attrs.forEach((a) => {
            const label = a.charAt(0).toUpperCase() + a.slice(1);
            utility_vector[label] = equal;
        });
        this.setState((prev) => ({
            datasetSel: sel,
            params: { ...prev.params, utility_vector },
        }));
    };

    /**
     * Sliding window: full history stays in state; charts show the latest points only.
     */
    buildChartWindow = () => {
        const maxN = QUESTION_WINDOW;
        const { timeHistory, numQuestionHistory, checkpointEpochs } = this.state;
        const len = timeHistory.length;
        if (len === 0) {
            return { timeSlice: [], questionSlice: [], labels: [] };
        }
        const start = Math.max(0, len - maxN);
        const timeSlice = timeHistory.slice(start);
        const questionSlice = numQuestionHistory.slice(start);
        let labels;
        if (checkpointEpochs && checkpointEpochs.length === len) {
            labels = checkpointEpochs.slice(start).map(String);
        } else {
            labels = timeSlice.map((_, j) => String((start + j + 1) * 10));
        }
        return { timeSlice, questionSlice, labels };
    };

    refreshTrainingCharts = () => {
        const w = this.buildChartWindow();
        if (!this.timeChart || !this.questionChart) return;
        this.timeChart.data.labels = w.labels;
        this.timeChart.data.datasets[0].data = w.timeSlice;
        this.timeChart.data.datasets[0].label = "Training Time";
        this.questionChart.data.labels = w.labels;
        this.questionChart.data.datasets[0].data = w.questionSlice;
        this.questionChart.data.datasets[0].label = "Number of Questions";
        this.timeChart.update();
        this.questionChart.update();
    };

    initializeCharts = () => {
        const ctxTime = this.timeChartRef.current.getContext("2d");
        const ctxQuestion = this.questionChartRef.current.getContext("2d");

        const w = this.buildChartWindow();

        this.timeChart = new Chart(ctxTime, {
            type: "line",
            data: {
                labels: w.labels,
                datasets: [{ label: "Training Time", 
                    data: w.timeSlice,
                    borderColor: 'rgba(75, 192, 192, 1)',
                    borderWidth: 2,
                    fill: false,
                    tension: 0 }]
            },
            options: trainingChartAxes("Training time (s)")
        });

        this.questionChart = createQuestionChart(ctxQuestion, w.labels, w.questionSlice);
    };

    handleChange = (e, param, isUtility = false) => {
        const value = parseFloat(e.target.value);
        this.setState((prevState) => ({
            params: isUtility
                ? {
                    ...prevState.params,
                    utility_vector: { ...prevState.params.utility_vector, [param]: value }
                }
                : { ...prevState.params, [param]: value }
        }));
    };

    startTraining = async () => {
        const { params, datasetSel, selectedEnhancedPoolId, queryPoolAttrs } = this.state;
        const ds = datasetSel || {};
        if (!ds.config_id && !ds.use_legacy_car) {
            this.setState({
                trainingCreateError:
                    "Select an enhanced pool and configure the training candidate set first.",
            });
            return;
        }
        this.setState({
            isTraining: true,
            timeHistory: [],
            numQuestionHistory: [],
            checkpointEpochs: [],
            trainingEpoch: null,
            trainingTotal: null,
            memory: [],
            trainingCreateError: null,
            modelRunStatus: "pending",
            modelRunCheckpoint: null,
        });
        try {
            const cores =
                ds.selected_core_attributes ||
                ds.core_attrs ||
                (queryPoolAttrs && queryPoolAttrs.selected_core_attributes) ||
                [];
            const extras = ds.extra_attrs || [];
            const run = await createTrainingRun({
                status: "running",
                config_id: ds.config_id,
                enhanced_pool_id:
                    ds.enhanced_pool_id || selectedEnhancedPoolId || undefined,
                dataset_id: ds.dataset_id || this.state.selectedDatasetId || "ukaudi",
                algorithm: this.props.trainingAlgorithm || "AA",
                epsilon: params.threshold,
                epochs: params.trainingSize,
                action_space: params.actionSpaceSize,
                brand_id: ds.brand_id,
                brand: this.brandLabel(),
                sample_n: ds.sample_n,
                seed: ds.seed,
                candidate_pool_strategy: ds.pool_mode || "near_skyline",
                pool_mode: ds.pool_mode || "near_skyline",
                pool_target: ds.pool_target,
                pool_multiplier: ds.pool_multiplier,
                selected_core_attributes: cores,
                selected_supplement_attributes: extras,
                filter_attrs: ds.filter_attrs || [],
                filter_values: ds.filter_values || {},
                attributes: ds.attributes || [],
                preference_directions:
                    (queryPoolAttrs && queryPoolAttrs.preference_directions) || {},
                use_legacy_car: !!ds.use_legacy_car,
                algorithm_input_path: ds.config_id
                    ? `algorithm_input/${ds.config_id}`
                    : undefined,
            });
            this.setState(
                {
                    modelRunId: run.model_run_id,
                    modelRunStatus: run.status || "running",
                    modelRunCheckpoint: run.checkpoint_path || null,
                },
                () => this.startWebSocket()
            );
        } catch (e) {
            this.setState({
                isTraining: false,
                modelRunStatus: "failed",
                trainingCreateError: String(e && e.message ? e.message : e),
            });
        }
    };

    stopTraining = () => {
        if (this.socket && this.socket.readyState === WebSocket.OPEN) {
            this.socket.send(JSON.stringify({ type: "stop_training" }));
            this.socket.close();
        }
        this.setState({ isTraining: false });
    };

    startAgain = () =>
    {
        if(this.socket)
            this.socket.close()
        this.props.restartedAgain();
    };

    render() {
        const { params, memory, isTraining, trainingEpoch, trainingTotal } = this.state;

        return (
            <div className="train-root">
                <h1 className="cool-title">TRAINING</h1>

                <div className="settings-container query-config-workspace">
                    <h4 className="section-title">Query Config</h4>
                    <p className="qc-subtitle">
                        Select an enhanced pool, then configure preference attributes for training
                        and inference.
                    </p>
                    <p className="qc-tip-banner">
                        Core attributes are loaded from the selected enhanced pool. Add up to 3
                        supplement attributes from the same pool. Training and inference will reuse
                        one config_id to keep the pool, attributes, and sampling settings
                        consistent.
                    </p>

                    {/* A. Select Enhanced Pool */}
                    <div className="qc-block">
                        <h5 className="qc-block-title">A. Select Enhanced Pool</h5>
                        <p className="qc-block-help">
                            Choose a completed enhanced pool from Prepare Data. Core attributes and
                            supplement candidates will be loaded from the selected pool version.
                        </p>
                        <div
                            className="enhanced-pool-toggle"
                            role="button"
                            tabIndex={0}
                            onClick={() =>
                                this.setState({
                                    enhancedPoolOpen: !this.state.enhancedPoolOpen,
                                })
                            }
                            onKeyDown={(e) => {
                                if (e.key === "Enter" || e.key === " ") {
                                    e.preventDefault();
                                    this.setState({
                                        enhancedPoolOpen: !this.state.enhancedPoolOpen,
                                    });
                                }
                            }}
                        >
                            <span className="enhanced-pool-caret" aria-hidden="true">
                                {this.state.enhancedPoolOpen ? "▼" : "▶"}
                            </span>
                            <span className="enhanced-pool-toggle-text">
                                Completed enhanced pools
                            </span>
                        </div>
                        {this.state.enhancedPoolOpen ? (
                            this.state.enhancedPools && this.state.enhancedPools.length ? (
                                <div className="enhanced-pool-table-wrap">
                                    <table className="enhanced-pool-table">
                                        <thead>
                                            <tr>
                                                <th>Select</th>
                                                <th>Status</th>
                                                <th>Display name</th>
                                                <th>Dataset</th>
                                                <th>Pool ID</th>
                                                <th>Text run</th>
                                                <th>Matching run</th>
                                                <th>Texts generated</th>
                                                <th>Texts matched</th>
                                                <th>Attributes</th>
                                                <th>Created at</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {this.state.enhancedPools.map((p) => {
                                                const qa =
                                                    this.state.selectedEnhancedPoolId === p.id
                                                        ? this.state.queryPoolAttrs
                                                        : null;
                                                const { poolSize, matchable, matched } =
                                                    this.poolFunnelCounts(qa);
                                                const withText =
                                                    qa && matchable != null && poolSize != null
                                                        ? `${matchable} / ${poolSize}`
                                                        : "—";
                                                const accepted =
                                                    qa && matched != null && matchable != null
                                                        ? `${matched} / ${matchable}`
                                                        : "—";
                                                const nText =
                                                    qa &&
                                                    Array.isArray(qa.text_enhanced_attributes)
                                                        ? `${qa.text_enhanced_attributes.length} text attrs`
                                                        : "—";
                                                const legacyTag =
                                                    qa && qa.legacy_fallback ? (
                                                        <span className="qc-legacy-tag">
                                                            legacy fallback
                                                        </span>
                                                    ) : null;
                                                return (
                                                    <tr
                                                        key={p.id}
                                                        className={
                                                            this.state.selectedEnhancedPoolId ===
                                                            p.id
                                                                ? "is-selected"
                                                                : ""
                                                        }
                                                    >
                                                        <td>
                                                            <input
                                                                type="radio"
                                                                name="enhanced-pool"
                                                                checked={
                                                                    this.state
                                                                        .selectedEnhancedPoolId ===
                                                                    p.id
                                                                }
                                                                disabled={
                                                                    p.status !== "completed"
                                                                }
                                                                onChange={() =>
                                                                    this.selectEnhancedPool(p.id)
                                                                }
                                                            />
                                                        </td>
                                                        <td>
                                                            <span
                                                                className={this.runStatusClass(
                                                                    p.status
                                                                )}
                                                            >
                                                                {p.status || "—"}
                                                            </span>
                                                        </td>
                                                        <td>
                                                            {p.display_name} {legacyTag}
                                                        </td>
                                                        <td>{p.dataset_label || "uk-audi"}</td>
                                                        <td>
                                                            <code>{p.id}</code>
                                                        </td>
                                                        <td>
                                                            {(p.lineage &&
                                                                p.lineage.text_run_id) ||
                                                                (qa && qa.text_run_id) ||
                                                                "—"}
                                                        </td>
                                                        <td>
                                                            {(p.lineage &&
                                                                p.lineage.matching_run_id) ||
                                                                (qa && qa.matching_run_id) ||
                                                                "—"}
                                                        </td>
                                                        <td title="Texts generated / entities in pool">
                                                            {withText}
                                                        </td>
                                                        <td title="Texts matched / texts generated">
                                                            {accepted}
                                                        </td>
                                                        <td>{nText}</td>
                                                        <td>
                                                            {p.created_at
                                                                ? String(p.created_at)
                                                                      .replace("T", " ")
                                                                      .slice(0, 16)
                                                                : "—"}
                                                        </td>
                                                    </tr>
                                                );
                                            })}
                                        </tbody>
                                    </table>
                                </div>
                            ) : (
                                <p className="enhanced-pool-empty">
                                    No completed enhanced pool yet. Finish Prepare Data Step 6
                                    first.
                                </p>
                            )
                        ) : null}

                        {/* Selected-pool summary (merged from former B) */}
                        {this.state.selectedEnhancedPoolId ? (
                            (() => {
                                const qa = this.state.queryPoolAttrs || {};
                                const cores = qa.selected_core_attributes || [];
                                const focusAttrs = qa.text_focus_attributes || [];
                                const bgAttrs = qa.text_background_attributes || [];
                                const allText = qa.text_enhanced_attributes || [];
                                const focusRatio = qa.focus_ratio;
                                const focusLabel =
                                    focusAttrs.length > 0
                                        ? focusAttrs.join(", ")
                                        : "—";
                                const bgLabel =
                                    bgAttrs.length > 0
                                        ? bgAttrs.join(", ")
                                        : allText.length && !focusAttrs.length
                                          ? allText.join(", ")
                                          : "—";
                                const { poolSize, matchable, matched } =
                                    this.poolFunnelCounts(qa);
                                return (
                                    <div className="qc-pool-inline-summary">
                                        <div>
                                            <strong>Texts generated:</strong>{" "}
                                            {matchable != null && poolSize != null
                                                ? `${matchable} / ${poolSize}`
                                                : "—"}
                                        </div>
                                        <div>
                                            <strong>Texts matched:</strong>{" "}
                                            {matched != null && matchable != null
                                                ? `${matched} / ${matchable}`
                                                : "—"}
                                        </div>
                                        <div>
                                            <strong>Core attributes:</strong>{" "}
                                            {cores.length ? cores.join(", ") : "loading…"}
                                        </div>
                                        <div>
                                            <strong>Text-enhanced attributes:</strong>{" "}
                                            {allText.length ? (
                                                <>
                                                    focus ({focusLabel})
                                                    {"; "}
                                                    background ({bgLabel})
                                                    {focusRatio != null
                                                        ? `; Focus priority ratio: ${Number(
                                                              focusRatio
                                                          ).toFixed(2)}`
                                                        : ""}
                                                </>
                                            ) : (
                                                "—"
                                            )}
                                        </div>
                                        {qa.legacy_fallback ? (
                                            <div className="qc-legacy-warn">
                                                Legacy fallback: this enhanced pool has no saved
                                                core snapshot. Core attributes are inferred from
                                                legacy defaults.
                                            </div>
                                        ) : null}
                                    </div>
                                );
                            })()
                        ) : (
                            <p className="qc-empty-hint" style={{ marginTop: 10 }}>
                                Please select a completed enhanced pool first. Query settings and
                                supplement attributes will be loaded after a pool is selected.
                            </p>
                        )}
                    </div>

                    {/* C + D side by side */}
                    {!this.state.selectedEnhancedPoolId ? (
                        <div className="qc-block qc-disabled-block">
                            <p className="qc-empty-hint">
                                Please select a completed enhanced pool first. Brand, Sample n,
                                Candidate pool strategy, and Supplement Attributes stay disabled
                                until then.
                            </p>
                        </div>
                    ) : (
                        <DatasetConfigPicker
                            mode="train"
                            layout="queryWorkspace"
                            hideConfigPreview
                            datasetId={this.state.selectedDatasetId || "ukaudi"}
                            enhancedPoolId={this.state.selectedEnhancedPoolId}
                            prefill={this.state.prefillBanner}
                            disabled={isTraining || !this.state.selectedEnhancedPoolId}
                            onChange={this.handleDatasetChange}
                            onPoolAttrsLoaded={(data) =>
                                this.setState({ queryPoolAttrs: data })
                            }
                        />
                    )}
                </div>
                {this.state.prefillBanner ? (
                    <p className="qc-tip-banner" style={{ margin: "8px 5px" }}>
                        Prefill from Comparison Setup for{" "}
                        <strong>{this.props.trainingAlgorithm || "AA"}</strong>
                        {this.state.prefillBanner.config_id
                            ? ` · ${this.state.prefillBanner.config_id}`
                            : ""}
                        . Review the values, then click Start Training. Training does not start
                        automatically.
                    </p>
                ) : null}
                <div className="settings-container settings-container--algo">
                    <h4 className="section-title">Algorithm Parameter Setting</h4>
                    <p style={{ 'width': '1600px', 'background': 'gainsboro', 'borderRadius': '5px',  'padding': '10px',
                        'fontSize': '16px', 'textAlign': 'left', 'margin-left': '5px', 'margin-top': '-10px', 'margin-bottom': '0px'}}>
                        <strong>NOTE: </strong>There are three sections for parameter configuration. The first defines the quality criteria
                        for the returned entities. The second specifies the utility vectors used as training data. The third
                        contains the training parameters. 
                    </p>
                    <div style={{ margin: "12px 5px", textAlign: "left" }}>
                        <span style={{ fontWeight: 600, marginRight: "8px" }}>Train which algorithm:</span>
                        <label style={{ marginRight: "16px" }}>
                            <input
                                type="radio"
                                name="trainAlg"
                                checked={this.props.trainingAlgorithm === "AA"}
                                onChange={() => this.props.setTrainingAlgorithm("AA")}
                            />
                            {" "}AA
                            <AlgHelpIcon title={ALG_TOOLTIP_AA} ariaLabel="AA algorithm description" />
                        </label>
                        <label>
                            <input
                                type="radio"
                                name="trainAlg"
                                checked={this.props.trainingAlgorithm === "EA"}
                                onChange={() => this.props.setTrainingAlgorithm("EA")}
                            />
                            {" "}EA
                            <AlgHelpIcon title={ALG_TOOLTIP_EA} ariaLabel="EA algorithm description" />
                        </label>
                    </div>
                    <div class="row">
                        <div class="half-section-left">
                            <div className="info-title2">Threshold</div>
                            <div class="vector-row2">
                                <div class="input-group">
                                <label>Regret Ratio Threshold:</label>
                                <input
                                    type="number"
                                    value={params.threshold}
                                    onChange={(e) => this.handleChange(e, "threshold")}
                                    min="0.05"
                                    max="0.3"
                                    step="0.01"
                                />
                                </div>
                            </div>
                        </div>

                        <div class="half-section-right">
                            <div className="info-title2">Utility Vector</div>
                            <div class="vector-row3">
                                {Object.keys(params.utility_vector).map((key) => (
                                    <div key={key} className="input-group">
                                        <label>{key}:</label>
                                        <input
                                            type="number"
                                            value={params.utility_vector[key]}
                                            onChange={(e) => this.handleChange(e, key, true)}
                                            min="0"
                                            max="1"
                                            step="0.05"
                                        />
                                    </div>
                                ))}
                            </div>
                        </div>
                    </div>

                    <div className="info-title2">Training Parameter Settings</div>
                    <div className="parameter-back">
                    <div class="vector-row">
                        <div class="input-group">
                            <label>Gamma:</label>
                            <input type="number" value={params.gamma} onChange={(e) => this.handleChange(e, "gamma")} min="0" max="1" step="0.01" />
                        </div>
                        <div class="input-group">
                            <label>Alpha:</label>
                            <input type="number" value={params.alpha} onChange={(e) => this.handleChange(e, "alpha")} min="0" max="1" step="0.01" />
                        </div>
                        <div class="input-group">
                            <label>Max Memory Size:</label>
                            <input type="number" value={params.maxMemorySize} onChange={(e) => this.handleChange(e, "maxMemorySize")} min="1000" max="10000" step="1000" />
                        </div>
                        <div class="input-group">
                            <label>Training Epoch:</label>
                            <input type="number" value={params.trainingSize} onChange={(e) => this.handleChange(e, "trainingSize")} min="100" max="10000" step="100" />
                        </div>
                    </div>
                    <div class="vector-row">
                        <div class="input-group">
                            <label>Epsilon:</label>
                            <input type="number" value={params.epsilonTrain} onChange={(e) => this.handleChange(e, "epsilonTrain")} min="0" max="1" step="0.01" />
                        </div>
                        <div class="input-group">
                            <label>Batch Size:</label>
                            <input type="number" value={params.batchSize} onChange={(e) => this.handleChange(e, "batchSize")} min="16" max="256" step="16" />
                        </div>
                        <div class="input-group">
                            <label>Action Space Size:</label>
                            <input type="number" value={params.actionSpaceSize} onChange={(e) => this.handleChange(e, "actionSpaceSize")} min="1" max="20" step="1" />
                        </div>
                        <div class="input-group">
                        </div>
                    </div>
                    </div>
                </div>

                {/* Temporarily hidden — Training will use summary
                <div className="train-run-summary">
                    <h5 className="qc-block-title">Training will use</h5>
                    ...
                </div>
                */}
                {this.state.trainingCreateError ? (
                    <p className="qc-legacy-warn">{this.state.trainingCreateError}</p>
                ) : null}
                {this.state.modelRunStatus === "completed" && this.state.modelRunId ? (
                    <div className="train-run-done">
                        <p>
                            Training completed. Model run:{" "}
                            <code>{this.state.modelRunId}</code>
                            {this.state.modelRunCheckpoint
                                ? ` · Checkpoint: ${this.state.modelRunCheckpoint}`
                                : ""}
                        </p>
                        {this.props.returnToComparison ? (
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.returnToComparisonSetup}
                            >
                                Return to Comparison Setup
                            </button>
                        ) : (
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.openInferenceWithRun}
                            >
                                Open Inference with this run
                            </button>
                        )}
                    </div>
                ) : null}

                <div className="button-group">
                    <button className="styled-button" onClick={this.startTraining} disabled={isTraining}>Start Training</button>
                    <button className="styled-button" onClick={this.stopTraining} disabled={!isTraining}>Stop Training</button>
                </div>
                {this.state.modelRunId && isTraining ? (
                    <p style={{ margin: "8px 5px", fontSize: "14px" }}>
                        Training run created: <code>{this.state.modelRunId}</code>
                        {" · "}Config ID:{" "}
                        <code>
                            {(this.state.datasetSel && this.state.datasetSel.config_id) || "—"}
                        </code>
                        {" · "}Status: {this.state.modelRunStatus || "running"}
                    </p>
                ) : null}
                {isTraining && trainingEpoch != null && trainingTotal != null && (
                    <p style={{ margin: "12px 5px", fontSize: "15px" }}>
                        Training progress: epoch <strong>{trainingEpoch}</strong> / <strong>{trainingTotal}</strong>{" "}
                        (same as the Training Epoch field, <strong>not divided by 10</strong>).
                        Charts add a checkpoint every 10 epochs and on the <strong>last epoch</strong>, so points are about 1/10 of total; use this line as the source of truth.
                    </p>
                )}

                <br/>
                <div class="settings-container">
                    <h4 className="section-title">Training Visualization</h4>
                    <p style={{ 'width': '1600px', 'background': 'gainsboro', 'borderRadius': '5px',  'padding': '10px',
                        'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-5px', 'margin-bottom': '0px'}}>
                        <strong>NOTE: </strong>This part displays the middle results during the training process. The first and 
                        second charts show the middle results related to the interaction. The third table shows the middle 
                        results of the reinforcement training. 
                    </p>
                    <div className="three-column-section2">
                        <div className="column2">
                            <h4 className="info-title2">Time Chart</h4>
                            <p style={{ 'width': '500px', 'background': 'none', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-10px', 'margin-bottom': '0px'}}>
                                The total training time after each training epoch. 
                            </p>
                            <canvas ref={this.timeChartRef} id="timeChart"></canvas>
                        </div>

                        <div className="column2">
                            <div className="info-title2">Question Chart</div>
                            <p style={{ 'width': '500px', 'background': 'none', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-10px', 'margin-bottom': '0px'}}>
                                The interactive questions needed after each training epoch. 
                            </p>
                            <canvas ref={this.questionChartRef} id="questionChart"></canvas>
                        </div>

                        <div className="column2">
                            <div className="info-title2">Replay Memory</div>
                            <p style={{ 'width': '500px', 'background': 'none', 'borderRadius': '5px',  'padding': '10px',
                                'fontSize': '16px', 'textAlign': 'left', 'margin-top': '-10px', 'margin-bottom': '0px'}}>
                                We use deep Q-learning to train the interactive agent. The table shows
                                the transitions stored in the replay memory. 
                            </p>
                            <div className="table-container2" ref={this.tableContainerRef}>
                                <table>
                                    <thead>
                                        <tr>
                                            <th>State</th>
                                            <th>Action</th>
                                            <th>Reward</th>
                                            <th>Next State</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {memory.map((entry, index) => (
                                            <tr key={index}>
                                                <td>{JSON.stringify(entry[0]).substring(0, 10)}...</td>
                                                <td>{entry[1] + 1}</td>
                                                <td>{entry[2]}</td>
                                                <td>{JSON.stringify(entry[3]).substring(0, 10)}...</td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </div>

                <br/>
                <button className="styled-button layout-return-btn" onClick={() => this.startAgain()}>
                    Return
                </button>
            </div>
        );
    }
}

const mapStateToProps = ({ trainingAlgorithm, trainingPrefill, returnToComparison }) => ({
    trainingAlgorithm,
    trainingPrefill,
    returnToComparison,
});

const mapDispatchToProps = dispatch => ({
    restartedAgain: () => {
        dispatch(setActiveComponent("Welcome"));
    },
    setTrainingAlgorithm: (alg) => dispatch(setTrainingAlgorithm(alg)),
    setInferenceAlgorithm: (alg) => dispatch(setInferenceAlgorithm(alg)),
    setPendingModelRunId: (id) => dispatch(setPendingModelRunId(id)),
    clearTrainingPrefill: () => dispatch(setTrainingPrefill(null)),
    setReturnToComparison: (payload) => dispatch(setReturnToComparison(payload)),
    goInference: () => dispatch(setActiveComponent("InteractionPage")),
});

export default connect(mapStateToProps, mapDispatchToProps)(TrainingPage);
