import React from "react";
import { connect } from "react-redux";
import { setActiveComponent } from "../actions";
import "../css/TrainingPage.css";
import "../css/PrepareDataPage.css";
import {
    applyCore4,
    createTask,
    deleteRun,
    fetchAttributeAnalysis,
    fetchDatasets,
    fetchDeidBatchPreview,
    fetchDeidReport,
    fetchDirectionHint,
    fetchEnhancedOverview,
    fetchEnhancedPools,
    cancelTask,
    fetchTask,
    fetchTasks,
    fetchProfile,
    fetchCore4Report,
    fetchRawOverview,
    fetchRun,
    fetchRunLogs,
    fetchRuns,
    fetchStageSummary,
    fetchMatchingQuality,
    fetchTextGenerationEstimate,
    fetchTextGenerationPreview,
    patchRun,
    suggestSoftAspects,
    profileSoftAspects,
    fetchMatchingProfile,
    buildMatchingProfile,
} from "../api/preprocessApi";
import { saveLastTrainingDataset } from "./lastTrainingDataset";
import DatasetUploadModal from "./DatasetUploadModal";

const STEP4_SUBS = [
    { id: 1, title: "Select Text Run", short: "Text run" },
    { id: 2, title: "Select Batch Size", short: "Batch size" },
    { id: 3, title: "Build Closed-world Batch", short: "Build batch" },
    { id: 4, title: "Strip IDs & Shuffle", short: "Strip & shuffle" },
    { id: 5, title: "Review Report", short: "Report" },
];

const ASPECT_ALIAS = { family: "family_use", tech: "technology" };

const STEPS = [
    { id: 1, title: "Dataset & Raw Overview" },
    { id: 2, title: "Core Selection" },
    { id: 3, title: "Text Gen & Extract" },
    { id: 4, title: "De-ID & Shuffle" },
    { id: 5, title: "LLM Matching" },
    { id: 6, title: "Enhanced Entity Pool" },
];

const DIR_OPTIONS = [
    { value: "higher_is_better", label: "higher is better" },
    { value: "lower_is_better", label: "lower is better" },
    { value: "uncertain", label: "uncertain" },
];

const DIR_LABEL = {
    higher_is_better: "higher is better",
    lower_is_better: "lower is better",
    uncertain: "uncertain",
    not_applicable: "n/a",
};

const DEFAULT_ASPECTS = [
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
];

class PrepareDataPage extends React.Component {
    state = {
        step: 1,
        datasetId: "ukaudi",
        datasets: [],
        uploadModalOpen: false,
        profile: null,
        rawOverview: null,
        overviewRenderKey: 0,
        attributeAnalysis: null,
        directions: {},
        directionSources: {},
        directionHints: {},
        selectedCore4: ["year", "price", "mileage", "tax"],
        core4Report: null,
        core4Config: null,
        stageSummary: null,
        enhancedOverview: null,
        enhancedNeedsBuild: false,
        selectedEnhancedRunId: null,
        pools: [],
        error: null,
        busy: false,
        lastTaskId: null,
        textGenProgress: null, // { current, total, etaMinutes, message, status }
        textGenEstimate: null, // { text_count, pool_rows, seconds_total, calibration }
        customAspectInput: "",
        softAspectCatalog: [],
        softAspectDetails: {}, // name -> { description, rationale }
        softAspectScenario: "",
        softAspectsBusy: false,
        softAspectsSource: "pending", // pending | llm | fallback | user
        softAspectsError: null,
        aspectProfiles: [],
        profileHash: "",
        profileBusy: false,
        shuffleDone: false,
        shuffleRunning: false,
        shuffleKey: 0,
        textForm: {
            coverage: 0.7,
            seed: 42,
            hardDensity: "medium",
            softAspects: [],
            softPerText: "1-4",
            focusRatio: 0.8,
            executor: "llm",
        },
        matchForm: {
            batch_size: 1000,
            seed: 42,
            llm_topk: 20,
            text_pool: "ukaudi_text_generated_v4.csv",
            run_llm_match: true,
            blocking_method: "gleam_graph",
            walk_len: 5,
            llm_left_limit: 0,
            min_candidates: 0,
        },
        matchingProfile: null,
        matchingProfileBusy: false,
        matchingProfileError: null,
        matchProfileOpen: true,
        matchingQuality: null,
        matchingQualityReady: false,
        matchingQualityReportAt: null,
        enrichForm: {
            pilot_dir: "gleam_closed/ukaudi_n1000_s42_v4",
            out_tag: "n1000_v4",
        },
        textPreview: null,
        textReady: false,
        deidReport: null,
        deidForm: {
            batch_size: 1000,
            seed: 42,
        },
        step4Sub: 1,
        step4Done: { 1: false, 2: false, 3: false, 4: false, 5: false },
        deidBatchPreview: null,
        step4ArtifactsOpen: false,
        step3BoxH: null,
        textRuns: [],
        deidRuns: [],
        matchingRuns: [],
        selectedTextRunId: null,
        selectedDeidRunId: null,
        selectedMatchingRunId: null,
        textRunsOpen: true,
        deidSelectOpen: true,
        matchSelectOpen: true,
        matchReportSelectOpen: true,
        enrichSelectOpen: false,
        dupDialog: null,
        deleteConfirmDialog: null,
        detailRunId: null,
        detailPayload: null,
        renamingRunId: null,
        matchAnimVisible: false,
        matchAnimPairs: [
            { from: "l1", to: "r3" },
            { from: "l2", to: "r2" },
            { from: "l3", to: "r1" },
        ],
        matchAnimKey: 0,
        matchProgress: null,
        matchAdvancedOpen: false,
        matchDevOptionsOpen: false,
        matchRiskyExpandId: null,
        step3TechDetailsOpen: false,
        step6InspectEntityId: null,
        step6PreviewFilter: "all",
        step6PreviewSearch: "",
    };

    shuffleTimer = null;
    tgGridRef = React.createRef();
    matchingBoardRef = React.createRef();
    connectionLayerRef = React.createRef();
    matchingAnimCardRef = React.createRef();
    matchResizeObserver = null;

    componentDidMount() {
        this.loadDatasets();
        this.loadProfile();
        this.loadRaw();
    }

    componentDidUpdate(prevProps, prevState) {
        if (this.state.step === 3) {
            this.syncStep3BoxHeight();
        }
        if (prevState.step !== 3 && this.state.step === 3) {
            requestAnimationFrame(() => this.syncStep3BoxHeight());
            // Entering Step 3: open E so users can pick / see existing versions.
            this.setState({ textRunsOpen: true }, () =>
                this.loadTextRuns({ openPanel: true })
            );
            this.loadSoftAspectSuggestions();
            this.loadTextGenEstimate();
        }
        if (
            prevState.datasetId !== this.state.datasetId &&
            this.state.step === 3
        ) {
            this.setState({ textRunsOpen: true, selectedTextRunId: null, textPreview: null });
            this.loadSoftAspectSuggestions(true);
            this.loadTextRuns({ openPanel: true, selectLatest: true });
            this.loadTextGenEstimate();
        }
        if (this.state.step === 3 && prevState.textForm !== this.state.textForm) {
            const a = prevState.textForm || {};
            const b = this.state.textForm || {};
            if (
                a.coverage !== b.coverage ||
                a.softPerText !== b.softPerText ||
                a.hardDensity !== b.hardDensity ||
                (a.softAspects || []).length !== (b.softAspects || []).length
            ) {
                this.loadTextGenEstimate();
            }
        }
        if (prevState.step !== 4 && this.state.step === 4) {
            this.loadTextRuns();
            this.loadDeidRuns();
            if (this.state.shuffleDone && this.state.deidReport) {
                this.setState({
                    step4Sub: 5,
                    step4Done: { 1: true, 2: true, 3: true, 4: true, 5: true },
                });
            }
        }
        if (
            this.state.matchAnimVisible &&
            (!prevState.matchAnimVisible ||
                prevState.matchAnimKey !== this.state.matchAnimKey ||
                prevState.step !== 5)
        ) {
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    this.drawMatchAnimLines();
                    if (this.matchingAnimCardRef.current) {
                        this.matchingAnimCardRef.current.scrollIntoView({
                            behavior: "smooth",
                            block: "start",
                        });
                    }
                });
            });
            this.bindMatchAnimResize();
        }
        if (prevState.matchAnimVisible && !this.state.matchAnimVisible) {
            this.unbindMatchAnimResize();
        }
    }

    componentWillUnmount() {
        if (this.shuffleTimer) clearTimeout(this.shuffleTimer);
        this.unbindMatchAnimResize();
    }

    syncStep3BoxHeight = () => {
        if (!this.tgGridRef.current) return;
        const h = this.tgGridRef.current.offsetHeight;
        if (h && h !== this.state.step3BoxH) {
            this.setState({ step3BoxH: h });
        }
    };

    buildRandomMatchPairs = () => {
        const leftIds = ["l1", "l2", "l3", "ln"];
        const rightIds = ["r1", "r2", "r3", "rn"];
        const shuffled = rightIds.slice();
        for (let i = shuffled.length - 1; i > 0; i -= 1) {
            const j = Math.floor(Math.random() * (i + 1));
            const tmp = shuffled[i];
            shuffled[i] = shuffled[j];
            shuffled[j] = tmp;
        }
        return leftIds.map((from, i) => ({ from, to: shuffled[i] }));
    };

    bindMatchAnimResize = () => {
        this.unbindMatchAnimResize();
        const board = this.matchingBoardRef.current;
        if (!board || typeof ResizeObserver === "undefined") {
            window.addEventListener("resize", this.drawMatchAnimLines);
            return;
        }
        this.matchResizeObserver = new ResizeObserver(() => this.drawMatchAnimLines());
        this.matchResizeObserver.observe(board);
        window.addEventListener("resize", this.drawMatchAnimLines);
    };

    unbindMatchAnimResize = () => {
        if (this.matchResizeObserver) {
            this.matchResizeObserver.disconnect();
            this.matchResizeObserver = null;
        }
        window.removeEventListener("resize", this.drawMatchAnimLines);
    };

    getMatchAnimPoint = (board, el, side) => {
        const boardRect = board.getBoundingClientRect();
        const rect = el.getBoundingClientRect();
        const x =
            side === "right" ? rect.right - boardRect.left : rect.left - boardRect.left;
        const y = rect.top - boardRect.top + rect.height / 2;
        return { x, y };
    };

    createMatchAnimCurve = (fromPoint, toPoint) => {
        const dx = Math.max(80, (toPoint.x - fromPoint.x) * 0.42);
        const c1x = fromPoint.x + dx;
        const c1y = fromPoint.y;
        const c2x = toPoint.x - dx;
        const c2y = toPoint.y;
        return `M ${fromPoint.x} ${fromPoint.y} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${toPoint.x} ${toPoint.y}`;
    };

    drawMatchAnimLines = () => {
        const board = this.matchingBoardRef.current;
        const svg = this.connectionLayerRef.current;
        if (!board || !svg || !this.state.matchAnimVisible) return;

        const rect = board.getBoundingClientRect();
        svg.setAttribute("viewBox", `0 0 ${rect.width} ${rect.height}`);
        svg.setAttribute("width", String(rect.width));
        svg.setAttribute("height", String(rect.height));

        svg.querySelectorAll(".match-line, .moving-dot").forEach((el) => el.remove());

        (this.state.matchAnimPairs || []).forEach((pair, index) => {
            const leftEl = board.querySelector(`[data-left-id="${pair.from}"]`);
            const rightEl = board.querySelector(`[data-right-id="${pair.to}"]`);
            if (!leftEl || !rightEl) return;

            const fromPoint = this.getMatchAnimPoint(board, leftEl, "right");
            const toPoint = this.getMatchAnimPoint(board, rightEl, "left");
            const d = this.createMatchAnimCurve(fromPoint, toPoint);

            const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
            path.setAttribute("class", "match-line");
            path.setAttribute("d", d);
            path.style.animationDelay = `${index * 0.22}s`;
            svg.appendChild(path);

            const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
            dot.setAttribute("class", "moving-dot");
            dot.style.animationDelay = `${index * 0.22}s`;

            const motion = document.createElementNS(
                "http://www.w3.org/2000/svg",
                "animateMotion"
            );
            motion.setAttribute("dur", "2.6s");
            motion.setAttribute("repeatCount", "indefinite");
            motion.setAttribute("path", d);
            motion.setAttribute("begin", `${index * 0.22}s`);

            dot.appendChild(motion);
            svg.appendChild(dot);
        });
    };

    renderClueList(raw) {
        const items = String(raw || "")
            .split("|")
            .map((s) => s.trim())
            .filter(Boolean);
        if (!items.length) return null;
        return (
            <ul className="clue-list">
                {items.map((it, i) => (
                    <li key={i}>{it}</li>
                ))}
            </ul>
        );
    }

    loadDatasets = async () => {
        try {
            const data = await fetchDatasets();
            const datasets = (data && data.datasets) || [];
            // Ensure at least UK Audi appears as a selectable option
            const hasAudi = datasets.some((d) => d.dataset_id === "ukaudi");
            const list = hasAudi
                ? datasets
                : [
                      {
                          dataset_id: "ukaudi",
                          label: "UK Audi used cars",
                          available: true,
                      },
                  ].concat(datasets);
            this.setState({ datasets: list });
        } catch (e) {
            this.setState({
                datasets: [
                    {
                        dataset_id: "ukaudi",
                        label: "UK Audi used cars",
                        available: true,
                    },
                ],
            });
        }
    };

    openUploadModal = () => {
        this.setState({ uploadModalOpen: true, error: null });
    };

    closeUploadModal = () => {
        this.setState({ uploadModalOpen: false });
    };

    onDatasetUploaded = async (datasetId) => {
        // Force a full remount of Step-1 overview after Import (no stale sample rows).
        this.setState({
            uploadModalOpen: false,
            datasetId,
            error: null,
            busy: true,
            rawOverview: null,
            overviewRenderKey: (this.state.overviewRenderKey || 0) + 1,
            profile: null,
            attributeAnalysis: null,
            core4Report: null,
            enhancedOverview: null,
            stageSummary: null,
        });
        try {
            await this.loadDatasets();
            await this.loadProfile();
            await this.loadRaw();
            this.setState({ busy: false, step: 1 });
        } catch (e) {
            this.setState({
                busy: false,
                error: String(e && e.message ? e.message : e),
            });
        }
    };

    onDatasetChange = (e) => {
        const datasetId = e.target.value;
        this.setState(
            {
                datasetId,
                rawOverview: null,
                enhancedOverview: null,
                attributeAnalysis: null,
                core4Report: null,
                core4Config: null,
                stageSummary: null,
                profile: null,
            },
            () => {
                this.loadProfile();
                this.loadRaw();
            }
        );
    };

    loadProfile = async () => {
        try {
            const data = await fetchProfile(this.state.datasetId);
            const profile = data.profile || {};
            this.setState({
                profile,
                error: null,
                softAspectsSource: "pending",
                textForm: {
                    ...this.state.textForm,
                    coverage: profile.default_coverage != null ? profile.default_coverage : 0.7,
                    seed: profile.default_seed || 42,
                    // Soft clues come from LLM suggest on Step 3 — do not bake car presets here.
                    softAspects:
                        this.state.softAspectsSource === "user"
                            ? this.state.textForm.softAspects
                            : [],
                    executor: "llm",
                },
                enrichForm: {
                    pilot_dir:
                        profile.official_matching_dir ||
                        "gleam_closed/ukaudi_n1000_s42_v4",
                    out_tag: "n1000_v4",
                },
            }, () => {
                if (this.state.step === 3) {
                    this.loadSoftAspectSuggestions(true);
                }
                this.restoreSavedWorkflow();
            });
        } catch (e) {
            this.setState({ error: e.message });
        }
    };

    // After refresh, reopen later steps from artifacts that still match the
    // current Core pool. Stale runs stay locked; Step 2 is not re-run.
    restoreSavedWorkflow = async () => {
        const ds = this.state.datasetId;
        const gen = (this._restoreGen = (this._restoreGen || 0) + 1);
        let saved;
        try {
            saved = await fetchCore4Report(ds);
        } catch (e) {
            return;
        }
        if (gen !== this._restoreGen || this.state.datasetId !== ds) return;
        const version = (saved && saved.data_version) || {};
        if (version.pool_stale || !saved.report) return;
        this.setState({
            core4Report: saved.report,
            core4Config: saved.core4_config || null,
        });
        let textData;
        try {
            textData = await fetchRuns(ds, { runType: "text_generation" });
        } catch (e) {
            return;
        }
        if (gen !== this._restoreGen || this.state.datasetId !== ds) return;
        const textRuns = (textData && textData.runs) || [];
        const validText = textRuns.filter((r) => r.status === "completed");
        if (!validText.length) return;
        let deidData;
        try {
            deidData = await fetchRuns(ds, { runType: "deid_shuffle" });
        } catch (e) {
            deidData = { runs: [] };
        }
        if (gen !== this._restoreGen || this.state.datasetId !== ds) return;
        const deidRuns = (deidData && deidData.runs) || [];
        const deidRun = deidRuns.find(
            (r) =>
                r.status === "completed" &&
                validText.some((t) => t.run_id === r.text_run_id)
        );
        const textRun = deidRun
            ? validText.find((t) => t.run_id === deidRun.text_run_id)
            : validText[0];
        this.setState(
            {
                textRuns,
                selectedTextRunId: textRun.run_id,
                deidRuns,
                selectedDeidRunId: deidRun ? deidRun.run_id : this.state.selectedDeidRunId,
            },
            () => {
                this.loadTextPreview(textRun.run_id);
                if (deidRun) this.syncMatchFormFromSelectedDeid(deidRun.run_id, deidRuns);
            }
        );
    };

    loadSoftAspectSuggestions = async (force = false) => {
        const datasetId = this.state.datasetId;
        if (!datasetId) return;
        if (this.state.softAspectsBusy && !force) return;
        if (
            !force &&
            this.state.softAspectsSource === "llm" &&
            (this.state.softAspectCatalog || []).length &&
            this._softAspectsForDataset === datasetId
        ) {
            return;
        }
        this.setState({ softAspectsBusy: true, softAspectsError: null });
        try {
            const data = await suggestSoftAspects(datasetId, []);
            const catalog = (data && data.soft_aspects) || [];
            const scenario = (data && data.scenario) || "";
            const unavailable = !!(data && data.llm_unavailable);
            const details = {};
            ((data && data.aspect_details) || []).forEach((d) => {
                if (d && d.name) {
                    details[d.name] = {
                        description: d.description || "",
                        rationale: d.rationale || "",
                    };
                }
            });
            const byDesc = (data && data.description_by_name) || {};
            Object.keys(byDesc).forEach((k) => {
                details[k] = {
                    ...(details[k] || {}),
                    description: byDesc[k] || (details[k] && details[k].description) || "",
                };
            });
            let nextCatalog = catalog.slice();
            let source = "llm";
            if (!nextCatalog.length || unavailable) {
                // Last-resort domain-neutral fallback — never car-only presets from profile.
                nextCatalog = DEFAULT_ASPECTS.slice();
                source = "fallback";
            }
            const keepUser = this.state.softAspectsSource === "user";
            const selected = keepUser
                ? this.state.textForm.softAspects || []
                : nextCatalog.slice(0, Math.min(5, nextCatalog.length));
            this._softAspectsForDataset = datasetId;
            this.setState({
                softAspectsBusy: false,
                softAspectCatalog: nextCatalog,
                softAspectDetails: details,
                softAspectScenario: scenario,
                softAspectsSource: keepUser ? "user" : source,
                softAspectsError: unavailable
                    ? (data && data.error) || "LLM unavailable — using generic soft clues."
                    : null,
                aspectProfiles: [],
                profileHash: "",
                textForm: {
                    ...this.state.textForm,
                    softAspects: selected,
                },
            });
        } catch (e) {
            const fallback = DEFAULT_ASPECTS.slice();
            this._softAspectsForDataset = datasetId;
            this.setState({
                softAspectsBusy: false,
                softAspectCatalog: fallback,
                softAspectDetails: {},
                softAspectScenario: "",
                softAspectsSource:
                    this.state.softAspectsSource === "user" ? "user" : "fallback",
                softAspectsError: String(e && e.message ? e.message : e),
                aspectProfiles: [],
                profileHash: "",
                textForm: {
                    ...this.state.textForm,
                    softAspects:
                        this.state.softAspectsSource === "user"
                            ? this.state.textForm.softAspects
                            : fallback.slice(0, 5),
                },
            });
        }
    };

    loadTextGenEstimate = async () => {
        const datasetId = this.state.datasetId;
        if (!datasetId) return;
        const f = this.state.textForm || {};
        const seq = (this._estimateSeq = (this._estimateSeq || 0) + 1);
        try {
            const data = await fetchTextGenerationEstimate(datasetId, {
                coverage: f.coverage,
                softPerText: f.softPerText,
                hardDensity: f.hardDensity,
                nFocus: (f.softAspects || []).length || undefined,
            });
            if (seq !== this._estimateSeq) return;
            this.setState({ textGenEstimate: data && data.ok ? data : null });
        } catch (e) {
            if (seq !== this._estimateSeq) return;
            this.setState({ textGenEstimate: null });
        }
    };

    formatEstimateDuration(seconds) {
        const s = Number(seconds);
        if (!Number.isFinite(s) || s <= 0) return "—";
        if (s < 60) return "<1 min";
        const totalMin = Math.round(s / 60);
        if (totalMin < 60) return `~${totalMin} min`;
        const h = Math.floor(totalMin / 60);
        const m = totalMin % 60;
        return m ? `~${h} h ${m} min` : `~${h} h`;
    }

    ensureAspectProfiles = async () => {
        const datasetId = this.state.datasetId;
        const focus = (this.state.textForm && this.state.textForm.softAspects) || [];
        if (!datasetId || focus.length < 1) {
            return { profiles: [], profile_hash: "" };
        }
        const details = this.state.softAspectDetails || {};
        const descriptions = {};
        focus.forEach((name) => {
            const d = details[name];
            if (d && d.description) descriptions[name] = d.description;
        });
        this.setState({ profileBusy: true });
        try {
            const data = await profileSoftAspects(datasetId, focus, descriptions);
            const profiles = (data && data.profiles) || [];
            const profileHash = (data && data.profile_hash) || "";
            // Keep descriptions from confirmed profiles as authoritative.
            const nextDetails = { ...details };
            profiles.forEach((p) => {
                if (p && p.name) {
                    nextDetails[p.name] = {
                        ...(nextDetails[p.name] || {}),
                        description: p.description || "",
                    };
                }
            });
            this.setState({
                profileBusy: false,
                aspectProfiles: profiles,
                profileHash,
                softAspectDetails: nextDetails,
            });
            return { profiles, profile_hash: profileHash };
        } catch (e) {
            // Offline / LLM fail: synthetic stubs so generation still gets names.
            const profiles = focus.map((name) => ({
                name,
                description:
                    (details[name] && details[name].description) ||
                    String(name).replace(/_/g, " "),
                evidence_fields: [],
                evidence_level: "none",
                generation_mode: "synthetic",
                generation_instruction: `Generate a reproducible synthetic evaluation of ${name}; not a measured fact.`,
                warning: "Fallback profile — synthetic only.",
            }));
            this.setState({
                profileBusy: false,
                aspectProfiles: profiles,
                profileHash: "",
                softAspectsError: String(e && e.message ? e.message : e),
            });
            return { profiles, profile_hash: "" };
        }
    };

    loadRaw = async () => {
        this.setState({ busy: true, error: null });
        try {
            const data = await fetchRawOverview(this.state.datasetId);
            this.setState({ rawOverview: data.overview, busy: false });
        } catch (e) {
            this.setState({ error: e.message, busy: false });
        }
    };

    loadAttributeAnalysis = async () => {
        this.setState({ busy: true, error: null, attributeAnalysis: null });
        try {
            const data = await fetchAttributeAnalysis(this.state.datasetId);
            const analysis = data.analysis || {};
            const attrs = analysis.attributes || [];
            const directions = { ...this.state.directions };
            const directionSources = { ...this.state.directionSources };
            attrs.forEach((a) => {
                if (!a.core4_eligible) return;
                // Always refresh LLM defaults from the latest analysis text/directions
                // when the user has not explicitly confirmed a direction yet.
                if (
                    a.core4_eligible
                    && a.direction_locked
                ) {
                    directions[a.name] = "higher_is_better";
                    directionSources[a.name] = "encoded_higher";
                } else if (
                    !directions[a.name] ||
                    directionSources[a.name] === "llm_default"
                ) {
                    directions[a.name] = a.llm_default_direction;
                    directionSources[a.name] = "llm_default";
                }
            });
            const profile = this.state.profile || {};
            const fromAnalysis = analysis.recommended_core4;
            const recommended =
                fromAnalysis && fromAnalysis.length
                    ? fromAnalysis
                    : profile.source_type === "user_upload"
                      ? []
                      : profile.core_attributes_default || ["year", "price", "mileage", "tax"];
            const eligible = new Set(attrs.filter((a) => a.core4_eligible).map((a) => a.name));
            const current = this.state.selectedCore4 || [];
            const currentOk =
                current.length === 4 && current.every((name) => eligible.has(name));
            const selectedCore4 =
                profile.source_type === "user_upload"
                    ? currentOk
                        ? current
                        : recommended
                    : current.length === 4
                      ? current
                      : recommended;
            this.setState({
                attributeAnalysis: analysis,
                directions,
                directionSources,
                selectedCore4,
                busy: false,
            });
        } catch (e) {
            this.setState({ error: e.message, busy: false });
        }
    };

    onDirectionChange = async (attrName, direction) => {
        const directions = { ...this.state.directions, [attrName]: direction };
        const directionSources = {
            ...this.state.directionSources,
            [attrName]: "user_confirmed",
        };
        let selectedCore4 = this.state.selectedCore4.slice();
        if (direction === "uncertain") {
            selectedCore4 = selectedCore4.filter((x) => x !== attrName);
        }
        this.setState({ directions, directionSources, selectedCore4 });
        try {
            const data = await fetchDirectionHint(
                this.state.datasetId,
                attrName,
                direction
            );
            this.setState({
                directionHints: {
                    ...this.state.directionHints,
                    [attrName]: data.hint || null,
                },
            });
        } catch (e) {
            /* ignore hint failures */
        }
    };

    toggleCore4 = (attrName, eligible, direction) => {
        if (!eligible) return;
        if (direction !== "higher_is_better" && direction !== "lower_is_better") {
            this.setState({
                error: `${attrName} has no confirmed preference direction. Please choose higher-is-better or lower-is-better before selecting it as core.`,
            });
            return;
        }
        let selected = this.state.selectedCore4.slice();
        if (selected.includes(attrName)) {
            selected = selected.filter((x) => x !== attrName);
        } else {
            if (selected.length >= 4) {
                this.setState({
                    error: "Please select exactly 4 monotonic numeric attributes as core attributes.",
                });
                return;
            }
            selected = selected.concat([attrName]);
        }
        this.setState({ selectedCore4: selected, error: null });
    };

    directionOf = (attr) => {
        if (!attr) return "uncertain";
        if (attr.direction_locked) return "higher_is_better";
        const { directions } = this.state;
        return directions[attr.name] || attr.llm_default_direction;
    };

    unconfirmedDirectionNames = () => {
        const attrs =
            (this.state.attributeAnalysis && this.state.attributeAnalysis.attributes) || [];
        return attrs
            .filter((a) => a.core4_eligible)
            .filter((a) => {
                const d = this.directionOf(a);
                return d !== "higher_is_better" && d !== "lower_is_better";
            })
            .map((a) => a.name);
    };

    core4Ready = () => {
        const { selectedCore4 } = this.state;
        if (!selectedCore4 || selectedCore4.length !== 4) return false;
        const attrs =
            (this.state.attributeAnalysis && this.state.attributeAnalysis.attributes) || [];
        const byName = {};
        attrs.forEach((a) => {
            byName[a.name] = a;
        });
        const fourOk = selectedCore4.every((n) => {
            const d = this.directionOf(byName[n] || { name: n });
            return d === "higher_is_better" || d === "lower_is_better";
        });
        return fourOk && this.unconfirmedDirectionNames().length === 0;
    };

    startCoreCleaning = async () => {
        const blockers = (this.state.profile && this.state.profile.readiness_blockers) || [];
        if (this.state.profile && this.state.profile.core4_readiness === "not_ready") {
            this.setState({
                error:
                    blockers.map((b) => b.message).filter(Boolean).join(" ") ||
                    "Core is not ready for this dataset. Four monotonic numeric columns are required.",
            });
            return;
        }
        if (!this.core4Ready()) {
            this.setState({
                error: "Please select exactly 4 monotonic numeric attributes with confirmed directions.",
            });
            return;
        }
        const { selectedCore4, attributeAnalysis, directionSources } = this.state;
        const preference_directions = {};
        const direction_source = {};
        const attrs = (attributeAnalysis && attributeAnalysis.attributes) || [];
        attrs.filter((attr) => attr.core4_eligible).forEach((attr) => {
            const name = attr.name;
            preference_directions[name] = this.directionOf(attr);
            direction_source[name] = attr.direction_locked
                ? "encoded_higher"
                : directionSources[name] || "llm_default";
        });
        this.setState({ busy: true, error: null });
        try {
            const data = await applyCore4(this.state.datasetId, {
                selected_core_attributes: selectedCore4,
                preference_directions,
                direction_source,
            });
                this.setState({
                    busy: false,
                    error: null,
                    core4Report: data.report,
                    core4Config: data.core4_config,
                });
        } catch (e) {
            this.setState({ busy: false, error: e.message });
        }
    };

    loadEnhanced = async () => {
        this.setState({ busy: true, error: null });
        try {
            const matchId = this.state.selectedMatchingRunId;
            const poolsData = await fetchEnhancedPools().catch(() => ({ pools: [] }));
            const pools = (poolsData && poolsData.pools) || [];
            const data = await fetchEnhancedOverview(this.state.datasetId, {
                matchingRunId: matchId || undefined,
            });
            if (!this.state.rawOverview) {
                this.loadRaw();
            }
            const overview = data && data.overview;
            this.setState({
                pools,
                enhancedOverview: overview || null,
                enhancedNeedsBuild: !!(data && data.needs_build),
                selectedEnhancedRunId:
                    (data && data.enhanced_run_id) ||
                    (overview && overview.enhanced_run_id) ||
                    null,
                stageSummary:
                    (overview && overview.stage_summary) || this.state.stageSummary,
                core4Report:
                    (overview && overview.core_cleaning_report) ||
                    this.state.core4Report,
                core4Config:
                    (overview && overview.core4_config) || this.state.core4Config,
                busy: false,
            });
        } catch (e) {
            this.setState({ error: e.message, busy: false });
        }
    };

    beginShuffle = () => {
        if (this.shuffleTimer) clearTimeout(this.shuffleTimer);
        this.setState((s) => ({
            shuffleDone: false,
            shuffleRunning: true,
            shuffleKey: s.shuffleKey + 1,
        }));
    };

    endShuffleAnim = () => {
        if (this.shuffleTimer) clearTimeout(this.shuffleTimer);
        this.setState({ shuffleRunning: false });
    };

    setStep = (step) => {
        const next = Math.min(6, Math.max(1, step));
        // Block advancing past core cleaning until report exists
        if (next > 2 && !this.state.core4Report) {
            this.setState({
                error: "Complete Step 2 (Start Core Cleaning) before continuing.",
            });
            return;
        }
        // Only re-check text-run gate when leaving Step 3 (or earlier).
        // On Step 4/5 the selection may already be valid; don't block Step 6.
        if (next > 3 && this.state.step <= 3) {
            const id = this.state.selectedTextRunId;
            const run = (this.state.textRuns || []).find((r) => r.run_id === id);
            const ok = (run && run.status === "completed") || this.state.textReady;
            if (!ok) {
                this.setState({
                    error: "Select a completed text run in Step 3 before continuing.",
                });
                return;
            }
        }
        // Temporarily allow advancing past Step 4 without shuffleDone
        // if (this.state.step === 4 && next > 4 && !this.state.shuffleDone) {
        //     return;
        // }
        this.setState({ step: next }, () => {
            if (next === 1 && !this.state.rawOverview) this.loadRaw();
            if (next === 2 && !this.state.attributeAnalysis) this.loadAttributeAnalysis();
            if (next === 3) {
                if (!this.state.core4Report) {
                    this.setState({
                        error: "Complete Step 2 (Start Core Cleaning) before text generation.",
                    });
                }
                this.loadTextRuns();
                this.loadTextPreview();
            }
            if (next === 4) {
                if (!this.state.rawOverview) this.loadRaw();
                this.loadTextRuns();
                this.loadTextPreview();
                this.loadDeidRuns();
                this.loadDeidReport();
            }
            if (next === 5) {
                // Enter Step 5: sync n/seed; resume in-flight match if any.
                // Idle: do NOT auto-open report — user picks a matching run and clicks View.
                this.setState({
                    matchingQuality: null,
                    matchingQualityReady: false,
                    matchingQualityReportAt: null,
                });
                this.loadDeidRuns().then(() => {
                    this.syncMatchFormFromSelectedDeid();
                });
                this.loadMatchingRuns({ preferNewest: true, loadQuality: false }).then(() =>
                    this.resumeActiveMatchingIfAny()
                );
                this.loadMatchingProfile();
            }
            if (next === 6) {
                this.loadMatchingRuns().then(() => this.loadEnhanced());
            }
        });
    };

    prevStep = () => this.setStep(this.state.step - 1);
    nextStep = () => this.setStep(this.state.step + 1);

    canGoNext = () => {
        if (this.state.step === 2 && !this.state.core4Report) return false;
        if (this.state.step === 3) {
            const id = this.state.selectedTextRunId;
            const run = (this.state.textRuns || []).find((r) => r.run_id === id);
            return !!(run && run.status === "completed");
        }
        // Temporarily allow Next on Step 4 without shuffleDone
        // if (this.state.step === 4 && !this.state.shuffleDone) return false;
        return this.state.step < 6;
    };

    loadTextRuns = async (opts = {}) => {
        const selectLatest = !!opts.selectLatest;
        const closePanel = !!opts.closePanel;
        const openPanel = !!opts.openPanel;
        try {
            const data = await fetchRuns(this.state.datasetId, {
                runType: "text_generation",
            });
            const runs = (data && data.runs) || [];
            let selected = this.state.selectedTextRunId;
            if (selectLatest || !selected) {
                const completed = runs.find((r) => r.status === "completed");
                selected = completed ? completed.run_id : selected || null;
            }
            // Keep selection only if it still exists in the list.
            if (
                selected &&
                !runs.some((r) => r.run_id === selected)
            ) {
                const completed = runs.find((r) => r.status === "completed");
                selected = completed ? completed.run_id : null;
            }
            const panelPatch = {};
            if (closePanel) panelPatch.textRunsOpen = false;
            else if (openPanel) panelPatch.textRunsOpen = true;
            this.setState(
                {
                    textRuns: runs,
                    selectedTextRunId: selected,
                    ...panelPatch,
                },
                () => {
                    if (selected) this.loadTextPreview(selected);
                    else this.setState({ textPreview: null, textReady: false });
                }
            );
            return { runs, selected };
        } catch (e) {
            this.setState({ textRuns: [] });
            return { runs: [], selected: null };
        }
    };

    loadDeidRuns = async () => {
        try {
            const data = await fetchRuns(this.state.datasetId, {
                runType: "deid_shuffle",
            });
            const runs = (data && data.runs) || [];
            let selected = this.state.selectedDeidRunId;
            if (!selected) {
                const completed = runs.find((r) => r.status === "completed");
                selected = completed ? completed.run_id : null;
            }
            await new Promise((resolve) => {
                this.setState({ deidRuns: runs, selectedDeidRunId: selected }, resolve);
            });
            return selected;
        } catch (e) {
            this.setState({ deidRuns: [] });
            return null;
        }
    };

    /** Batch size / seed must match the selected De-ID & Shuffle run. */
    syncMatchFormFromSelectedDeid = (runId, runs) => {
        const list = runs || this.state.deidRuns || [];
        const id = runId || this.state.selectedDeidRunId;
        const run = list.find((r) => r.run_id === id);
        if (!run) return;
        const batchSize =
            (run.params && run.params.batch_size) ||
            run.batch_size ||
            this.state.matchForm.batch_size;
        const seed =
            (run.params && run.params.seed) != null
                ? run.params.seed
                : run.seed != null
                  ? run.seed
                  : this.state.matchForm.seed;
        this.setState({
            matchForm: {
                ...this.state.matchForm,
                batch_size: Number(batchSize) || this.state.matchForm.batch_size,
                seed: Number(seed) || this.state.matchForm.seed,
            },
        });
    };

    selectDeidRunForMatching = (runId) => {
        this.setState({ selectedDeidRunId: runId }, () =>
            this.syncMatchFormFromSelectedDeid(runId)
        );
    };

    loadMatchingRuns = async ({ preferNewest, loadQuality } = {}) => {
        const shouldLoadQuality = loadQuality === true;
        try {
            const data = await fetchRuns(this.state.datasetId, {
                runType: "entity_matching",
            });
            const runs = (data && data.runs) || [];
            let selected = this.state.selectedMatchingRunId;
            const stillValid =
                selected && runs.some((r) => r.run_id === selected);
            if (preferNewest || !stillValid) {
                const completed = runs.find((r) => r.status === "completed");
                selected = completed ? completed.run_id : null;
            }
            this.setState({ matchingRuns: runs, selectedMatchingRunId: selected }, () => {
                if (shouldLoadQuality && selected) {
                    this.loadMatchingQuality(selected);
                }
            });
            return selected;
        } catch (e) {
            this.setState({ matchingRuns: [] });
            return null;
        }
    };

    loadMatchingQuality = async (runId, { reportAt } = {}) => {
        const rid = runId || this.state.selectedMatchingRunId;
        if (!rid) {
            this.setState({
                matchingQuality: null,
                matchingQualityReady: false,
                matchingQualityReportAt: null,
            });
            return;
        }
        try {
            const data = await fetchMatchingQuality(this.state.datasetId, rid);
            const at =
                reportAt ||
                this.matchingRunReportTime(rid) ||
                this.state.matchingQualityReportAt;
            this.setState({
                matchingQuality: data,
                matchingQualityReady: true,
                matchingQualityReportAt: at,
                selectedMatchingRunId: rid,
            });
        } catch (e) {
            this.setState({
                matchingQuality: null,
                matchingQualityReady: false,
                matchingQualityReportAt: null,
            });
        }
    };

    matchingRunReportTime = (runId) => {
        const run = (this.state.matchingRuns || []).find((r) => r.run_id === runId);
        if (!run) return null;
        return (
            run.updated_at ||
            run.completed_at ||
            run.created_at ||
            null
        );
    };

    /** User clicks View on a matching run row → load that report. */
    viewMatchingQuality = async (runId) => {
        if (!runId || this.state.matchAnimVisible) return;
        const run = (this.state.matchingRuns || []).find((r) => r.run_id === runId);
        if (run && !["completed", "stale"].includes(run.status)) {
            this.setState({
                error: "Only completed matching runs have a quality report.",
            });
            return;
        }
        this.setState({
            selectedMatchingRunId: runId,
            busy: true,
            error: null,
        });
        try {
            await this.loadMatchingQuality(runId, {
                reportAt: this.matchingRunReportTime(runId),
            });
        } finally {
            this.setState({ busy: false });
        }
    };

    matchingRunsSummaryText = () => {
        const runs = this.state.matchingRuns || [];
        if (!runs.length) {
            return "No entity-matching runs yet. A quality report is created after Matching completes.";
        }
        const completed = runs.filter((r) => r.status === "completed");
        const latest =
            completed[0] ||
            runs.find((r) => r.run_id === this.state.selectedMatchingRunId) ||
            runs[0];
        const when =
            latest &&
            (latest.updated_at || latest.completed_at || latest.created_at);
        const whenText = when
            ? this.formatRunTime(when, { withSeconds: true })
            : "—";
        const st = (latest && latest.status) || "—";
        return `There are ${runs.length} matching run(s). Latest: ${whenText}, ${st}. Select a version and click View for the detailed report.`;
    };

    selectTextRun = (runId) => {
        const run = (this.state.textRuns || []).find((r) => r.run_id === runId);
        if (!run || !["completed", "stale"].includes(run.status)) return;
        // Stale runs open for history only; they cannot feed Step 4.
        this.setState(
            { selectedTextRunId: runId, textReady: run.status === "completed" },
            () => this.loadTextPreview(runId)
        );
    };

    normAspect = (a) => {
        const k = String(a || "")
            .trim()
            .toLowerCase()
            .replace(/\s+/g, "_");
        return ASPECT_ALIAS[k] || k;
    };

    sortedFocusKey = (list) =>
        (list || [])
            .map(this.normAspect)
            .filter(Boolean)
            .sort()
            .join(",");

    buildTextGenParams = (profileOverride = null) => {
        const f = this.state.textForm;
        const focus = f.softAspects || [];
        const profiles =
            (profileOverride && profileOverride.profiles) ||
            this.state.aspectProfiles ||
            [];
        const profileHash =
            (profileOverride && profileOverride.profile_hash) ||
            this.state.profileHash ||
            "";
        return {
            coverage: Number(f.coverage),
            seed: Number(f.seed),
            hard_density: f.hardDensity,
            soft_aspects: focus,
            focus_soft_clues: focus,
            soft_per_text: f.softPerText,
            focus_ratio: Number(f.focusRatio != null ? f.focusRatio : 0.8),
            executor: "llm",
            version: "v4",
            extract_attributes: true,
            aspect_profiles: profiles,
            soft_aspect_profiles: profiles,
            profile_hash: profileHash,
        };
    };

    findMatchingTextRuns = () => {
        const p = this.buildTextGenParams();
        const focusKey = this.sortedFocusKey(p.focus_soft_clues);
        const wantHash = String(p.profile_hash || "");
        return (this.state.textRuns || []).filter((r) => {
            if (r.status === "archived") return false;
            const rf = this.sortedFocusKey(r.focus_soft_clues || r.selected_soft_clues);
            const rr =
                r.focus_ratio != null ? Number(r.focus_ratio) : null;
            const pr = Number(p.focus_ratio);
            const rHash = String(r.profile_hash || "");
            // If either side has a profile hash, they must match (content version).
            const hashOk = !wantHash || !rHash || wantHash === rHash;
            return (
                Number(r.coverage) === Number(p.coverage) &&
                Number(r.seed) === Number(p.seed) &&
                String(r.hard_density || "") === String(p.hard_density || "") &&
                String(r.soft_clues_per_text || "") === String(p.soft_per_text || "") &&
                rf === focusKey &&
                (rr == null || Math.abs(rr - pr) < 1e-6) &&
                hashOk
            );
        });
    };

    startTextTask = async () => {
        const f = this.state.textForm;
        const focus = f.softAspects || [];
        if (focus.length < 4) {
            this.setState({
                error: "Please select at least 4 focus soft clues to keep generated descriptions diverse.",
            });
            return;
        }
        if (focus.length > 8) {
            this.setState({
                error: "Please select at most 8 focus soft clues.",
            });
            return;
        }
        await this.loadTextRuns();
        const matches = this.findMatchingTextRuns();
        const running = matches.find((r) => r.status === "running");
        if (running) {
            this.setState({
                error: `Text generation ${running.run_id} is already running. Use Stop, or wait for it to finish.`,
            });
            return;
        }
        const completed = matches.find((r) => r.status === "completed");
        const resumable = matches.find((r) => this.isResumableTextStatus(r.status));
        if (completed || resumable) {
            this.setState({
                dupDialog: {
                    mode: completed ? "completed" : "partial",
                    run: completed || resumable,
                    choice: completed ? "use" : "resume",
                },
                error: null,
            });
            return;
        }
        this.launchTextTask();
    };

    confirmDupDialog = async () => {
        const d = this.state.dupDialog;
        if (!d) return;
        const choice = d.choice;
        const run = d.run;
        this.setState({ dupDialog: null });
        if (choice === "use" && run) {
            this.selectTextRun(run.run_id);
            return;
        }
        if (choice === "resume" && run) {
            this.launchTextTask({ resumeRunId: run.run_id });
            return;
        }
        if (choice === "overwrite" && run) {
            try {
                await deleteRun(run.run_id, {
                    datasetId: this.state.datasetId,
                    runType: "text_generation",
                    force: true,
                });
            } catch (e) {
                this.setState({ error: e.message });
                return;
            }
            this.launchTextTask();
            return;
        }
        // create new
        this.launchTextTask();
    };

    sanitizeTaskMessage = (msg) => {
        const raw = String(msg || "");
        if (!raw) return "";
        const low = raw.toLowerCase();
        if (
            low.includes("python.exe") ||
            (low.includes(".py") && raw.includes(" --")) ||
            (raw.length > 160 && (raw.includes("--out") || raw.includes("--coverage")))
        ) {
            return "";
        }
        return raw;
    };

    bumpTextGenPollGen = () => {
        this._textGenPollGen = (this._textGenPollGen || 0) + 1;
        return this._textGenPollGen;
    };

    updateTextGenProgressFromTask = (task) => {
        if (!task) return;
        const prog = task.progress || {};
        const current = Number(prog.current) || 0;
        const total = Number(prog.total) || 0;
        const startedAt = task.started_at
            ? Date.parse(task.started_at)
            : null;
        let etaMinutes = null;
        if (total > 0 && current > 0 && startedAt && Number.isFinite(startedAt)) {
            const elapsedMs = Math.max(Date.now() - startedAt, 1);
            const remain = Math.max(total - current, 0);
            etaMinutes = (elapsedMs / current) * remain / 60000;
        }
        // Prefer backend message ETA if present
        const msg = this.sanitizeTaskMessage(task.message || "");
        const mEta = /(?:预计还需约|ETA\s*~?)\s*(\d+)\s*(?:分钟|min)/.exec(msg);
        if (mEta) etaMinutes = Number(mEta[1]);
        else if (/(?:即将完成|Finishing soon)/.test(msg)) etaMinutes = 0;
        this.setState({
            textGenProgress: {
                current,
                total,
                etaMinutes,
                message: msg,
                status: task.status,
                stage: prog.stage || "",
            },
        });
    };

    stopTextTask = async () => {
        const taskId = this.state.lastTaskId;
        const running =
            this.state.busy ||
            (this.state.textGenProgress &&
                ["running", "pending"].includes(this.state.textGenProgress.status));
        if (!taskId || !running) return;
        if (
            !window.confirm(
                "Stop the current text generation? The task will be marked cancelled."
            )
        ) {
            return;
        }
        this.bumpTextGenPollGen();
        this.setState({ busy: true, error: null });
        try {
            await cancelTask(taskId);
        } catch (e) {
            console.warn(e);
            this.setState({ error: e.message });
        }
        this.setState({
            busy: false,
            textGenProgress: {
                ...(this.state.textGenProgress || {}),
                status: "cancelled",
                message: "Stopped",
                etaMinutes: null,
            },
        });
        await this.loadTextRuns();
    };

    launchTextTask = async (opts = {}) => {
        const gen = this.bumpTextGenPollGen();
        const resumeRunId = opts.resumeRunId || null;
        this.setState({
            busy: true,
            error: null,
            textRunsOpen: true,
            textGenProgress: {
                current: 0,
                total: 0,
                etaMinutes: null,
                message: resumeRunId
                    ? `Resuming ${resumeRunId}…`
                    : "Profiling soft aspects…",
                status: "running",
            },
        });
        try {
            const profilePack = await this.ensureAspectProfiles();
            if (gen !== this._textGenPollGen) return;
            this.setState({
                textGenProgress: {
                    ...(this.state.textGenProgress || {}),
                    message: resumeRunId ? `Resuming ${resumeRunId}…` : "Starting…",
                },
            });
            const params = this.buildTextGenParams(profilePack);
            if (resumeRunId) params.resume_run_id = resumeRunId;
            const res = await createTask(
                "text_generation_and_extraction",
                params,
                this.state.datasetId
            );
            if (gen !== this._textGenPollGen) return;
            const taskId = res.task && res.task.task_id;
            this.setState({
                lastTaskId: taskId,
                textReady: false,
            });
            let completedOk = false;
            if (taskId) {
                // LLM text gen on ~70% of pool can take a long time.
                try {
                    await this.waitForTask(
                        taskId,
                        6 * 60 * 60 * 1000,
                        (task) => {
                            if (gen !== this._textGenPollGen) return;
                            this.updateTextGenProgressFromTask(task);
                        }
                    );
                    if (gen !== this._textGenPollGen) return;
                    completedOk = true;
                    this.setState((s) => ({
                        textGenProgress: {
                            ...(s.textGenProgress || {}),
                            status: "completed",
                            message: "Generation & extraction completed",
                            etaMinutes: 0,
                        },
                    }));
                } catch (waitErr) {
                    if (gen !== this._textGenPollGen) return;
                    const cancelled = /cancelled/i.test(
                        String((waitErr && waitErr.message) || "")
                    );
                    this.setState((s) => ({
                        textGenProgress: {
                            ...(s.textGenProgress || {}),
                            status: cancelled ? "cancelled" : "failed",
                            message: cancelled
                                ? "Stopped"
                                : (waitErr && waitErr.message) ||
                                  "Task failed — see Tasks panel",
                        },
                        error: cancelled
                            ? null
                            : (waitErr && waitErr.message) || String(waitErr),
                    }));
                }
            }
            if (gen !== this._textGenPollGen) return;
            // New version ready: pick latest completed in E, collapse E, load B–D.
            await this.loadTextRuns({
                selectLatest: true,
                closePanel: completedOk,
                openPanel: !completedOk,
            });
            this.setState({ busy: false });
        } catch (e) {
            if (gen !== this._textGenPollGen) return;
            this.setState({
                busy: false,
                error: e.message,
                textGenProgress: {
                    current: 0,
                    total: 0,
                    etaMinutes: null,
                    message: e.message,
                    status: "failed",
                },
            });
        }
    };

    loadTextPreview = async (runId) => {
        try {
            const rid = runId || this.state.selectedTextRunId;
            const data = await fetchTextGenerationPreview(this.state.datasetId, rid);
            const ready = !!(data && data.ready_for_deid);
            this.setState(
                {
                    textPreview: data,
                    textReady: ready,
                    selectedTextRunId: data.text_run_id || rid || this.state.selectedTextRunId,
                    error: null,
                },
                () => requestAnimationFrame(() => this.syncStep3BoxHeight())
            );
        } catch (e) {
            this.setState({ textReady: false, textPreview: null });
        }
    };

    startDeidTask = async () => {
        const textRunId = this.state.selectedTextRunId;
        const textRun = (this.state.textRuns || []).find((r) => r.run_id === textRunId);
        if (!textRun || textRun.status !== "completed") {
            this.setState({
                error: "Select a completed text run before De-ID & Shuffle.",
            });
            return;
        }
        const f = this.state.deidForm;
        const n = Number(f.batch_size);
        if (n > 1500) {
            this.setState({ error: "batch_size max is 1500" });
            return;
        }
        this.setState({ busy: true, error: null, shuffleDone: false });
        this.beginShuffle();
        try {
            const res = await createTask(
                "deid_shuffle",
                {
                    batch_size: n,
                    seed: Number(f.seed),
                    text_run_id: textRunId,
                },
                this.state.datasetId
            );
            this.setState({
                lastTaskId: res.task && res.task.task_id,
                matchForm: {
                    ...this.state.matchForm,
                    batch_size: n,
                    seed: Number(f.seed),
                },
                enrichForm: {
                    ...this.state.enrichForm,
                    pilot_dir: `gleam_closed/ukaudi_n${n}_s${f.seed}_v4`,
                    out_tag: `n${n}_v4`,
                },
            });
            setTimeout(() => {
                this.loadDeidRuns();
                this.loadDeidReport().then(() => {
                    // Stay on substep 4; stop cards at home; user clicks Next for Report.
                    this.endShuffleAnim();
                    this.setState((s) => ({
                        step4Done: { ...s.step4Done, 4: true },
                        shuffleDone: true,
                        busy: false,
                    }));
                });
            }, 2500);
        } catch (e) {
            this.endShuffleAnim();
            this.setState({ busy: false, error: e.message, shuffleRunning: false });
        }
    };

    goStep4Report = () => {
        if (!this.state.shuffleDone || this.state.busy) return;
        this.setState((s) => ({
            step4Sub: 5,
            step4Done: { ...s.step4Done, 4: true, 5: true },
        }));
    };

    loadDeidReport = async (runId) => {
        try {
            const rid = runId || this.state.selectedDeidRunId;
            const data = await fetchDeidReport(this.state.datasetId, rid);
            this.setState((s) => ({
                deidReport: data.report || null,
                selectedDeidRunId:
                    data.deid_shuffle_run_id || rid || s.selectedDeidRunId,
                // Do not auto-unlock strip UI on mere report fetch; Run De-ID sets shuffleDone.
                shuffleDone: s.step4Done && s.step4Done[4] ? true : s.shuffleDone,
            }));
        } catch (e) {
            /* not ready yet */
        }
    };

    loadMatchingProfile = async () => {
        try {
            const res = await fetchMatchingProfile(this.state.datasetId);
            this.setState({ matchingProfile: res.profile || null, matchingProfileError: null });
        } catch (e) {
            this.setState({ matchingProfile: null, matchingProfileError: String(e.message || e) });
        }
    };

    generateMatchingProfile = async (force = false) => {
        const deidRun = (this.state.deidRuns || []).find(
            (r) => r.run_id === this.state.selectedDeidRunId
        );
        const textRunId =
            (deidRun && deidRun.lineage && deidRun.lineage.text_run_id) ||
            this.state.selectedTextRunId ||
            null;
        this.setState({ matchingProfileBusy: true, matchingProfileError: null });
        try {
            const res = await buildMatchingProfile(this.state.datasetId, { textRunId, force });
            this.setState({ matchingProfile: res.profile || null });
        } catch (e) {
            this.setState({ matchingProfileError: String(e.message || e) });
        } finally {
            this.setState({ matchingProfileBusy: false });
        }
    };

    profileHasVehicleFields(profile) {
        const names = new Set(((profile && profile.fields) || []).map((f) => f.name));
        return ["model", "year", "fuelType", "transmission"].every((c) => names.has(c));
    }

    formatConflictRule(c) {
        if (!c || !c.type || c.type === "none") return "context only";
        if (c.type === "exact") return "same value";
        if (c.tolerance != null) return `±${c.tolerance}`;
        if (c.relative_tolerance != null)
            return `±${(Number(c.relative_tolerance) * 100).toFixed(1)}%`;
        return "numeric";
    }

    renderProfileFieldTable(profile) {
        const fields = (profile && profile.fields) || [];
        const pct = (v) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
        return (
            <div className="match-profile-table-wrap">
                <table className="el-attr-table quality-table match-profile-table">
                    <thead>
                        <tr>
                            <th>Field</th>
                            <th>Role</th>
                            <th>Weight</th>
                            <th>Independent</th>
                            <th>Conflict rule</th>
                            <th>Severity</th>
                            <th>Missing</th>
                            <th>Unique</th>
                            <th>Text aliases</th>
                        </tr>
                    </thead>
                    <tbody>
                        {fields.map((f) => (
                            <tr key={f.name} title={f.rationale || undefined}>
                                <td><code>{f.name}</code></td>
                                <td>{f.match_role}</td>
                                <td>{Number(f.weight).toFixed(3)}</td>
                                <td>{f.independence ? "yes" : "no (token-split)"}</td>
                                <td>
                                    {(f.conflict && f.conflict.type) || "none"} ·{" "}
                                    {this.formatConflictRule(f.conflict)}
                                </td>
                                <td>
                                    <span
                                        className={
                                            f.conflict && f.conflict.severity === "hard"
                                                ? "run-status run-status-failed"
                                                : "run-status run-status-pending"
                                        }
                                    >
                                        {(f.conflict && f.conflict.severity) || "—"}
                                    </span>
                                </td>
                                <td>{pct(f.missing_rate)}</td>
                                <td>{pct(f.unique_ratio)}</td>
                                <td className="match-profile-aliases">
                                    {(f.text_aliases || []).join(", ")}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        );
    }

    renderProfileAdjustments(profile) {
        const adj = (profile && profile.validation_adjustments) || [];
        if (!adj.length) return null;
        return (
            <details className="match-profile-adjust">
                <summary>Statistical validation adjustments ({adj.length})</summary>
                <ul>
                    {adj.map((a, i) => (
                        <li key={i}>
                            <code>{a.field}</code> · {a.rule}:{" "}
                            {Array.isArray(a.before) ? a.before.join(", ") : String(a.before)} →{" "}
                            {Array.isArray(a.after) ? a.after.join(", ") : String(a.after)}
                            <span className="prepare-help"> — {a.reason}</span>
                        </li>
                    ))}
                </ul>
            </details>
        );
    }

    renderMatchingProfilePanel() {
        const p = this.state.matchingProfile;
        const open = this.state.matchProfileOpen;
        return (
            <div className="run-select-panel match-profile-panel">
                <button
                    type="button"
                    className="run-select-toggle"
                    onClick={() => this.setState({ matchProfileOpen: !open })}
                >
                    {open ? "▾" : "▸"} Matching Profile
                    {p ? ` · ${p.source === "llm_validated" ? "LLM + statistics" : "statistics only"} · ${p.profile_hash}` : " · not generated"}
                </button>
                {open ? (
                    <div className="match-profile-body">
                        <p className="prepare-help">
                            Decides which fields identify the <em>same</em> entity. It is built from
                            the confirmed schema and Core-pool statistics, and is independent of
                            Core / EA / AA preference weights. GLEAM graph blocking, the LLM
                            matching prompt and the conflict penalties all read this profile.
                        </p>
                        {p ? (
                            <>
                                <div className="match-profile-meta">
                                    <span>Domain: <b>{p.domain}</b></span>
                                    <span>Entity: <b>{p.entity_noun}</b></span>
                                    <span>Source: <b>{p.source}</b>{p.llm_model ? ` (${p.llm_model})` : ""}</span>
                                    <span>Hash: <code>{p.profile_hash}</code></span>
                                </div>
                                {p.llm_error ? (
                                    <p className="prepare-help prepare-warn">
                                        LLM suggestion unavailable, using statistics-only profile: {p.llm_error}
                                    </p>
                                ) : null}
                                <p className="prepare-help">Identity: {p.identity_definition}</p>
                                {this.renderProfileFieldTable(p)}
                                {this.renderProfileAdjustments(p)}
                            </>
                        ) : (
                            <p className="prepare-help">
                                No profile for the current Core pool yet. It is generated automatically
                                when matching starts, or generate it now to review first.
                            </p>
                        )}
                        {this.state.matchingProfileError ? (
                            <p className="prepare-help prepare-warn">{this.state.matchingProfileError}</p>
                        ) : null}
                        <div className="prepare-actions">
                            <button
                                type="button"
                                className="styled-button"
                                disabled={this.state.matchingProfileBusy || this.state.matchAnimVisible}
                                onClick={() => this.generateMatchingProfile(!!p)}
                            >
                                {this.state.matchingProfileBusy
                                    ? "Generating…"
                                    : p
                                      ? "Regenerate profile"
                                      : "Generate profile"}
                            </button>
                        </div>
                    </div>
                ) : null}
            </div>
        );
    }

    renderEffectiveMatchingConfig(q) {
        const mc = (q && q.matching_config) || null;
        if (!mc) return null;
        const b = mc.blocking || {};
        const cm = mc.candidate_metrics || {};
        const gate = mc.candidate_gate || {};
        const p = mc.matching_profile;
        const pct = (v) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
        const methodLabel = {
            gleam_graph: "GLEAM graph (GenRWBlockerNgramSqt)",
            tfidf: "TF-IDF cosine",
            a3_vehicle: "A3 field-aware (vehicle baseline)",
        };
        return (
            <div className="match-config-panel">
                <h6 className="prepare-step2-subtitle">Effective Matching Configuration</h6>
                <div className="match-profile-meta">
                    <span>Blocking: <b>{methodLabel[b.method] || b.method || "—"}</b></span>
                    <span>Candidate k: <b>{b.candidate_k != null ? b.candidate_k : "—"}</b></span>
                    {b.walk_len != null ? <span>walk_len: <b>{b.walk_len}</b></span> : null}
                    <span>LLM top-k: <b>{mc.llm_topk != null ? mc.llm_topk : "—"}</b></span>
                    <span>LLM prompt: <b>{mc.llm_prompt === "schema_profile" ? "from matching profile" : "vehicle baseline"}</b></span>
                    <span>Conflict rules: <b>{mc.conflict_rules === "matching_profile" ? "from matching profile" : "vehicle baseline"}</b></span>
                    {mc.llm_left_limit ? <span>LLM lefts limited to: <b>{mc.llm_left_limit}</b></span> : null}
                    <span>
                        Unmatched backfill:{" "}
                        <b>
                            {mc.min_candidates
                                ? `top-${mc.min_candidates} when no match is accepted`
                                : "off (GLEAM original early stop)"}
                        </b>
                    </span>
                </div>
                {b.text_normalization ? (
                    <p className="prepare-help">Text normalization: {b.text_normalization}</p>
                ) : null}
                {cm && cm.n_matchable != null ? (
                    <table className="el-attr-table quality-table match-recall-table">
                        <thead>
                            <tr>
                                <th>Matchable lefts</th>
                                <th>Gold@1</th>
                                <th>Gold@5</th>
                                <th>Gold@10</th>
                                <th>Gold@20</th>
                                <th>Gold@50</th>
                                <th>MRR</th>
                                <th>Missed</th>
                                <th>Gate (Gold@20 ≥ 80%)</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>{cm.n_matchable}</td>
                                <td>{pct(cm.gold_at_1_rate)}</td>
                                <td>{pct(cm.gold_at_5_rate)}</td>
                                <td>{pct(cm.gold_at_10_rate)}</td>
                                <td>{pct(cm.gold_at_20_rate)}</td>
                                <td>{pct(cm.gold_at_50_rate)}</td>
                                <td>{cm.mrr != null ? Number(cm.mrr).toFixed(3) : "—"}</td>
                                <td>{cm.miss_at_k != null ? cm.miss_at_k : "—"}</td>
                                <td>
                                    <span className={gate.passed ? "run-status run-status-completed" : "run-status run-status-failed"}>
                                        {gate.passed ? "passed" : "not passed"}
                                    </span>
                                </td>
                            </tr>
                        </tbody>
                    </table>
                ) : null}
                <p className="prepare-help">
                    Candidate recall is evaluated against hidden gold only; gold never selects candidates.
                </p>
                {p ? (
                    <details className="match-profile-adjust">
                        <summary>
                            Field weights and conflict rules used by this run · profile {p.profile_hash}
                        </summary>
                        {this.renderProfileFieldTable(p)}
                        {this.renderProfileAdjustments(p)}
                    </details>
                ) : (
                    <p className="prepare-help">
                        Legacy run without a matching profile (vehicle baseline rules).
                    </p>
                )}
            </div>
        );
    }

    startMatchTask = async () => {
        const deidId = this.state.selectedDeidRunId;
        const deidRun = (this.state.deidRuns || []).find((r) => r.run_id === deidId);
        if (!deidRun || deidRun.status !== "completed") {
            this.setState({
                error: "Select a completed De-ID & Shuffle run first.",
            });
            return;
        }
        // Always use n/seed from the selected De-ID run (not editable on Step 5).
        this.syncMatchFormFromSelectedDeid(deidId);
        const batchSize =
            (deidRun.params && deidRun.params.batch_size) ||
            deidRun.batch_size ||
            this.state.matchForm.batch_size;
        const seed =
            (deidRun.params && deidRun.params.seed) != null
                ? deidRun.params.seed
                : deidRun.seed != null
                  ? deidRun.seed
                  : this.state.matchForm.seed;
        const f = this.state.matchForm;
        const n = Number(batchSize);
        if (n > 1500) {
            this.setState({ error: "batch_size max is 1500" });
            return;
        }
        // Preview animation + real async matching task; hide stale quality until done.
        const gen = this.bumpMatchPollGen();
        this.setState((s) => ({
            busy: true,
            error: null,
            matchAnimVisible: true,
            matchAnimPairs: this.buildRandomMatchPairs(),
            matchAnimKey: s.matchAnimKey + 1,
            matchingQuality: null,
            matchingQualityReady: false,
            matchingQualityReportAt: null,
            matchProgress: {
                current: 0,
                total: n,
                stage: "prepare_batch",
                etaSec: null,
                message: "Preparing matching batch…",
            },
            matchForm: {
                ...s.matchForm,
                batch_size: n,
                seed: Number(seed) || s.matchForm.seed,
            },
        }));
        try {
            const res = await createTask(
                "entity_matching",
                {
                    batch_size: n,
                    seed: Number(seed),
                    llm_topk: Number(f.llm_topk),
                    deid_shuffle_run_id: deidId,
                    text_run_id:
                        (deidRun.lineage && deidRun.lineage.text_run_id) ||
                        this.state.selectedTextRunId,
                    run_llm_match: !!f.run_llm_match,
                    blocking_method: f.blocking_method || "gleam_graph",
                    walk_len: Number(f.walk_len) || 5,
                    llm_left_limit: Number(f.llm_left_limit) || 0,
                    min_candidates: Number(f.min_candidates) || 0,
                },
                this.state.datasetId
            );
            const taskId = res.task && res.task.task_id;
            this.setState({
                lastTaskId: taskId,
                enrichForm: {
                    ...this.state.enrichForm,
                    pilot_dir: `gleam_closed/ukaudi_n${n}_s${seed}_v4`,
                    out_tag: `n${n}_v4`,
                },
            });
            let matchCompleted = false;
            let newMatchId = null;
            let finishedTask = null;
            if (taskId) {
                // Soft-poll GET /tasks/<id> until completed (no push event from preprocess API).
                try {
                    finishedTask = await this.waitForTask(
                        taskId,
                        f.run_llm_match ? 600000 : 180000,
                        (task) => this.updateMatchProgressFromTask(task)
                    );
                    if (gen !== this._matchPollGen) return;
                    matchCompleted = true;
                    newMatchId =
                        (finishedTask &&
                            (finishedTask.matching_run_id ||
                                finishedTask.run_id ||
                                finishedTask.result_run_id)) ||
                        null;
                    if (newMatchId) {
                        this.setState({ selectedMatchingRunId: newMatchId });
                    }
                } catch (waitErr) {
                    if (gen !== this._matchPollGen) return;
                    // Stop animation on timeout/failure/cancel; keep quality empty.
                    console.warn(waitErr);
                    this.setState({
                        matchAnimVisible: false,
                        matchProgress: null,
                        busy: false,
                    });
                    await this.loadMatchingRuns({
                        preferNewest: true,
                        loadQuality: false,
                    });
                    return;
                }
            }
            if (gen !== this._matchPollGen) return;
            // Poll saw completed → hide animation, then render quality report.
            this.setState({ matchAnimVisible: false, matchProgress: null });
            await this.loadMatchingRuns({
                preferNewest: !!matchCompleted,
                loadQuality: false,
            });
            if (matchCompleted) {
                const rid = newMatchId || this.state.selectedMatchingRunId;
                if (rid) {
                    await this.loadMatchingQuality(rid, {
                        reportAt:
                            finishedTask &&
                            (finishedTask.finished_at || finishedTask.updated_at),
                    });
                }
            }
            this.setState({ busy: false });
        } catch (e) {
            if (gen !== this._matchPollGen) return;
            this.setState({
                busy: false,
                matchAnimVisible: false,
                matchProgress: null,
                error: e.message,
            });
        }
    };

    updateMatchProgressFromTask = (task) => {
        if (!task) return;
        const prog = task.progress || {};
        const current = Number(prog.current) || 0;
        const batchSize =
            (task.params && task.params.batch_size) ||
            this.state.matchForm.batch_size ||
            Number(prog.total) ||
            0;
        const stage = prog.stage || "";
        let etaSec = null;
        if (current > 0 && batchSize > current) {
            const startedMs = task.started_at
                ? new Date(task.started_at).getTime()
                : NaN;
            const elapsedSec =
                Number.isFinite(startedMs) && startedMs > 0
                    ? Math.max(1, (Date.now() - startedMs) / 1000)
                    : null;
            if (elapsedSec) {
                const rate = current / elapsedSec;
                if (rate > 0) etaSec = Math.round((batchSize - current) / rate);
            }
        } else if (batchSize > 0 && current >= batchSize) {
            etaSec = 0;
        }
        this.setState({
            matchProgress: {
                current,
                total: batchSize,
                stage,
                etaSec,
                message: task.message || "",
            },
        });
    };

    formatEtaSeconds(sec) {
        if (sec == null || !Number.isFinite(sec)) return null;
        if (sec <= 0) return "Finishing soon";
        if (sec < 60) return `~${Math.max(1, Math.round(sec))}s`;
        if (sec < 3600) {
            const m = Math.floor(sec / 60);
            const s = Math.round(sec % 60);
            return s > 0 ? `~${m}m ${s}s` : `~${m} min`;
        }
        const h = Math.floor(sec / 3600);
        const m = Math.round((sec % 3600) / 60);
        return m > 0 ? `~${h}h ${m}m` : `~${h}h`;
    }

    /** Display run/task timestamps in the browser's local timezone. */
    formatRunTime(iso, { withSeconds } = {}) {
        if (!iso) return "—";
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) {
            return String(iso)
                .replace("T", " ")
                .replace(/Z$/, "")
                .slice(0, withSeconds ? 19 : 16);
        }
        const pad = (n) => String(n).padStart(2, "0");
        const base = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(
            d.getDate()
        )} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
        return withSeconds ? `${base}:${pad(d.getSeconds())}` : base;
    }

    bumpMatchPollGen = () => {
        this._matchPollGen = (this._matchPollGen || 0) + 1;
        return this._matchPollGen;
    };

    /** If Tasks has a running/pending entity_matching job, show animation and keep polling. */
    resumeActiveMatchingIfAny = async () => {
        try {
            const data = await fetchTasks();
            const tasks = (data && data.tasks) || [];
            const active = tasks.find(
                (t) =>
                    t.kind === "entity_matching" &&
                    (t.status === "running" || t.status === "pending") &&
                    (!t.dataset_id || t.dataset_id === this.state.datasetId)
            );
            if (!active) {
                return false;
            }
            if (this.state.matchAnimVisible && this.state.lastTaskId === active.task_id) {
                return true;
            }
            const batchSize =
                (active.params && active.params.batch_size) ||
                this.state.matchForm.batch_size ||
                0;
            const seed =
                (active.params && active.params.seed) != null
                    ? active.params.seed
                    : this.state.matchForm.seed;
            const gen = this.bumpMatchPollGen();
            this.setState((s) => ({
                lastTaskId: active.task_id,
                busy: true,
                matchAnimVisible: true,
                matchAnimPairs: this.buildRandomMatchPairs(),
                matchAnimKey: s.matchAnimKey + 1,
                matchingQuality: null,
                matchingQualityReady: false,
                matchingQualityReportAt: null,
                matchForm: {
                    ...s.matchForm,
                    batch_size: Number(batchSize) || s.matchForm.batch_size,
                    seed: Number(seed) || s.matchForm.seed,
                },
                matchProgress: {
                    current: (active.progress && active.progress.current) || 0,
                    total: batchSize,
                    stage: (active.progress && active.progress.stage) || "llm_matching",
                    etaSec: null,
                    message: active.message || "",
                },
            }));
            this.updateMatchProgressFromTask(active);
            try {
                const finished = await this.waitForTask(
                    active.task_id,
                    (active.params && active.params.run_llm_match) ? 600000 : 180000,
                    (task) => this.updateMatchProgressFromTask(task)
                );
                if (gen !== this._matchPollGen) return true;
                const newMatchId =
                    (finished &&
                        (finished.matching_run_id ||
                            finished.run_id ||
                            finished.result_run_id)) ||
                    null;
                if (newMatchId) {
                    this.setState({ selectedMatchingRunId: newMatchId });
                }
                this.setState({ matchAnimVisible: false, matchProgress: null });
                await this.loadMatchingRuns({ preferNewest: true, loadQuality: false });
                const rid = newMatchId || this.state.selectedMatchingRunId;
                if (rid) {
                    await this.loadMatchingQuality(rid, {
                        reportAt: finished && (finished.finished_at || finished.updated_at),
                    });
                }
                this.setState({ busy: false });
            } catch (waitErr) {
                if (gen !== this._matchPollGen) return true;
                console.warn(waitErr);
                this.setState({
                    matchAnimVisible: false,
                    matchProgress: null,
                    busy: false,
                });
                await this.loadMatchingRuns({
                    preferNewest: true,
                    loadQuality: false,
                });
            }
            return true;
        } catch (e) {
            console.warn(e);
            return false;
        }
    };

    stopMatchTask = async () => {
        if (!this.state.matchAnimVisible && !this.state.lastTaskId) return;
        if (
            !window.confirm(
                "Stop the current entity matching? The task will be marked cancelled."
            )
        ) {
            return;
        }
        const taskId = this.state.lastTaskId;
        this.bumpMatchPollGen();
        this.setState({ busy: true, error: null });
        try {
            if (taskId) {
                await cancelTask(taskId);
            }
        } catch (e) {
            // Still tear down UI; task may already be finished.
            console.warn(e);
            this.setState({ error: e.message });
        }
        this.setState({
            matchAnimVisible: false,
            matchProgress: null,
            busy: false,
            matchingQuality: null,
            matchingQualityReady: false,
            matchingQualityReportAt: null,
        });
        await this.loadMatchingRuns({ preferNewest: true, loadQuality: false });
    };

    renderMatchingAnimation() {
        if (!this.state.matchAnimVisible) return null;
        const mp = this.state.matchProgress;
        const batchSize =
            this.state.matchForm.batch_size ||
            (mp && mp.total) ||
            0;
        const current = Number((mp && mp.current) || 0);
        const stage = (mp && mp.stage) || "";
        const etaText = this.formatEtaSeconds(mp && mp.etaSec);
        let progressLine = "Preparing matching…";
        if (
            stage === "prepare_batch" ||
            (!current && stage !== "llm_matching" && stage !== "done")
        ) {
            progressLine = batchSize
                ? `Preparing (target ${batchSize})…`
                : "Preparing matching…";
        } else if (stage === "done") {
            progressLine = `Matched ${batchSize || current}/${batchSize || current}; generating report…`;
        } else {
            progressLine = `Matched ${current}/${batchSize || "?"}`;
            if (etaText) progressLine += `, ETA ${etaText}`;
            else if (batchSize > 0 && current >= batchSize) {
                progressLine = `Matched ${current}/${batchSize}; generating report…`;
            }
        }
        const poolCards = [
            { key: "A", pos: "tl" },
            { key: "B", pos: "tr" },
            { key: "C", pos: "mid" },
            { key: "D", pos: "bl" },
            { key: "E", pos: "br" },
        ];

        return (
            <section
                className="matching-demo-card"
                key={this.state.matchAnimKey}
                ref={this.matchingAnimCardRef}
            >
                <div className="matching-board" ref={this.matchingBoardRef}>
                    <div className="data-column structured-column">
                        <div className="column-title">
                            <span className="title-icon db-icon">D</span>
                            <div>
                                <strong>Structured side</strong>
                                <small>From core-cleaned dataset</small>
                            </div>
                        </div>
                        <div className="item-list">
                            <div className="data-item" data-left-id="l1">
                                <span className="item-badge blue" />
                                <div className="item-content">
                                    <strong>Raw record 1</strong>
                                    <span>A6 · 2019 · Diesel</span>
                                </div>
                                <span className="item-dot" />
                            </div>
                            <div className="data-item" data-left-id="l2">
                                <span className="item-badge green" />
                                <div className="item-content">
                                    <strong>Raw record 2</strong>
                                    <span>A3 · 2017 · Petrol</span>
                                </div>
                                <span className="item-dot" />
                            </div>
                            <div className="data-item" data-left-id="l3">
                                <span className="item-badge purple" />
                                <div className="item-content">
                                    <strong>Raw record 3</strong>
                                    <span>Q3 · 2016 · Manual</span>
                                </div>
                                <span className="item-dot" />
                            </div>
                            <div className="data-item" data-left-id="l4">
                                <span className="item-badge gray" />
                                <div className="item-content">
                                    <strong>……</strong>
                                    <span>more records</span>
                                </div>
                                <span className="item-dot" />
                            </div>
                            <div className="data-item" data-left-id="ln">
                                <span className="item-badge orange" />
                                <div className="item-content">
                                    <strong>Raw record n</strong>
                                    <span>A5 · 2018 · Auto</span>
                                </div>
                                <span className="item-dot" />
                            </div>
                        </div>
                    </div>

                    <svg
                        className="connection-layer"
                        ref={this.connectionLayerRef}
                        preserveAspectRatio="none"
                    >
                        <defs>
                            <linearGradient
                                id="matchLineGradient"
                                x1="0%"
                                y1="0%"
                                x2="100%"
                                y2="0%"
                            >
                                <stop offset="0%" stopColor="#2f80ed" stopOpacity="0.95" />
                                <stop offset="100%" stopColor="#56ccf2" stopOpacity="0.85" />
                            </linearGradient>
                            <filter id="matchLineGlow">
                                <feGaussianBlur stdDeviation="2.5" result="coloredBlur" />
                                <feMerge>
                                    <feMergeNode in="coloredBlur" />
                                    <feMergeNode in="SourceGraphic" />
                                </feMerge>
                            </filter>
                        </defs>
                    </svg>

                    <div className="data-column text-column">
                        <div className="column-title">
                            <span className="title-icon text-icon">T</span>
                            <div>
                                <strong>Text side</strong>
                                <small>De-identified & shuffled</small>
                            </div>
                        </div>
                        <div className="item-list">
                            <div className="data-item" data-right-id="r1">
                                <span className="item-badge purple" />
                                <span className="item-dot left-dot" />
                                <div className="item-content">
                                    <strong>Generated text 1</strong>
                                    <span>ANON_000001</span>
                                </div>
                            </div>
                            <div className="data-item" data-right-id="r2">
                                <span className="item-badge blue" />
                                <span className="item-dot left-dot" />
                                <div className="item-content">
                                    <strong>Generated text 2</strong>
                                    <span>ANON_000002</span>
                                </div>
                            </div>
                            <div className="data-item" data-right-id="r3">
                                <span className="item-badge orange" />
                                <span className="item-dot left-dot" />
                                <div className="item-content">
                                    <strong>Generated text 3</strong>
                                    <span>ANON_000003</span>
                                </div>
                            </div>
                            <div className="data-item" data-right-id="r4">
                                <span className="item-badge gray" />
                                <span className="item-dot left-dot" />
                                <div className="item-content">
                                    <strong>……</strong>
                                    <span>anonymous texts</span>
                                </div>
                            </div>
                            <div className="data-item" data-right-id="rn">
                                <span className="item-badge green" />
                                <span className="item-dot left-dot" />
                                <div className="item-content">
                                    <strong>Generated text n</strong>
                                    <span>ANON_00000n</span>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div className="flow-arrow">
                        <span />
                    </div>

                    <div className="pool-column">
                        <div className="pool-title-row">
                            <div className="column-title">
                                <span className="title-icon ai-icon">AI</span>
                                <div>
                                    <strong>Enhanced entity pool</strong>
                                    <small>Enhanced Entity Pool</small>
                                </div>
                            </div>
                        </div>

                        <div className="pool-tank">
                            <div className="pool-wave" />
                            <div className="bubble b1" />
                            <div className="bubble b2" />
                            <div className="bubble b3" />
                            <div className="bubble b4" />
                            {poolCards.map((c) => (
                                <div
                                    key={c.key}
                                    className={`pool-card pool-card--${c.pos}`}
                                >
                                    <strong>Enhanced entity {c.key}</strong>
                                    <div className="card-tags">
                                        <span className="tag structured">Structured fields</span>
                                        <span className="tag linked">↔</span>
                                        <span className="tag textattr">Text attributes</span>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>
                <p className="match-live-progress">{progressLine}</p>
            </section>
        );
    }

    startEnrichTask = async () => {
        const matchId = this.state.selectedMatchingRunId;
        const matchRun = (this.state.matchingRuns || []).find((r) => r.run_id === matchId);
        if (!matchRun || matchRun.status !== "completed") {
            this.setState({ error: "Select a completed matching run first." });
            return;
        }
        const f = this.state.enrichForm;
        this.setState({ busy: true, error: null, enhancedOverview: null });
        try {
            const res = await createTask(
                "build_enhanced_pool",
                {
                    matching_run_id: matchId,
                    pilot_dir: f.pilot_dir,
                    // Bind output tag to matching run — never overwrite legacy n1000_v4 silently
                    out_tag: `from_${matchId}`,
                    text_run_id: matchRun.lineage && matchRun.lineage.text_run_id,
                    deid_shuffle_run_id:
                        matchRun.lineage && matchRun.lineage.deid_shuffle_run_id,
                },
                this.state.datasetId
            );
            const taskId = res.task && res.task.task_id;
            this.setState({ lastTaskId: taskId });
            // Poll until task completes so overview binds the new enhanced_run
            if (taskId) {
                await this.waitForTask(taskId, 180000);
            }
            await this.loadEnhanced();
            this.setState({ busy: false });
        } catch (e) {
            this.setState({ busy: false, error: e.message });
        }
    };

    waitForTask = async (taskId, timeoutMs = 120000, onProgress) => {
        const start = Date.now();
        while (Date.now() - start < timeoutMs) {
            try {
                const data = await fetchTask(taskId);
                const task = data && data.task;
                if (task && typeof onProgress === "function") {
                    onProgress(task);
                }
                const st = task && task.status;
                if (st === "completed") return task;
                if (st === "failed" || st === "cancelled") {
                    throw new Error(
                        (task && task.error) || `Task ${st || "failed"}`
                    );
                }
            } catch (e) {
                if (/failed|cancelled/i.test(String(e.message || ""))) throw e;
            }
            await new Promise((r) => setTimeout(r, 1500));
        }
        throw new Error("Task timed out — check Tasks panel for progress.");
    };

    formatSoftList(v) {
        if (!v) return "—";
        if (Array.isArray(v)) return v.join(", ") || "—";
        return String(v);
    }

    softClueItems(v) {
        if (!v) return [];
        if (Array.isArray(v)) return v.filter(Boolean);
        return String(v)
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
    }

    renderSoftCluesCell(v) {
        const items = this.softClueItems(v);
        if (!items.length) return "—";
        const rows = [];
        for (let i = 0; i < items.length; i += 2) {
            rows.push(items.slice(i, i + 2).join(", "));
        }
        return (
            <div className="soft-clues-cell">
                {rows.map((line, i) => (
                    <div key={i}>{line}</div>
                ))}
            </div>
        );
    }

    statusClass(status) {
        const s = String(status || "").toLowerCase();
        if (s === "completed") return "run-status run-status-completed";
        if (s === "running") return "run-status run-status-running";
        if (s === "interrupted") return "run-status run-status-interrupted";
        if (s === "partial") return "run-status run-status-partial";
        if (s === "failed") return "run-status run-status-failed";
        if (s === "cancelled") return "run-status run-status-cancelled";
        if (s === "pending") return "run-status run-status-pending";
        if (s === "archived") return "run-status run-status-archived";
        if (s === "stale") return "run-status run-status-stale";
        return "run-status";
    }

    isResumableTextStatus(status) {
        return ["interrupted", "partial", "failed", "cancelled"].includes(
            String(status || "")
        );
    }

    findResumableTextRun() {
        const matches = this.findMatchingTextRuns();
        const preferred = matches.find((r) => this.isResumableTextStatus(r.status));
        if (preferred) return preferred;
        return (this.state.textRuns || []).find((r) =>
            this.isResumableTextStatus(r.status)
        );
    }

    /** Matching runs that reference a given De-ID & Shuffle run_id. */
    downstreamMatchingIdsForDeid = (deidId) => {
        if (!deidId) return [];
        return (this.state.matchingRuns || [])
            .filter((m) => {
                const lid =
                    (m.lineage && m.lineage.deid_shuffle_run_id) ||
                    (m.params && m.params.deid_shuffle_run_id) ||
                    m.deid_shuffle_run_id;
                return lid === deidId;
            })
            .map((m) => m.run_id)
            .filter(Boolean);
    };

    requestDeleteDeidRun = (run) => {
        if (!run || !run.run_id) return;
        if (run.status === "running") {
            this.setState({
                error: "Running runs cannot be deleted. Cancel the task first.",
            });
            return;
        }
        const refs = this.downstreamMatchingIdsForDeid(run.run_id);
        this.setState({
            deleteConfirmDialog: {
                run,
                runType: "deid_shuffle",
                refs,
                force: refs.length > 0,
            },
            error: null,
        });
    };

    confirmDeleteDialog = async () => {
        const d = this.state.deleteConfirmDialog;
        if (!d || !d.run || !d.run.run_id) return;
        const run = d.run;
        const runType = d.runType || "deid_shuffle";
        const force = !!d.force;
        this.setState({ busy: true, error: null });
        try {
            await deleteRun(run.run_id, {
                datasetId: this.state.datasetId,
                runType,
                force,
            });
            if (runType === "text_generation") {
                const cleared = this.state.selectedTextRunId === run.run_id;
                this.setState(
                    {
                        busy: false,
                        deleteConfirmDialog: null,
                        selectedTextRunId: cleared ? null : this.state.selectedTextRunId,
                        textReady: cleared ? false : this.state.textReady,
                        textPreview: cleared ? null : this.state.textPreview,
                        detailRunId:
                            this.state.detailRunId === run.run_id
                                ? null
                                : this.state.detailRunId,
                        detailPayload:
                            this.state.detailRunId === run.run_id
                                ? null
                                : this.state.detailPayload,
                    },
                    () => this.loadTextRuns()
                );
                return;
            }
            const cleared = this.state.selectedDeidRunId === run.run_id;
            this.setState(
                {
                    busy: false,
                    deleteConfirmDialog: null,
                    selectedDeidRunId: cleared ? null : this.state.selectedDeidRunId,
                },
                () => {
                    this.loadDeidRuns().then(() => {
                        if (cleared) this.syncMatchFormFromSelectedDeid();
                    });
                    this.loadMatchingRuns({ loadQuality: false });
                }
            );
        } catch (e) {
            const msg = String(e.message || e);
            // Backend may still report downstream refs we didn't know about.
            if (/referenced by downstream/i.test(msg) && !force) {
                const m = msg.match(/downstream runs:\s*(.+?)\.\s*Archive/i);
                const refs = m
                    ? m[1].split(",").map((s) => s.trim()).filter(Boolean)
                    : d.refs || [];
                this.setState({
                    busy: false,
                    deleteConfirmDialog: {
                        ...d,
                        refs,
                        force: true,
                        serverMessage: msg,
                    },
                });
                return;
            }
            this.setState({
                busy: false,
                deleteConfirmDialog: null,
                error: msg,
            });
        }
    };

    deleteTextRun = async (run) => {
        if (!run || !run.run_id) return;
        if (run.status === "running") {
            this.setState({
                error: "Running runs cannot be deleted. Cancel the task first.",
            });
            return;
        }
        const refs = (this.state.deidRuns || [])
            .filter((r) => {
                const tid =
                    (r.lineage && r.lineage.text_run_id) ||
                    (r.params && r.params.text_run_id) ||
                    r.text_run_id;
                return tid === run.run_id;
            })
            .map((r) => r.run_id);
        this.setState({
            deleteConfirmDialog: {
                run,
                runType: "text_generation",
                refs,
                force: refs.length > 0,
            },
            error: null,
        });
    };

    resumeTextRun = (run) => {
        if (!run || !run.run_id) return;
        if (this.state.busy) return;
        if (!this.isResumableTextStatus(run.status)) {
            window.alert(
                "Only interrupted / partial / failed / cancelled runs can be continued."
            );
            return;
        }
        this.launchTextTask({ resumeRunId: run.run_id });
    };

    archiveTextRun = async (run) => {
        if (!run || !run.run_id) return;
        if (run.status === "running") {
            window.alert("Running runs cannot be archived. Cancel first.");
            return;
        }
        const name = run.display_name || run.run_id;
        if (!window.confirm(`Archive text run "${name}"?\n\nIt will stay on disk but leave the active selection list.`)) {
            return;
        }
        this.setState({ busy: true, error: null });
        try {
            await patchRun(
                run.run_id,
                { action: "archive" },
                { datasetId: this.state.datasetId, runType: "text_generation" }
            );
            const cleared = this.state.selectedTextRunId === run.run_id;
            this.setState(
                {
                    busy: false,
                    selectedTextRunId: cleared ? null : this.state.selectedTextRunId,
                },
                () => this.loadTextRuns()
            );
        } catch (e) {
            this.setState({ busy: false, error: e.message });
        }
    };

    cancelTextRun = async (run) => {
        if (!run || !run.run_id) return;
        const st = String(run.status || "");
        if (!["pending", "running", "partial"].includes(st)) {
            window.alert("Only pending / running / partial runs can be cancelled.");
            return;
        }
        const name = run.display_name || run.run_id;
        if (!window.confirm(`Cancel text run "${name}"?`)) return;
        this.setState({ busy: true, error: null });
        try {
            await patchRun(
                run.run_id,
                { action: "cancel" },
                { datasetId: this.state.datasetId, runType: "text_generation" }
            );
            this.setState({ busy: false }, () => this.loadTextRuns());
        } catch (e) {
            this.setState({ busy: false, error: e.message });
        }
    };

    renameTextRun = async (run) => {
        if (!run || !run.run_id) return;
        const current = run.display_name || run.run_id;
        const next = window.prompt("Display name for this text run:", current);
        if (next == null) return;
        const name = String(next).trim();
        if (!name) {
            this.setState({ error: "display_name cannot be empty" });
            return;
        }
        this.setState({ busy: true, error: null, renamingRunId: run.run_id });
        try {
            await patchRun(
                run.run_id,
                { action: "rename", display_name: name },
                { datasetId: this.state.datasetId, runType: "text_generation" }
            );
            this.setState({ busy: false, renamingRunId: null }, () => this.loadTextRuns());
        } catch (e) {
            this.setState({ busy: false, renamingRunId: null, error: e.message });
        }
    };

    openRunDetails = async (run) => {
        if (!run || !run.run_id) return;
        if (this.state.detailRunId === run.run_id) {
            this.setState({ detailRunId: null, detailPayload: null });
            return;
        }
        this.setState({ detailRunId: run.run_id, detailPayload: null, error: null });
        try {
            const [detail, logs] = await Promise.all([
                fetchRun(run.run_id, {
                    datasetId: this.state.datasetId,
                    runType: "text_generation",
                }),
                fetchRunLogs(run.run_id, {
                    datasetId: this.state.datasetId,
                    runType: "text_generation",
                    tail: 80,
                }).catch(() => null),
            ]);
            const row = detail.run || {};
            const meta = detail.meta || {};
            const extras = detail.extras || {};
            this.setState({
                detailPayload: {
                    run: {
                        ...row,
                        params: row.params || meta.params,
                        lineage: row.lineage || meta.lineage,
                        artifacts: row.artifacts || meta.artifacts,
                        message: row.message || meta.message,
                        error: row.error || meta.error,
                        generation_meta: extras.generation_meta,
                    },
                    logs: (logs && logs.lines) || [],
                },
            });
        } catch (e) {
            this.setState({ error: e.message, detailPayload: { run, logs: [] } });
        }
    };

    focusAspectSetFromPreview() {
        const prev = this.state.textPreview || {};
        const gm = prev.generation_meta || {};
        const fromMeta = gm.focus_soft_clues || gm.focus_aspects;
        if (fromMeta && fromMeta.length) {
            return new Set(fromMeta.map(this.normAspect));
        }
        const rid = prev.text_run_id || this.state.selectedTextRunId;
        const run = (this.state.textRuns || []).find((r) => r.run_id === rid);
        const fromRun = run && (run.focus_soft_clues || run.selected_soft_clues);
        if (fromRun && fromRun.length) {
            return new Set(fromRun.map(this.normAspect));
        }
        const formFocus = (this.state.textForm && this.state.textForm.softAspects) || [];
        return new Set(formFocus.map(this.normAspect));
    }

    coverageColumnMeta(rawKey) {
        const label = String(rawKey).replace(/_score$/, "");
        const report =
            (this.state.textPreview && this.state.textPreview.extraction_report) || {};
        const attrs = report.attributes || {};
        const block = attrs[rawKey] || attrs[label] || attrs[`${label}_score`] || {};
        const focusSet = this.focusAspectSetFromPreview();
        const fromReport = block.source;
        const isFocus = fromReport
            ? fromReport === "focus"
            : focusSet.size > 0 && focusSet.has(this.normAspect(label));
        const hasSource = !!(fromReport || focusSet.size);
        return {
            label,
            source: hasSource ? (isFocus ? "focus" : "background") : null,
            className: hasSource ? (isFocus ? "is-focus" : "is-background") : "",
        };
    }

    formatCoverage(v) {
        if (v == null || v === "") return "—";
        const n = Number(v);
        if (Number.isNaN(n)) return String(v);
        return n <= 1 ? `${Math.round(n * 100)}%` : `${n}%`;
    }

    runStatusCounts(runs) {
        const c = {
            completed: 0,
            running: 0,
            partial: 0,
            interrupted: 0,
            failed: 0,
            pending: 0,
            cancelled: 0,
            archived: 0,
        };
        (runs || []).forEach((r) => {
            const s = r.status || "pending";
            if (c[s] != null) c[s] += 1;
        });
        return c;
    }

    renderRunSelectionTable({
        title,
        open,
        onToggle,
        runs,
        selectedId,
        onSelect,
        emptyHint,
        columns,
        allowOnlyCompleted = true,
        rowActions = null,
        radioName = null,
    }) {
        const counts = this.runStatusCounts(runs);
        return (
            <div className="run-select-panel">
                <button
                    type="button"
                    className="run-select-toggle"
                    onClick={onToggle}
                >
                    {open ? "▾" : "▸"} {title}
                    <span className="run-select-counts">
                        Completed: {counts.completed} · Running: {counts.running} · Partial:{" "}
                        {counts.partial}
                    </span>
                </button>
                {open ? (
                    runs && runs.length ? (
                        <div className="el-attr-scroll run-select-scroll">
                            <table className="el-attr-table run-select-table">
                                <thead>
                                    <tr>
                                        <th>Select</th>
                                        {columns.map((col) => (
                                            <th key={col.key}>{col.label}</th>
                                        ))}
                                        {rowActions ? <th>Actions</th> : null}
                                    </tr>
                                </thead>
                                <tbody>
                                    {runs.map((r) => {
                                        const completed = r.status === "completed";
                                        const disabled = allowOnlyCompleted && !completed;
                                        return (
                                            <tr
                                                key={r.run_id}
                                                className={
                                                    selectedId === r.run_id ? "is-selected" : ""
                                                }
                                            >
                                                <td>
                                                    <input
                                                        type="radio"
                                                        name={radioName || title}
                                                        checked={selectedId === r.run_id}
                                                        disabled={disabled}
                                                        onChange={() => onSelect(r.run_id)}
                                                    />
                                                </td>
                                                {columns.map((col) => (
                                                    <td key={col.key}>
                                                        {col.render
                                                            ? col.render(r)
                                                            : r[col.key] != null
                                                              ? String(r[col.key])
                                                              : "—"}
                                                    </td>
                                                ))}
                                                {rowActions ? (
                                                    <td className="run-actions">
                                                        <div className="run-actions-col">
                                                            {rowActions(r)}
                                                        </div>
                                                    </td>
                                                ) : null}
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </div>
                    ) : (
                        <p className="prepare-help">{emptyHint}</p>
                    )
                ) : null}
            </div>
        );
    }

    toggleAspect = (a) => {
        const cur = this.state.textForm.softAspects || [];
        const next = cur.includes(a) ? cur.filter((x) => x !== a) : cur.concat([a]);
        this.setState({
            softAspectsSource: "user",
            aspectProfiles: [],
            profileHash: "",
            textForm: { ...this.state.textForm, softAspects: next },
        });
    };

    addCustomAspect = () => {
        const raw = (this.state.customAspectInput || "").trim().toLowerCase().replace(/\s+/g, "_");
        if (!raw) return;
        const cur = this.state.textForm.softAspects || [];
        if (cur.includes(raw)) {
            this.setState({ customAspectInput: "" });
            return;
        }
        const catalog = this.state.softAspectCatalog || [];
        this.setState({
            customAspectInput: "",
            softAspectsSource: "user",
            softAspectCatalog: catalog.includes(raw) ? catalog : catalog.concat([raw]),
            aspectProfiles: [],
            profileHash: "",
            textForm: { ...this.state.textForm, softAspects: cur.concat([raw]) },
        });
    };

    renderStepsBar() {
        const { step, shuffleDone, core4Report, textReady } = this.state;
        return (
            <div className="prepare-step-nav">
                <button
                    type="button"
                    className="prepare-step-arrow"
                    disabled={step <= 1}
                    onClick={this.prevStep}
                    aria-label="Previous step"
                >
                    ‹
                </button>
                <div className="prepare-steps-bar">
                    {STEPS.map((s) => {
                        // Temporarily allow jumping past Step 4 without shuffleDone
                        // const blockedShuffle = step === 4 && !shuffleDone && s.id > 4;
                        const blockedShuffle = false;
                        const blockedCore = !core4Report && s.id > 2;
                        const blockedText = !textReady && s.id > 3;
                        const blocked = blockedShuffle || blockedCore || blockedText;
                        const cls =
                            "prepare-step-item" +
                            (s.id === step ? " is-active" : "") +
                            (s.id < step ? " is-done" : "");
                        return (
                            <button
                                key={s.id}
                                type="button"
                                className={cls}
                                disabled={blocked && s.id !== step}
                                onClick={() => !blocked && this.setStep(s.id)}
                            >
                                <span className="prepare-step-index">
                                    {s.id < step ? "✓" : s.id}
                                </span>
                                <span className="prepare-step-label">{s.title}</span>
                            </button>
                        );
                    })}
                </div>
                <button
                    type="button"
                    className="prepare-step-arrow"
                    disabled={!this.canGoNext()}
                    onClick={this.nextStep}
                    aria-label="Next step"
                >
                    ›
                </button>
            </div>
        );
    }

    renderProfileMeta(overview) {
        if (!overview) return null;
        return (
            <p className="profile-meta">
                <strong>{overview.entity_count}</strong> entities ·{" "}
                <strong>{overview.field_count}</strong> fields ·{" "}
                <code>{overview.pool_file}</code>
                {overview.sample_size != null
                    ? ` · ${overview.sample_size} random rows`
                    : null}
            </p>
        );
    }

    renderProfileExplorer(overview, options = {}) {
        if (!overview) return null;
        const hideMeta = !!options.hideMeta;
        const columns =
            overview.columns && overview.columns.length
                ? overview.columns
                : (overview.fields || [])
                      .filter((f) => f !== "entity_id")
                      .map((name) => ({
                          name,
                          kind: (overview.numeric_fields || []).includes(name)
                              ? "numeric"
                              : "categorical",
                          label: name,
                          show_distribution: name !== "source_row",
                          narrow: name === "source_row",
                      }));
        const rows = overview.sample_rows || [];

        return (
            <React.Fragment>
                <div className="profile-scroll">
                    {!hideMeta ? this.renderProfileMeta(overview) : null}
                    <table className="profile-table">
                        <thead>
                            <tr>
                                {columns.map((col) => (
                                    <th
                                        key={col.name}
                                        className={
                                            "profile-col-head" +
                                            (col.narrow || col.name === "source_row"
                                                ? " is-narrow"
                                                : "") +
                                            (col.group === "text_enhanced"
                                                ? " is-text-enhanced"
                                                : "")
                                        }
                                        title={
                                            col.user_description
                                                ? `User-provided: ${col.user_description}`
                                                : undefined
                                        }
                                    >
                                        <div className="profile-col-name">
                                            {col.kind !== "meta" ? (
                                                <span className="kind-icon">
                                                    {col.kind === "numeric" ? "#" : "△"}
                                                </span>
                                            ) : null}
                                            {col.name}
                                        </div>
                                        <div className="profile-col-sub">{col.label}</div>
                                    </th>
                                ))}
                            </tr>
                            <tr>
                                {columns.map((col) => {
                                    const narrow = col.narrow || col.name === "source_row";
                                    const showDist =
                                        col.show_distribution !== false &&
                                        col.kind !== "meta" &&
                                        col.name !== "source_row";
                                    return (
                                        <td
                                            key={col.name}
                                            className={
                                                "profile-viz" +
                                                (narrow ? " is-narrow" : "") +
                                                (!showDist ? " is-empty" : "") +
                                                (col.group === "text_enhanced"
                                                    ? " is-text-enhanced"
                                                    : "")
                                            }
                                        >
                                            {!showDist
                                                ? "—"
                                                : col.kind === "categorical"
                                                  ? this.renderCatViz(
                                                        (overview.categorical_stats || {})[
                                                            col.name
                                                        ]
                                                    )
                                                  : this.renderNumViz(
                                                        (overview.numeric_stats || {})[col.name]
                                                    )}
                                        </td>
                                    );
                                })}
                            </tr>
                        </thead>
                        <tbody>
                            {rows.map((row, i) => (
                                <tr key={i}>
                                    {columns.map((col) => (
                                        <td
                                            key={col.name}
                                            className={
                                                "profile-cell" +
                                                (col.narrow || col.name === "source_row"
                                                    ? " is-narrow"
                                                    : "") +
                                                (col.group === "text_enhanced"
                                                    ? " is-text-enhanced"
                                                    : "")
                                            }
                                            title={String(row[col.name])}
                                        >
                                            {row[col.name] == null
                                                ? ""
                                                : String(row[col.name])}
                                        </td>
                                    ))}
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </React.Fragment>
        );
    }

    renderCatViz(st) {
        if (!st || !st.top_values) return <span className="prepare-help">—</span>;
        return (
            <div>
                {st.top_values.map((tv) => (
                    <div
                        key={tv.value}
                        className={"cat-row" + (tv.is_other ? " is-other" : "")}
                    >
                        <span>{tv.value}</span>
                        <span className="pct">{tv.pct}%</span>
                    </div>
                ))}
            </div>
        );
    }

    renderNumViz(st) {
        if (!st) return <span className="prepare-help">—</span>;
        const hist = st.hist || [];
        const max = Math.max(...hist.map((h) => h.count), 1);
        // Step1 compresses .num-hist to ~61px (85%); other steps keep 72px
        const barMax = this.state.step === 1 ? 61 : 72;
        return (
            <div>
                <div className="num-hist">
                    {hist.map((h, i) => (
                        <i
                            key={i}
                            style={{
                                height: `${Math.max(3, (h.count / max) * barMax)}px`,
                            }}
                        />
                    ))}
                </div>
                <div className="num-range">
                    <span>{st.min_label != null ? st.min_label : st.min}</span>
                    <span>{st.max_label != null ? st.max_label : st.max}</span>
                </div>
            </div>
        );
    }

    shuffleCardsFromRaw() {
        const rows = (this.state.rawOverview && this.state.rawOverview.sample_rows) || [];
        const pick = [];
        const isVehicleRow = (r) => r && r.model != null && r.mileage != null;
        const skipKey = (k) => /(^|_)(id|uuid|index)$/i.test(k) || k === "entity_id";
        for (let i = 0; i < 3; i++) {
            const r = rows[i] || {};
            if (rows.length && !isVehicleRow(r)) {
                const keys = Object.keys(r).filter(
                    (k) => !skipKey(k) && r[k] != null && String(r[k]).trim() !== ""
                );
                const titleKey =
                    ["name", "title", "address", "city"].find((k) => keys.includes(k)) || keys[0];
                pick.push({
                    title: titleKey ? String(r[titleKey]).slice(0, 28) : `Entity ${i + 1}`,
                    params: keys
                        .filter((k) => k !== titleKey)
                        .slice(0, 5)
                        .map((k) => `${k} ${String(r[k]).slice(0, 16)}`),
                });
                continue;
            }
            pick.push({
                title: r.model ? String(r.model) : `Entity ${i + 1}`,
                params: [
                    r.year != null ? `year ${r.year}` : "year …",
                    r.price != null ? `£${r.price}` : "price …",
                    r.mileage != null ? `${r.mileage} mi` : "mileage …",
                    r.fuelType != null ? String(r.fuelType) : "fuel …",
                    r.transmission != null ? String(r.transmission) : "gear …",
                ],
            });
        }
        return pick;
    }

    completedTextRuns() {
        return (this.state.textRuns || []).filter((r) => r.status === "completed");
    }

    selectedCompletedTextRun() {
        const id = this.state.selectedTextRunId;
        return this.completedTextRuns().find((r) => r.run_id === id) || null;
    }

    step4SubStatus(id) {
        const done = this.state.step4Done || {};
        const hasCompleted = this.completedTextRuns().length > 0;
        if (id === 1 && !hasCompleted) return "blocked";
        if (id > 1 && !done[1]) return "blocked";
        if (id > 2 && !done[2]) return done[id] ? "completed" : "blocked";
        if (id > 3 && !done[3]) return done[id] ? "completed" : "blocked";
        if (id > 4 && !done[4]) return done[id] ? "completed" : "blocked";
        if (done[id]) return "completed";
        if (this.state.step4Sub === id) return "active";
        return "pending";
    }

    goStep4Sub = (id) => {
        const st = this.step4SubStatus(id);
        if (st === "blocked") return;
        this.setState({ step4Sub: id });
    };

    confirmStep4TextRun = () => {
        const run = this.selectedCompletedTextRun();
        if (!run) {
            this.setState({
                error: "Select a completed text run before continuing.",
            });
            return;
        }
        this.setState({
            error: null,
            step4Sub: 2,
            deidBatchPreview: null,
            step4Done: { 1: true, 2: false, 3: false, 4: false, 5: false },
        });
    };

    confirmStep4Batch = async () => {
        const run = this.selectedCompletedTextRun();
        if (!run) {
            this.setState({ error: "Select a completed text run first." });
            return;
        }
        const f = this.state.deidForm;
        this.setState({ busy: true, error: null });
        try {
            const data = await fetchDeidBatchPreview(this.state.datasetId, {
                textRunId: run.run_id,
                batchSize: Number(f.batch_size),
                seed: Number(f.seed),
            });
            this.setState((s) => ({
                busy: false,
                deidBatchPreview: data.preview || null,
                step4Done: { ...s.step4Done, 2: true, 3: false, 4: false, 5: false },
                step4Sub: 3,
            }));
        } catch (e) {
            this.setState({ busy: false, error: e.message });
        }
    };

    confirmStep4Build = () => {
        if (!this.state.deidBatchPreview) {
            this.confirmStep4Batch();
            return;
        }
        this.setState((s) => ({
            step4Done: { ...s.step4Done, 3: true },
            step4Sub: 4,
            error: null,
        }));
    };

    renderStep4Rail() {
        return (
            <nav className="step4-rail" aria-label="Step 4 substeps">
                {STEP4_SUBS.map((s) => {
                    const st = this.step4SubStatus(s.id);
                    return (
                        <button
                            key={s.id}
                            type="button"
                            className={`step4-rail-item is-${st}`}
                            disabled={st === "blocked"}
                            onClick={() => this.goStep4Sub(s.id)}
                        >
                            <span className="step4-rail-mark">
                                {st === "completed" ? "✓" : st === "blocked" ? "–" : s.id}
                            </span>
                            <span className="step4-rail-label">
                                <span className="step4-rail-title">{s.title}</span>
                            </span>
                        </button>
                    );
                })}
            </nav>
        );
    }

    renderStep4SelectTextRun() {
        const runs = this.completedTextRuns();
        const { selectedTextRunId } = this.state;
        if (!runs.length) {
            return (
                <div>
                    <p className="prepare-error">
                        No completed text run available. Please complete Step 3 first.
                    </p>
                    <p className="prepare-help">
                        Choose the completed text generation run used to construct the
                        closed-world matching batch.
                    </p>
                </div>
            );
        }
        return (
            <div className="step4-sub">
                <p className="prepare-help">
                    Choose the completed text generation run used to construct the closed-world
                    matching batch.
                </p>
                <div className="el-attr-scroll run-select-scroll step4-table-wrap">
                    <table className="el-attr-table run-select-table step4-run-table">
                        <thead>
                            <tr>
                                <th>Use</th>
                                <th>Display name</th>
                                <th>Status</th>
                                <th>Coverage</th>
                                <th>Focus soft clues</th>
                                <th>Focus priority</th>
                                <th>Soft clues per text</th>
                                <th>Hard density</th>
                                <th>Text count</th>
                                <th>Created at</th>
                            </tr>
                        </thead>
                        <tbody>
                            {runs.map((r) => (
                                <tr
                                    key={r.run_id}
                                    className={
                                        selectedTextRunId === r.run_id ? "is-selected" : ""
                                    }
                                >
                                    <td>
                                        <input
                                            type="radio"
                                            name="step4-text-run"
                                            checked={selectedTextRunId === r.run_id}
                                            onChange={() => this.selectTextRun(r.run_id)}
                                        />
                                    </td>
                                    <td className="run-display-name">
                                        {r.display_name || r.run_id}
                                    </td>
                                    <td>
                                        <span className={this.statusClass(r.status)} title={r.stale_reason || undefined}>
                                            {r.status}
                                        </span>
                                    </td>
                                    <td>{this.formatCoverage(r.coverage)}</td>
                                    <td className="run-soft-clues">
                                        {this.renderSoftCluesCell(
                                            r.focus_soft_clues || r.selected_soft_clues
                                        )}
                                    </td>
                                    <td>
                                        {r.focus_ratio != null
                                            ? `${Math.round(Number(r.focus_ratio) * 100)}%`
                                            : "—"}
                                    </td>
                                    <td>{r.soft_clues_per_text || "—"}</td>
                                    <td>{r.hard_density || "—"}</td>
                                    <td>{r.text_count != null ? r.text_count : "—"}</td>
                                    <td>
                                        {r.created_at
                                            ? this.formatRunTime(r.created_at)
                                            : "—"}
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
                <div className="prepare-actions" style={{ marginTop: 12 }}>
                    <button
                        type="button"
                        className="styled-button btn-core-clean"
                        onClick={this.confirmStep4TextRun}
                        disabled={!this.selectedCompletedTextRun()}
                    >
                        Use Selected Text Run
                    </button>
                </div>
            </div>
        );
    }

    renderStep4SelectBatch() {
        const { deidForm } = this.state;
        const run = this.selectedCompletedTextRun();
        const textCount = run && run.text_count != null ? Number(run.text_count) : null;
        const n = Number(deidForm.batch_size);
        const missing =
            textCount != null && textCount < n ? n - textCount : null;

        return (
            <div className="step4-sub step4-batch-sub">
                <p className="prepare-help">
                    Batch size controls how many structured entities are sampled into the
                    closed-world matching task from the <strong>core-cleaned structured pool</strong>.
                    The same number of text records will be retrieved from the selected text run
                    when available.
                </p>
                <div className="prepare-grid-2">
                    <div className="prepare-field">
                        <label>Batch size</label>
                        <select
                            value={deidForm.batch_size}
                            onChange={(e) =>
                                this.setState({
                                    deidForm: {
                                        ...deidForm,
                                        batch_size: parseInt(e.target.value, 10),
                                    },
                                    deidBatchPreview: null,
                                })
                            }
                        >
                            <option value={300}>Preview 300</option>
                            <option value={1000}>Standard 1000</option>
                            <option value={1500}>Large 1500</option>
                        </select>
                        <p className="prepare-help">Hard limit ≤ 1500.</p>
                    </div>
                    <div className="prepare-field">
                        <label>Seed</label>
                        <input
                            type="number"
                            value={deidForm.seed}
                            onChange={(e) =>
                                this.setState({
                                    deidForm: {
                                        ...deidForm,
                                        seed: parseInt(e.target.value, 10) || 42,
                                    },
                                    deidBatchPreview: null,
                                })
                            }
                        />
                    </div>
                </div>
                {run ? (
                    <p className="prepare-help">
                        Selected text run text count:{" "}
                        <strong>{textCount != null ? textCount : "—"}</strong>
                        {run.coverage != null
                            ? ` · coverage ${this.formatCoverage(run.coverage)}`
                            : ""}
                    </p>
                ) : (
                    <p className="prepare-help">Select a text run in the previous substep first.</p>
                )}
                {missing != null ? (
                    <p className="prepare-error">
                        Selected text run contains only {textCount} generated texts. Batch size{" "}
                        {n} will produce about {missing} entities without text.
                    </p>
                ) : null}
                <div className="prepare-actions" style={{ marginTop: 12 }}>
                    <button
                        type="button"
                        className="styled-button btn-core-clean"
                        onClick={this.confirmStep4Batch}
                        disabled={this.state.busy || !run}
                    >
                        Confirm Batch Settings
                    </button>
                </div>
            </div>
        );
    }

    renderStep4BuildBatch() {
        const p = this.state.deidBatchPreview;
        if (!p) {
            return (
                <div>
                    <p className="prepare-help">
                        Sample N entities from the core-cleaned structured pool, then retrieve
                        their generated texts from the selected text run by internal entity_id.
                    </p>
                    <div className="prepare-actions">
                        <button
                            type="button"
                            className="styled-button btn-core-clean"
                            onClick={this.confirmStep4Batch}
                            disabled={this.state.busy}
                        >
                            Build Closed-world Batch preview
                        </button>
                    </div>
                </div>
            );
        }
        const cov =
            p.text_run_coverage_estimate != null
                ? `${(Number(p.text_run_coverage_estimate) * 100).toFixed(1)}%`
                : "—";
        const previewCols =
            p.join_preview_columns && p.join_preview_columns.length
                ? p.join_preview_columns
                : ["model", "year"];
        return (
            <div>
                <p className="prepare-help">
                    Sample N entities from the <strong>core-cleaned structured pool</strong>, then
                    retrieve their generated texts from the selected text run by internal{" "}
                    <code>entity_id</code>.
                </p>
                <ul className="step4-stat-list">
                    <li>Sampled structured entities: {p.sampled_structured_count}</li>
                    <li>Matched generated texts by entity_id: {p.matched_text_count}</li>
                    <li>Entities without generated text: {p.missing_text_count}</li>
                    <li>Text run coverage (est.): {cov}</li>
                    <li>Source pool: {p.source_structured_pool}</li>
                </ul>
                <h5 className="prepare-step2-subtitle">Join preview</h5>
                <div className="el-attr-scroll run-select-scroll step4-table-wrap">
                    <table className="el-attr-table run-select-table step4-run-table">
                        <thead>
                            <tr>
                                <th>entity_id</th>
                                {previewCols.map((c) => (
                                    <th key={c}>{c}</th>
                                ))}
                                <th>has_generated_text</th>
                                <th>text_id</th>
                            </tr>
                        </thead>
                        <tbody>
                            {(p.join_preview || []).map((row, i) => (
                                <tr key={i}>
                                    <td>{row.entity_id}</td>
                                    {previewCols.map((c) => (
                                        <td key={c}>
                                            {row[c] != null && row[c] !== "" ? String(row[c]) : "—"}
                                        </td>
                                    ))}
                                    <td>{row.has_generated_text ? "yes" : "no"}</td>
                                    <td>{row.text_id || "—"}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
                <div className="prepare-actions" style={{ marginTop: 12 }}>
                    <button
                        type="button"
                        className="styled-button btn-core-clean"
                        onClick={this.confirmStep4Build}
                    >
                        Build Closed-world Batch
                    </button>
                </div>
            </div>
        );
    }

    renderStep4StripShuffle() {
        const cards = this.shuffleCardsFromRaw();
        const { shuffleDone, shuffleRunning, shuffleKey, deidReport, busy } = this.state;
        const preview = (deidReport && deidReport.preview) || {};
        const ba = (preview.before_after || [])[0];
        const done = !!shuffleDone;
        const wrapClass =
            "shuffle-wrap" +
            (shuffleRunning ? " is-running" : "") +
            (done && !shuffleRunning ? " is-done" : "");

        const checkVal = (yes) => (done ? yes : "……");
        const checkClass = done ? "is-ready" : busy || shuffleRunning ? "is-loading" : "is-pending";

        return (
            <div>
                <p className="prepare-help">
                    The matcher will only see <code>anonymous_text_id</code> and{" "}
                    <code>generated_text</code>. It will not see entity_id, gold mapping, or
                    extracted text attributes.
                </p>
                <div className={wrapClass}>
                    <div className="shuffle-table" key={shuffleKey}>
                        <div className="shuffle-slot left" />
                        <div className="shuffle-slot center" />
                        <div className="shuffle-slot right" />
                        <div className="shuffle-deck">
                            {cards.map((c, idx) => (
                                <div key={idx} className={`shuffle-card c${idx + 1}`}>
                                    <div className="entity" title={c.title}>
                                        {c.title}
                                    </div>
                                    <div className="params">
                                        {c.params.map((p, j) => (
                                            <span key={j} title={p}>
                                                {p}
                                            </span>
                                        ))}
                                        <span className="dots">……</span>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                    <div className="shuffle-status">
                        {shuffleRunning
                            ? "Running De-ID & Shuffle…"
                            : done
                              ? "De-ID complete — IDs stripped, order shuffled, text attributes kept as metadata."
                              : "Ready to run De-ID & Shuffle…"}
                    </div>
                </div>

                <h5 className="prepare-step2-subtitle">A. Text ID Removal Preview</h5>
                <div className="prepare-grid-2">
                    <div className="core-clean-report">
                        <strong>Before</strong>
                        <pre className="prepare-help" style={{ whiteSpace: "pre-wrap" }}>
                            {ba && ba.before ? JSON.stringify(ba.before, null, 2) : "None yet"}
                        </pre>
                    </div>
                    <div className="core-clean-report">
                        <strong>After</strong>
                        <pre className="prepare-help" style={{ whiteSpace: "pre-wrap" }}>
                            {done && ba && ba.after
                                ? JSON.stringify(ba.after, null, 2)
                                : "None yet"}
                        </pre>
                    </div>
                </div>

                <ul className="step4-checklist">
                    <li className={checkClass}>
                        entity_id removed: {checkVal("yes")}
                    </li>
                    <li className={checkClass}>
                        right text order shuffled: {checkVal("yes")}
                    </li>
                    <li className={checkClass}>
                        gold mapping hidden: {checkVal("yes")}
                    </li>
                    <li className={checkClass}>
                        text attributes kept as metadata: {checkVal("yes")}
                    </li>
                    <li className={checkClass}>
                        text attributes used for matching: {checkVal("no")}
                    </li>
                </ul>

                <div className="prepare-actions" style={{ marginTop: 12 }}>
                    <button
                        type="button"
                        className="styled-button btn-core-clean"
                        onClick={this.startDeidTask}
                        disabled={busy || !this.selectedCompletedTextRun()}
                    >
                        Run De-ID &amp; Shuffle
                    </button>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.goStep4Report}
                        // Temporarily allow Next without shuffleDone
                        // disabled={!done || busy || shuffleRunning}
                        disabled={busy || shuffleRunning}
                    >
                        Next
                    </button>
                </div>
            </div>
        );
    }

    renderStep4Report() {
        const { deidReport, deidForm, step4ArtifactsOpen } = this.state;
        const run = this.selectedCompletedTextRun();
        const preview = (deidReport && deidReport.preview) || {};
        const am = (preview.attribute_metadata || [])[0];

        if (!deidReport) {
            return (
                <div>
                    <p className="prepare-help">
                        No report yet. Finish Strip IDs &amp; Shuffle first.
                    </p>
                    <div className="prepare-actions">
                        <button
                            type="button"
                            className="styled-button"
                            onClick={this.loadDeidReport}
                            disabled={this.state.busy}
                        >
                            Refresh Report
                        </button>
                    </div>
                </div>
            );
        }

        return (
            <div className="step4-report-cards">
                <div className="step4-card-row">
                    <div className="step4-card">
                        <h5>Batch Summary</h5>
                        <ul className="step4-stat-list">
                            <li>
                                Selected text run:{" "}
                                {run
                                    ? run.display_name || run.run_id
                                    : deidReport.text_run_id || "—"}
                            </li>
                            <li>Batch size: {deidReport.batch_size || deidForm.batch_size}</li>
                            <li>
                                Seed:{" "}
                                {deidReport.seed != null ? deidReport.seed : deidForm.seed}
                            </li>
                            <li>Structured left count: {deidReport.left_count}</li>
                            <li>Right text count: {deidReport.right_text_count}</li>
                            <li>Missing text count: {deidReport.missing_text_count}</li>
                        </ul>
                    </div>

                    <div className="step4-card">
                        <h5>De-ID &amp; Shuffle Summary</h5>
                        <ul className="step4-stat-list">
                            <li>IDs stripped: {String(deidReport.ids_stripped)}</li>
                            <li>
                                Right order shuffled: {String(deidReport.right_order_shuffled)}
                            </li>
                            <li>Anonymous text count: {deidReport.anonymous_text_count}</li>
                            <li>
                                Hidden gold pairs:{" "}
                                {deidReport.left_count != null
                                    ? deidReport.left_count
                                    : deidReport.batch_size || "—"}
                            </li>
                        </ul>
                        {(preview.before_after || [])[0] ? (
                            <p className="prepare-help" style={{ marginTop: 8 }}>
                                Text ID Removal Preview available in substep 4.
                            </p>
                        ) : null}
                    </div>
                </div>

                <div className="step4-card">
                    <h5>B. Hidden Text Attribute Metadata</h5>
                    <p className="prepare-help">
                        Text attribute matrix converted: <code>entity_id → anonymous_text_id</code>.
                        These attributes are <strong>for Step 6 only</strong> — not used by the
                        Step 5 matcher.
                    </p>
                    <ul className="step4-stat-list">
                        <li>
                            Preserved as metadata:{" "}
                            {String(deidReport.text_attributes_preserved_as_metadata)}
                        </li>
                        <li>
                            Used for matching:{" "}
                            {String(deidReport.text_attributes_used_for_matching)}
                        </li>
                        <li>
                            Rows with attributes:{" "}
                            {deidReport.right_text_with_extracted_attributes}
                        </li>
                    </ul>
                    {am ? (
                        <p className="prepare-help" style={{ marginTop: 8 }}>
                            Sample record: the same text&apos;s attribute metadata before and after
                            de-identification (ID replaced, scores unchanged). Scores shown:{" "}
                            {(deidReport.attribute_metadata_columns || []).length
                                ? deidReport.attribute_metadata_columns.join(", ")
                                : "none recorded for this batch"}
                            . This is not a raw-vs-transformed data comparison.
                        </p>
                    ) : null}
                    {am ? (
                        <div className="prepare-grid-2" style={{ marginTop: 8 }}>
                            <div className="core-clean-report">
                                <strong>Before de-ID</strong>
                                <pre className="prepare-help step4-meta-pre">
                                    {JSON.stringify(am.before, null, 2)}
                                </pre>
                            </div>
                            <div className="core-clean-report">
                                <strong>After de-ID</strong>
                                <pre className="prepare-help step4-meta-pre">
                                    {JSON.stringify(am.after, null, 2)}
                                </pre>
                            </div>
                        </div>
                    ) : null}
                </div>

                <div className="step4-card">
                    <h5>D. Files for Next Steps</h5>
                    <button
                        type="button"
                        className="linkish"
                        onClick={() =>
                            this.setState({ step4ArtifactsOpen: !step4ArtifactsOpen })
                        }
                    >
                        {step4ArtifactsOpen ? "Hide file list" : "Show file list"}
                    </button>
                    {step4ArtifactsOpen ? (
                        <ul className="step4-stat-list" style={{ marginTop: 8 }}>
                            <li>structured_left.csv</li>
                            <li>right_text_no_id_shuffled.csv</li>
                            <li>text_attribute_matrix_no_id.csv</li>
                            <li>gold_mapping_hidden.csv</li>
                            <li>deid_shuffle_meta.json</li>
                            {deidReport.out_dir ? (
                                <li className="prepare-help">{deidReport.out_dir}</li>
                            ) : null}
                        </ul>
                    ) : null}
                </div>

                <div className="prepare-actions" style={{ marginTop: 12 }}>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.loadDeidReport}
                        disabled={this.state.busy}
                    >
                        Refresh Report
                    </button>
                    <button
                        type="button"
                        className="styled-button btn-core-clean"
                        onClick={this.nextStep}
                        disabled={!this.state.shuffleDone}
                    >
                        Next
                    </button>
                </div>
            </div>
        );
    }

    renderShuffleStep() {
        const sub = this.state.step4Sub || 1;
        let body = null;
        if (sub === 1) body = this.renderStep4SelectTextRun();
        else if (sub === 2) body = this.renderStep4SelectBatch();
        else if (sub === 3) body = this.renderStep4BuildBatch();
        else if (sub === 4) body = this.renderStep4StripShuffle();
        else body = this.renderStep4Report();

        return (
            <div className="prepare-step4">
                <h4 className="prepare-section-title">
                    Step 4 — Closed-world Batch De-ID &amp; Shuffle
                </h4>
                <p className="prepare-note">
                    Step 4 prepares the matching benchmark. The generated texts still know their
                    original entity_id, so this step removes entity IDs, assigns{" "}
                    <code>anonymous_text_id</code>, and shuffles the right-side text records. The
                    matcher in Step 5 will only see anonymous text descriptions. Extracted text
                    attributes are kept as hidden metadata for Step 6, but are not used during
                    matching.
                </p>
                <p className="prepare-help step4-chain">
                    selected text run + core-cleaned structured pool + batch size / seed →
                    sampled structured_left → joined generated texts by entity_id → anonymous
                    right_text_no_id_shuffled → hidden gold + anonymous text metadata
                </p>

                <div className="step4-layout">
                    {this.renderStep4Rail()}
                    <div className="step4-panel">
                        <h5 className="prepare-step2-subtitle">
                            {(STEP4_SUBS.find((s) => s.id === sub) || {}).title || `Step ${sub}`}
                        </h5>
                        {body}
                    </div>
                </div>
            </div>
        );
    }

    renderTextGeneration() {
        const {
            textForm,
            customAspectInput,
            lastTaskId,
            textGenProgress,
            softAspectCatalog,
            softAspectDetails,
            softAspectScenario,
            softAspectsBusy,
            softAspectsError,
            softAspectsSource,
            profileBusy,
            profileHash,
            textGenEstimate,
        } = this.state;
        const allAspects = Array.from(
            new Set([...(softAspectCatalog || []), ...(textForm.softAspects || [])])
        );

        return (
            <div className="prepare-step3">
                {this.renderDupDialog()}
                {this.renderDeleteConfirmDialog()}
                <h4 className="prepare-section-title">
                    Step 3 — LLM Text Generation &amp; Text Attribute Extraction
                </h4>
                <p className="prepare-note">
                    Stage 1 uses an <strong>LLM</strong> to write field-conditioned listing texts
                    (hard + soft clues; v4 plan). Stage 2 extracts a{" "}
                    <strong>text-side sparse attribute matrix</strong> (NA allowed, no prior fill).
                    Soft aspects are schema-profiled (evidence vs synthetic) before generation.
                    Progress is in the Tasks panel.
                </p>

                <h5 className="prepare-step2-subtitle">A. Configure &amp; Generate</h5>
                <div className="tg-grid" ref={this.tgGridRef}>
                    <div className="tg-block tg-coverage-seed">
                        <div className="tg-inline">
                            <div className="prepare-field">
                                <label>Coverage</label>
                                <div className="tg-coverage-row">
                                    <select
                                        value={textForm.coverage}
                                        onChange={(e) =>
                                            this.setState({
                                                textForm: {
                                                    ...textForm,
                                                    coverage: parseFloat(e.target.value),
                                                },
                                            })
                                        }
                                    >
                                        <option value={0.5}>50%</option>
                                        <option value={0.7}>70% (default)</option>
                                        <option value={0.9}>90%</option>
                                        <option value={1}>100%</option>
                                    </select>
                                    {textGenEstimate ? (
                                        <span
                                            className="tg-coverage-estimate"
                                            title={
                                                textGenEstimate.calibration &&
                                                textGenEstimate.calibration.source === "history"
                                                    ? `Calibrated from recent runs: ${(
                                                          textGenEstimate.calibration.runs || []
                                                      ).join(", ")}`
                                                    : "No previous LLM run to calibrate from — default throughput used."
                                            }
                                        >
                                            <strong>
                                                {Number(textGenEstimate.text_count).toLocaleString()}
                                                {" / "}
                                                {Number(textGenEstimate.pool_rows).toLocaleString()}
                                            </strong>{" "}
                                            texts · est.{" "}
                                            {this.formatEstimateDuration(
                                                textGenEstimate.seconds_total
                                            )}
                                        </span>
                                    ) : null}
                                </div>
                                <p className="prepare-help">
                                    Share of entities that get a text description. Defaults to 70%
                                    to mimic incomplete real-world listings. Time estimate accounts
                                    for soft clues per text and hard clue density.
                                </p>
                            </div>
                            <div className="prepare-field">
                                <label>Seed</label>
                                <input
                                    type="number"
                                    value={textForm.seed}
                                    onChange={(e) =>
                                        this.setState({
                                            textForm: {
                                                ...textForm,
                                                seed: parseInt(e.target.value, 10) || 42,
                                            },
                                        })
                                    }
                                />
                                <p className="prepare-help">
                                    Makes coverage sampling and soft-clue draws reproducible.
                                </p>
                            </div>
                        </div>
                    </div>

                    <div className="tg-block tg-soft-select">
                        <div className="prepare-field">
                            <label>
                                Focus soft clues
                                <span className="prepare-help" style={{ marginLeft: 8 }}>
                                    ({(textForm.softAspects || []).length}/4–8)
                                </span>
                            </label>
                            {softAspectScenario && !softAspectsBusy ? (
                                <p className="prepare-help soft-aspect-scenario">
                                    Detected scenario: <strong>{softAspectScenario}</strong>
                                    {softAspectsSource === "llm"
                                        ? " · LLM suggestions (excluding structured fields)"
                                        : softAspectsSource === "fallback"
                                          ? " · generic fallback"
                                          : ""}
                                </p>
                            ) : null}
                            {softAspectsBusy ? (
                                <div className="soft-aspects-loading" aria-live="polite">
                                    <span className="soft-aspects-spinner" aria-hidden="true" />
                                    <span>LLM is loading recommended soft clues…</span>
                                </div>
                            ) : null}
                            {softAspectsError ? (
                                <p className="prepare-error" style={{ marginTop: 6 }}>
                                    {softAspectsError}
                                </p>
                            ) : null}
                            {!softAspectsBusy ? (
                                <div className="aspect-grid">
                                    {allAspects.map((a) => {
                                        const detail =
                                            (softAspectDetails && softAspectDetails[a]) || {};
                                        const tip = detail.description || detail.rationale || "";
                                        return (
                                            <label key={a} title={tip || a}>
                                                <input
                                                    type="checkbox"
                                                    checked={(textForm.softAspects || []).includes(
                                                        a
                                                    )}
                                                    onChange={() => this.toggleAspect(a)}
                                                />{" "}
                                                <span className="soft-aspect-name">{a}</span>
                                            </label>
                                        );
                                    })}
                                </div>
                            ) : null}
                            {profileBusy ? (
                                <p className="prepare-help" style={{ marginTop: 6 }}>
                                    Confirming aspect profiles (evidence / synthetic)…
                                </p>
                            ) : profileHash ? (
                                <p className="prepare-help" style={{ marginTop: 6 }}>
                                    Profile version: <code>{profileHash}</code>
                                </p>
                            ) : null}
                            <div className="custom-aspect-row">
                                <input
                                    type="text"
                                    placeholder="Add custom aspect, e.g. quietness"
                                    value={customAspectInput}
                                    disabled={softAspectsBusy}
                                    onChange={(e) =>
                                        this.setState({ customAspectInput: e.target.value })
                                    }
                                    onKeyDown={(e) => {
                                        if (e.key === "Enter") {
                                            e.preventDefault();
                                            this.addCustomAspect();
                                        }
                                    }}
                                />
                                <button
                                    type="button"
                                    onClick={this.addCustomAspect}
                                    disabled={softAspectsBusy}
                                >
                                    Add
                                </button>
                                <button
                                    type="button"
                                    className="styled-button"
                                    onClick={() =>
                                        this.setState({ softAspectsSource: "pending" }, () =>
                                            this.loadSoftAspectSuggestions(true)
                                        )
                                    }
                                    disabled={softAspectsBusy}
                                    title="Re-run LLM soft-clue suggestions"
                                >
                                    Re-suggest
                                </button>
                            </div>
                            <p className="prepare-help">
                                Soft clues are qualitative angles for generated text — not copies
                                of structured columns already in the table. Select 4–8. Background
                                aspects may still appear via Focus priority ratio below.
                            </p>
                            <label style={{ marginTop: 10, display: "block" }}>
                                Focus priority ratio:{" "}
                                <strong>
                                    {Math.round(
                                        Number(textForm.focusRatio != null ? textForm.focusRatio : 0.8) *
                                            100
                                    )}
                                    %
                                </strong>
                            </label>
                            <input
                                type="range"
                                min={0}
                                max={100}
                                step={5}
                                value={Math.round(
                                    Number(textForm.focusRatio != null ? textForm.focusRatio : 0.8) *
                                        100
                                )}
                                onChange={(e) =>
                                    this.setState({
                                        textForm: {
                                            ...textForm,
                                            focusRatio: Number(e.target.value) / 100,
                                        },
                                    })
                                }
                                style={{ width: "100%", maxWidth: 360 }}
                            />
                            <p className="prepare-help">
                                100% = only Focus soft clues (no background). Default 80% =
                                mostly Focus, ~20% background for diversity.
                            </p>
                        </div>
                    </div>

                    <div className="tg-block tg-clue-config">
                        <div className="prepare-field">
                            <label>Hard clue density</label>
                            <select
                                value={textForm.hardDensity}
                                onChange={(e) =>
                                    this.setState({
                                        textForm: {
                                            ...textForm,
                                            hardDensity: e.target.value,
                                        },
                                    })
                                }
                            >
                                <option value="low">Low</option>
                                <option value="medium">Medium</option>
                                <option value="high">High</option>
                            </select>
                            <p className="prepare-help">
                                How many structured facts from this dataset&apos;s own fields appear in
                                each text to help later matching. No entity IDs or exact unique codes.
                            </p>
                        </div>
                        <div className="prepare-field">
                            <label>Soft clues per text</label>
                            <select
                                value={textForm.softPerText}
                                onChange={(e) =>
                                    this.setState({
                                        textForm: {
                                            ...textForm,
                                            softPerText: e.target.value,
                                        },
                                    })
                                }
                            >
                                <option value="1-2">Short (1–2)</option>
                                <option value="1-4">Balanced / random (1–4)</option>
                                <option value="2-4">Rich (2–4)</option>
                            </select>
                            <p className="prepare-help">
                                How many evaluation angles each text mentions. Each text includes
                                at least one Focus aspect; remaining slots follow Focus priority
                                ratio (Focus vs background).
                            </p>
                        </div>
                    </div>
                </div>

                {lastTaskId ? (
                    <div className="step3-quality-verdict is-progress">
                        <div className="step3-quality-verdict-label">
                            Last task: <code>{lastTaskId}</code> — see Tasks panel for Stage 1 /
                            Stage 2 logs.
                        </div>
                        {textGenProgress ? (
                            <p className="prepare-help">
                                {textGenProgress.total > 0
                                    ? `Generated ${textGenProgress.current}/${textGenProgress.total}`
                                    : textGenProgress.message ||
                                      (this.state.busy
                                          ? "Planning / waiting for LLM progress…"
                                          : "")}
                                {textGenProgress.total > 0 &&
                                textGenProgress.status !== "completed" &&
                                textGenProgress.status !== "failed"
                                    ? textGenProgress.etaMinutes == null
                                        ? ", computing ETA…"
                                        : textGenProgress.etaMinutes <= 0.5
                                          ? ", finishing soon"
                                          : `, ETA ~${Math.max(
                                                1,
                                                Math.ceil(textGenProgress.etaMinutes)
                                            )} min`
                                    : null}
                                {textGenProgress.status === "completed"
                                    ? " (done)"
                                    : null}
                                {textGenProgress.status === "failed"
                                    ? ` (failed${
                                          textGenProgress.message
                                              ? `: ${textGenProgress.message}`
                                              : ""
                                      })`
                                    : null}
                            </p>
                        ) : null}
                    </div>
                ) : null}

                <div className="prepare-actions">
                    {(() => {
                        const resumableRun = this.findResumableTextRun();
                        if (!resumableRun) return null;
                        const ckpt =
                            resumableRun.resumable && resumableRun.checkpoint_done
                                ? ` (${Number(resumableRun.checkpoint_done).toLocaleString()}${
                                      resumableRun.checkpoint_total
                                          ? ` / ${Number(
                                                resumableRun.checkpoint_total
                                            ).toLocaleString()}`
                                          : ""
                                  })`
                                : "";
                        return (
                            <button
                                type="button"
                                className="styled-button"
                                onClick={() => this.resumeTextRun(resumableRun)}
                                disabled={this.state.busy || profileBusy}
                                title={resumableRun.run_id}
                            >
                                Continue generation{ckpt}
                            </button>
                        );
                    })()}
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.startTextTask}
                        disabled={
                            this.state.busy ||
                            profileBusy ||
                            !(textForm.softAspects && textForm.softAspects.length >= 4)
                        }
                    >
                        Generate &amp; Extract Text Attributes
                    </button>
                    <button
                        type="button"
                        className="styled-button btn-stop"
                        onClick={this.stopTextTask}
                        disabled={
                            !lastTaskId ||
                            !(
                                this.state.busy ||
                                (textGenProgress &&
                                    ["running", "pending"].includes(
                                        textGenProgress.status
                                    ))
                            )
                        }
                    >
                        Stop
                    </button>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.loadTextPreview}
                        disabled={this.state.busy}
                    >
                        Refresh preview
                    </button>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.nextStep}
                        disabled={!this.state.textReady}
                    >
                        Next
                    </button>
                </div>

                {this.renderExistingTextRuns()}
                {this.renderTextPreviewPanels()}
            </div>
        );
    }

    renderStep3ReportPlaceholder() {
        return (
            <div className="step3-quality-verdict is-placeholder">
                <div className="step3-quality-verdict-label">Reports unavailable</div>
                <p className="prepare-help">
                    Please select a suitable version in E to display the corresponding report.
                </p>
            </div>
        );
    }

    renderTextPreviewPanels() {
        const prev = this.state.textPreview;
        const hasSelection = !!this.state.selectedTextRunId;
        if (!prev || !hasSelection) {
            return (
                <div className="step3-preview">
                    <h5 className="prepare-step2-subtitle">B. Generated Text Preview</h5>
                    {this.renderStep3ReportPlaceholder()}
                    <h5 className="prepare-step2-subtitle">C. Text-side Sparse Attribute Matrix</h5>
                    {this.renderStep3ReportPlaceholder()}
                    <h5 className="prepare-step2-subtitle">D. Aspect Coverage Summary</h5>
                    {this.renderStep3ReportPlaceholder()}
                </div>
            );
        }
        const report = prev.extraction_report || {};
        const attrs = report.attributes || {};
        const samples = prev.sample_texts || [];
        const matrix = prev.matrix_sample || [];
        const scoreKeys = matrix.length
            ? Object.keys(matrix[0]).filter((k) => k.endsWith("_score"))
            : [];

        const boxStyle = this.state.step3BoxH
            ? { height: this.state.step3BoxH }
            : undefined;

        return (
            <div className="step3-preview">
                <h5 className="prepare-step2-subtitle">B. Generated Text Preview</h5>
                <div className="el-attr-scroll step3-table-box" style={boxStyle}>
                    <table className="el-attr-table step3-text-preview-table">
                        <colgroup>
                            <col style={{ width: "16.67%" }} />
                            <col style={{ width: "50%" }} />
                            <col style={{ width: "16.67%" }} />
                            <col style={{ width: "16.66%" }} />
                        </colgroup>
                        <thead>
                            <tr>
                                <th>entity_id</th>
                                <th>generated_text</th>
                                <th>hard clues</th>
                                <th>soft clues</th>
                            </tr>
                        </thead>
                        <tbody>
                            {samples.slice(0, 8).map((r, i) => (
                                <tr key={i}>
                                    <td>{r.entity_id}</td>
                                    <td className="step3-text-cell">
                                        {String(
                                            r.generated_text || r.description_text || ""
                                        )}
                                    </td>
                                    <td>
                                        {this.renderClueList(
                                            r.hard_clues_used || r.listing_clues
                                        )}
                                    </td>
                                    <td>
                                        {this.renderClueList(
                                            r.soft_clues_used || r.aspects
                                        )}
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>

                <h5 className="prepare-step2-subtitle">C. Text-side Sparse Attribute Matrix</h5>
                <p className="prepare-help">
                    Empty cells mean the aspect was not mentioned or could not be confidently
                    extracted — not filled in Prepare Data.
                </p>
                {matrix.length ? (
                    <div className="el-attr-scroll step3-table-box" style={boxStyle}>
                        <table className="el-attr-table">
                            <thead>
                                <tr>
                                    <th>entity_id</th>
                                    {scoreKeys.map((k) => (
                                        <th key={k}>{k.replace("_score", "")}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {matrix.slice(0, 12).map((r, i) => (
                                    <tr key={i}>
                                        <td>{r.entity_id}</td>
                                        {scoreKeys.map((k) => (
                                            <td key={k}>
                                                {r[k] == null || r[k] === ""
                                                    ? ""
                                                    : Number(r[k]).toFixed(2)}
                                            </td>
                                        ))}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                ) : (
                    <p className="prepare-help">Sparse matrix not generated yet.</p>
                )}

                <h5 className="prepare-step2-subtitle">D. Aspect Coverage Summary</h5>
                <p className="prepare-help">
                    Text-attribute extraction summary: coverage / avg confidence / low-conf /
                    evidence / source per attribute. Green headers = Focus; gray = background. Extraction quality table, not generation-constraint validation (see
                    F）。
                </p>
                <div className="el-attr-scroll step3-coverage-box">
                    <table className="el-attr-table step3-coverage-table">
                        <thead>
                            <tr>
                                <th className="step3-metric-head">metric</th>
                                {(scoreKeys.length
                                    ? scoreKeys
                                    : Object.keys(attrs)
                                ).map((k) => {
                                    const meta = this.coverageColumnMeta(k);
                                    return (
                                        <th key={k} className={meta.className}>
                                            {meta.label}
                                            {meta.source ? (
                                                <div className="prepare-help" style={{ fontSize: 11 }}>
                                                    {meta.source}
                                                </div>
                                            ) : null}
                                        </th>
                                    );
                                })}
                            </tr>
                        </thead>
                        <tbody>
                            {[
                                {
                                    key: "coverage",
                                    label: "coverage",
                                    render: (a) =>
                                        a.coverage != null
                                            ? `${(Number(a.coverage) * 100).toFixed(1)}%`
                                            : "",
                                },
                                {
                                    key: "avg_confidence",
                                    label: "avg confidence",
                                    render: (a) =>
                                        a.avg_confidence != null ? a.avg_confidence : "",
                                },
                                {
                                    key: "observed",
                                    label: "observed",
                                    render: (a) =>
                                        a.observed_count != null ? a.observed_count : "",
                                },
                                {
                                    key: "low_confidence",
                                    label: "low-conf",
                                    render: (a) =>
                                        a.low_confidence_count != null
                                            ? a.low_confidence_count
                                            : "",
                                },
                                {
                                    key: "evidence",
                                    label: "evidence",
                                    render: (a) => {
                                        const ex =
                                            (a.evidence_examples && a.evidence_examples[0]) ||
                                            null;
                                        return ex && ex.evidence
                                            ? String(ex.evidence).slice(0, 48)
                                            : "";
                                    },
                                },
                            ].map((row) => (
                                <tr key={row.key}>
                                    <th scope="row" className="step3-metric-head">
                                        {row.label}
                                    </th>
                                    {(scoreKeys.length
                                        ? scoreKeys
                                        : Object.keys(attrs)
                                    ).map((k) => {
                                        const attrKey = String(k).replace(/_score$/, "");
                                        return (
                                            <td key={k}>
                                                {row.render(attrs[attrKey] || attrs[k] || {})}
                                            </td>
                                        );
                                    })}
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>

                {this.renderGenerationVerification(prev)}
            </div>
        );
    }

    verificationMode(v, prev) {
        const gm = (prev && prev.generation_meta) || {};
        const mode = String((v && v.generation_mode) || gm.generation_mode || "").toLowerCase();
        if (mode === "vehicle" || mode === "generic") return mode;
        const add = ((v && v.hard_clue_coverage) || {}).additional_hard_clues || {};
        return ["mileage_band", "engine_size", "mpg_band"].some((k) => Number(add[k] || 0) > 0)
            ? "vehicle"
            : "generic";
    }

    buildMatchingReadinessFallback(v, avgHard, isVehicle) {
        const hard = v.hard_clue_coverage || {};
        const add = hard.additional_hard_clues || {};
        if (isVehicle) {
            const mile = Number(add.mileage_band != null ? add.mileage_band : hard.mileage_band || 0);
            const price = Number(add.price_band != null ? add.price_band : hard.price_band || 0);
            const engine = Number(add.engine_size != null ? add.engine_size : hard.engine_size || 0);
            let status = "good";
            let label = "Good";
            if (avgHard < 1.2 || (mile < 0.4 && price < 0.4)) {
                status = "weak";
                label = "Weak";
            } else if (avgHard > 4.5 || hard.status === "warning" || mile < 0.55 || price < 0.55) {
                status = "warning";
                label = avgHard > 4.5 ? "Usable, but dense" : "Usable, with gaps";
            }
            const issues = [];
            ["tax_band", "mpg_band", "running_cost"].forEach((k) => {
                const c = Number(add[k] != null ? add[k] : hard[k] || 0);
                if (c < 0.35) {
                    issues.push(`${k} coverage is low; limited help distinguishing near-duplicate vehicles.`);
                }
            });
            return {
                status,
                label,
                why: [
                    `Each text averages ${avgHard} additional hard clue(s).`,
                    "model / year / fuel / transmission appear stably in the opener.",
                    `mileage_band coverage ${Math.round(mile * 100)}%, price_band coverage ${Math.round(
                        price * 100
                    )}%.`,
                    `engine_size coverage ${Math.round(engine * 100)}%; useful as an auxiliary clue.`,
                ],
                potential_issues: issues,
                recommendation:
                    status === "weak"
                        ? "Raise hard density or mileage/price clue sampling before Step 4/5."
                        : status === "warning"
                          ? "Current config can enter Step 4/5. If Step 5 still has many near-duplicate mismatches, raise hard density or mileage/price clue rates."
                          : "Current config can proceed to Step 4/5.",
            };
        }
        const used = Object.keys(add)
            .map((k) => [k, Number(add[k] || 0)])
            .filter(([, c]) => c > 0)
            .sort((a, b) => b[1] - a[1]);
        const best = used.length ? used[0][1] : 0;
        let status = "good";
        let label = "Good";
        if (avgHard < 1.0 || !used.length) {
            status = "weak";
            label = "Weak";
        } else if (avgHard > 4.5) {
            status = "warning";
            label = "Usable, but dense";
        } else if (hard.status === "warning" || used.length < 2 || best < 0.3) {
            status = "warning";
            label = "Usable, with gaps";
        }
        const topLine =
            used
                .slice(0, 5)
                .map(([k, c]) => `${k} ${Math.round(c * 100)}%`)
                .join(", ") || "none";
        return {
            status,
            label,
            why: [
                `Each text averages ${avgHard} structured hard clue(s) drawn from this dataset's own fields.`,
                `${used.length} distinct hard-clue field(s) appear across texts: ${topLine}.`,
                "No domain-specific opener is required; entity identity comes from the dataset's included columns.",
            ],
            potential_issues: used
                .filter(([, c]) => c < 0.15)
                .slice(0, 3)
                .map(
                    ([k, c]) =>
                        `${k} appears in only ${Math.round(c * 100)}% of texts; limited help distinguishing near-duplicate entities.`
                ),
            recommendation:
                status === "weak"
                    ? "Raise hard clue density before Step 4/5 so each text carries more distinguishing structured facts."
                    : status === "warning"
                      ? "Current config can enter Step 4/5. If Step 5 still has many near-duplicate mismatches, raise hard clue density."
                      : "Current config can proceed to Step 4/5.",
        };
    }

    buildTextRunQualityFallback(v) {
        const focusCheck = v.focus_coverage_check || {};
        const ratio = v.focus_background_ratio || {};
        const soft = Array.isArray(v.soft_clue_distribution)
            ? v.soft_clue_distribution
            : [];
        const hard = v.hard_clue_coverage || {};
        const avgHard =
            hard.avg_additional_hard_clues_per_text != null
                ? Number(hard.avg_additional_hard_clues_per_text)
                : Number(hard.avg_hard_clues_per_text || 0);
        const matching = this.buildMatchingReadinessFallback(
            v,
            avgHard,
            this.verificationMode(v, this.state.textPreview) === "vehicle"
        );
        const matchStatus = matching.status;
        const selected = Number(focusCheck.focus_aspects_selected || 0);
        const observed = Number(focusCheck.focus_aspects_observed || 0);
        const actualFr = ratio.actual_focus_ratio != null ? Number(ratio.actual_focus_ratio) : null;
        const configuredFr =
            ratio.configured_focus_ratio != null ? Number(ratio.configured_focus_ratio) : 0.8;
        const delta =
            ratio.ratio_delta_signed != null
                ? Number(ratio.ratio_delta_signed)
                : actualFr != null
                  ? actualFr - configuredFr
                  : null;
        const distStatus = ratio.status || "pass";

        const focusRows = soft.filter((r) => r.source === "focus");
        const bgRows = soft.filter((r) => r.source === "background");
        const strong = focusRows.filter((r) => Number(r.coverage || 0) >= 0.35).slice(0, 5);
        let attrStatus = "good";
        let attrLabel = "Good for focus attributes";
        if (selected && observed < selected) {
            attrStatus = "weak";
            attrLabel = "Incomplete focus coverage";
        } else if (strong.length < 3) {
            attrStatus = "warning";
            attrLabel = "Focus present, coverage uneven";
        }

        let verdictKey = "usable";
        let verdictLabel = "Usable";
        let verdictSummary =
            "This text run can proceed to Step 4/5. Hard clues are sufficient, focus coverage is good, and focus/background mix is within tolerance.";
        if (matchStatus === "weak" || attrStatus === "weak" || distStatus === "fail") {
            verdictKey = "rerun_recommended";
            verdictLabel = "Rerun recommended";
            verdictSummary =
                "This text run has weak hard clues or incomplete focus coverage. Adjust parameters and re-run before Step 4/5.";
        } else if (
            matchStatus === "warning" ||
            attrStatus === "warning" ||
            distStatus === "warning"
        ) {
            verdictKey = "usable_with_warning";
            if (distStatus === "warning" && delta != null && delta > 0) {
                verdictLabel = "Usable, with minor focus skew";
                verdictSummary = `This text run can proceed to Step 4/5. Texts include enough hard clues for entity matching; ${
                    selected && observed === selected ? "all focus aspects are covered; " : ""
                }but actual focus share is ${Math.round(
                    (actualFr || 0) * 100
                )}%, above the configured ${Math.round(
                    configuredFr * 100
                )}%, so texts lean slightly toward focus aspects and background aspects are sparser.`;
            } else {
                verdictLabel = "Usable, with warnings";
                verdictSummary =
                    "This text run can proceed to Step 4/5. Some clue/attribute coverage gaps remain — watch them in later steps.";
            }
        }

        const distLabel =
            distStatus === "pass"
                ? "Within tolerance"
                : distStatus === "fail"
                  ? "Constraint violated"
                  : delta != null && delta > 0
                    ? "Focus is stronger than configured"
                    : "Focus is weaker than configured";

        return {
            overall_verdict: {
                key: verdictKey,
                label: verdictLabel,
                summary: verdictSummary,
            },
            matching_readiness: matching,
            attribute_readiness: {
                status: attrStatus,
                label: attrLabel,
                strong_attributes: strong.map(
                    (r) => `${r.aspect}: ${(Number(r.coverage) * 100).toFixed(1)}%`
                ),
                sparse_attributes: bgRows.slice(0, 4).map(
                    (r) => `${r.aspect}: ${(Number(r.coverage) * 100).toFixed(1)}%`
                ),
                interpretation: `This generation is best suited to enhance ${
                    strong.length
                        ? strong.map((r) => r.aspect).join(", ")
                        : "observed focus attributes"
                }; background attributes are display-only and should not enter Query Config by default.`,
                recommendation:
                    attrStatus === "weak"
                        ? "Some focus aspects are missing — check soft-clue config and re-run before Step 6."
                        : "Focus attributes are good enhancement candidates; background should not enter Query Config by default.",
                focus_observed: selected ? `${observed} / ${selected}` : "—",
            },
            focus_distribution: {
                status: distStatus,
                label: distLabel,
                configured_focus_ratio: configuredFr,
                actual_focus_ratio: actualFr,
                actual_background_ratio: ratio.actual_background_ratio,
                tolerance: ratio.tolerance != null ? Number(ratio.tolerance) : 0.08,
                ratio_delta_signed: delta,
                meaning:
                    distStatus === "pass"
                        ? "Actual focus share is close to config. Focus/background opportunity roughly matches the setting."
                        : delta != null && delta > 0
                          ? "Texts concentrate more on focus aspects than expected — higher focus coverage, less background opportunity."
                          : "Actual focus share is below config; background took more space and focus attributes may be thinner than expected.",
                suggested_action:
                    distStatus === "pass"
                        ? "Keep this run and continue to Step 4/5."
                        : delta != null && delta > 0
                          ? "To emphasize focus attributes: keep this run. For more balanced background: lower focus priority to 70% or raise soft clues per text."
                          : "To emphasize focus attributes, raise focus priority or reduce background sampling in soft clues per text.",
            },
        };
    }

    renderGenerationVerification(prev) {
        const v = (prev && prev.generation_verification_report) || null;
        if (!v) {
            return (
                <React.Fragment>
                    <h5 className="prepare-step2-subtitle">
                        F. Text Run Quality Check
</h5>
                    <p className="prepare-help">
                        Judge whether this text batch can support later matching and attribute enhancement. Conclusions appear after Generate &amp;
                        Extract completes.
                    </p>
                </React.Fragment>
            );
        }
        // Prefer English UI copy: rebuild when stored report still has Chinese.
        const qcStored = v.quality_check;
        const qcBlob = JSON.stringify(qcStored || {});
        const qcNeedsEnglish =
            !qcStored || /[\u4e00-\u9fff]/.test(qcBlob);
        const qc = qcNeedsEnglish
            ? this.buildTextRunQualityFallback(v)
            : qcStored;
        const overall = qc.overall_verdict || {};
        const match = qc.matching_readiness || {};
        const attr = qc.attribute_readiness || {};
        const dist = qc.focus_distribution || {};
        const hard = v.hard_clue_coverage || {};
        const opener = hard.opener_clues || {};
        const additional = hard.additional_hard_clues || {};
        const focusCheck = v.focus_coverage_check || {};
        const ratio = v.focus_background_ratio || {};
        const executor = v.executor || prev.executor || "llm";
        const techOpen = !!this.state.step3TechDetailsOpen;
        const pct1 = (x) =>
            x == null || x === "" ? "—" : `${(Number(x) * 100).toFixed(1)}%`;
        const pct0 = (x) =>
            x == null || x === "" ? "—" : `${Math.round(Number(x) * 100)}%`;
        const statusClass = (s) => {
            const k = String(s || "pass").toLowerCase();
            if (k === "good" || k === "pass" || k === "usable") return "is-pass";
            if (k === "weak" || k === "fail" || k === "rerun_recommended") return "is-fail";
            return "is-warning";
        };
        const isVehicle = this.verificationMode(v, prev) === "vehicle";
        const openerLine = isVehicle
            ? ["model", "year", "fuel", "transmission"]
                  .map((k) => `${k} ${pct0(opener[k] != null ? opener[k] : hard[k])}`)
                  .join(" · ")
            : "";
        const addLine =
            Object.keys(additional)
                .sort((a, b) => Number(additional[b] || 0) - Number(additional[a] || 0))
                .map((k) => `${k} ${pct0(additional[k])}`)
                .join(" · ") || "—";
        const softTop = (Array.isArray(v.soft_clue_distribution)
            ? v.soft_clue_distribution
            : []
        )
            .slice(0, 8)
            .map((r) => `${r.aspect} ${pct1(r.coverage)} (${r.source})`)
            .join(" · ");

        return (
            <React.Fragment>
                <h5 className="prepare-step2-subtitle">
                    F. Text Run Quality Check
</h5>
                <p className="prepare-meta-line">
                    Executor: <code>{executor}</code> · Reason source:{" "}
                    <code>{v.reason_source || "heuristic"}</code>
                    {" · "}aspect details in D; conclusions for downstream use here
                </p>

                <div
                    className={`step3-quality-verdict is-${overall.key || "usable"}`}
                >
                    <div className="step3-quality-verdict-label">
                        Overall verdict:{" "}
                        <span className={`verify-status ${statusClass(overall.key)}`}>
                            {overall.label || "—"}
                        </span>
                    </div>
                    <p className="prepare-help">{overall.summary || "—"}</p>
                </div>

                <div className="step3-verify-grid step3-quality-grid">
                    <div className="step3-verify-card step3-quality-card">
                        <h6>1. Matching Readiness</h6>
                        <p className="prepare-help">
                            Status:{" "}
                            <span className={`verify-status ${statusClass(match.status)}`}>
                                {match.label || match.status || "—"}
                            </span>
                        </p>
                        {(match.why || []).length ? (
                            <ul className="step3-quality-list">
                                {match.why.map((line, i) => (
                                    <li key={`mw-${i}`}>{line}</li>
                                ))}
                            </ul>
                        ) : null}
                        {(match.potential_issues || []).length ? (
                            <p className="prepare-help">
                                <strong>Potential issue:</strong>
                                <br />
                                {(match.potential_issues || []).join(" ")}
                            </p>
                        ) : null}
                        <p className="prepare-help">
                            <strong>Recommendation:</strong> {match.recommendation || "—"}
                        </p>
                    </div>

                    <div className="step3-verify-card step3-quality-card">
                        <h6>2. Attribute Readiness</h6>
                        <p className="prepare-help">
                            Status:{" "}
                            <span className={`verify-status ${statusClass(attr.status)}`}>
                                {attr.label || attr.status || "—"}
                            </span>
                            <br />
                            Focus observed: {attr.focus_observed || "—"}
                        </p>
                        {(attr.strong_attributes || []).length ? (
                            <p className="prepare-help">
                                <strong>Strong attributes:</strong>
                                <br />
                                {(attr.strong_attributes || []).join(" · ")}
                            </p>
                        ) : null}
                        {(attr.sparse_attributes || []).length ? (
                            <p className="prepare-help">
                                <strong>Sparse attributes:</strong>
                                <br />
                                {(attr.sparse_attributes || []).join(" · ")}
                            </p>
                        ) : null}
                        <p className="prepare-help">{attr.interpretation || ""}</p>
                        <p className="prepare-help">
                            <strong>Recommendation:</strong> {attr.recommendation || "—"}
                        </p>
                    </div>

                    <div className="step3-verify-card step3-quality-card">
                        <h6>3. Focus Distribution</h6>
                        <p className="prepare-help">
                            Status:{" "}
                            <span className={`verify-status ${statusClass(dist.status)}`}>
                                {dist.label || dist.status || "—"}
                            </span>
                            <br />
                            Configured focus share: {pct0(dist.configured_focus_ratio)}
                            <br />
                            Actual focus share: {pct1(dist.actual_focus_ratio)}
                            <br />
                            Tolerance: ±
                            {Math.round(Number(dist.tolerance != null ? dist.tolerance : 0.08) * 100)}
                            %
                        </p>
                        <p className="prepare-help">
                            <strong>Meaning:</strong> {dist.meaning || "—"}
                        </p>
                        <p className="prepare-help">
                            <strong>Suggested action:</strong> {dist.suggested_action || "—"}
                        </p>
                    </div>
                </div>

                <button
                    type="button"
                    className="prepare-linkish step3-tech-toggle"
                    onClick={() =>
                        this.setState({ step3TechDetailsOpen: !techOpen })
                    }
                >
                    {techOpen ? "▾" : "▸"} Technical Details
                </button>
                {techOpen ? (
                    <div className="step3-tech-details">
                        <p className="prepare-help">
                            <strong>Hard density:</strong> {v.hard_clue_density || "—"}
                            {" · "}
                            <strong>Avg additional hard clues / text:</strong>{" "}
                            {hard.avg_additional_hard_clues_per_text != null
                                ? hard.avg_additional_hard_clues_per_text
                                : hard.avg_hard_clues_per_text != null
                                  ? hard.avg_hard_clues_per_text
                                  : "—"}
                        </p>
                        {isVehicle ? (
                            <p className="prepare-help">
                                <strong>Opener clue coverage:</strong> {openerLine}
                            </p>
                        ) : null}
                        <p className="prepare-help">
                            <strong>
                                {isVehicle ? "Additional hard clue coverage:" : "Hard clue coverage:"}
                            </strong>{" "}
                            {addLine}
                        </p>
                        <p className="prepare-help">
                            <strong>Focus / background ratio:</strong> focus{" "}
                            {pct1(ratio.actual_focus_ratio)} · background{" "}
                            {pct1(ratio.actual_background_ratio)} · configured{" "}
                            {pct0(ratio.configured_focus_ratio)}
                        </p>
                        <p className="prepare-help">
                            <strong>Top aspects:</strong>{" "}
                            {focusCheck.top_focus_aspect
                                ? `focus ${focusCheck.top_focus_aspect} ${pct1(
                                      focusCheck.top_focus_coverage
                                  )}`
                                : "—"}
                            {" · "}
                            {focusCheck.top_background_aspect
                                ? `background ${focusCheck.top_background_aspect} ${pct1(
                                      focusCheck.top_background_coverage
                                  )}`
                                : "—"}
                        </p>
                        {softTop ? (
                            <p className="prepare-help">
                                <strong>Aspect distribution (top):</strong> {softTop}
                            </p>
                        ) : null}
                    </div>
                ) : null}
            </React.Fragment>
        );
    }

    parseRiskFlags(flags) {
        if (!flags) return [];
        if (Array.isArray(flags)) return flags.filter(Boolean);
        return String(flags)
            .split("|")
            .map((s) => s.trim())
            .filter(Boolean);
    }

    riskLevelFromFlags(flags) {
        const f = this.parseRiskFlags(flags);
        if (
            f.includes("unresolved_conflict") ||
            f.includes("high_confidence_wrong") ||
            f.includes("field_conflict")
        ) {
            return "high";
        }
        if (f.includes("one_to_one_conflict") || f.includes("low_margin")) {
            return "medium";
        }
        if (f.includes("insufficient_evidence") || f.includes("low_adjusted_confidence")) {
            return "medium";
        }
        return f.length ? "low" : "none";
    }

    explainRiskFlags(flags) {
        const f = this.parseRiskFlags(flags);
        const parts = [];
        if (f.includes("low_margin")) {
            parts.push("Top-1 and Top-2 scores are very close; several texts look alike");
        }
        if (f.includes("field_conflict")) {
            parts.push("Text clues conflict with structured fields");
        }
        if (f.includes("insufficient_evidence")) {
            parts.push("Few decisive clues in the text");
        }
        if (f.includes("one_to_one_conflict") || f.includes("unresolved_conflict")) {
            parts.push("Multiple structured entities compete for one anonymized text");
        }
        if (f.includes("low_adjusted_confidence")) {
            parts.push("Overall reliability score is low");
        }
        if (f.includes("high_confidence_wrong")) {
            parts.push("Eval set: system was confident but wrong (eval only)");
        }
        if (!parts.length) return "This match is flagged for cautious use.";
        return `${parts.join("; ")}. Reliability was therefore reduced.`;
    }

    riskActionHint(flags) {
        const level = this.riskLevelFromFlags(flags);
        if (level === "high") {
            return "Keep the structured record; do not treat this text attribute as high-trust enhancement.";
        }
        if (level === "medium") {
            return "Usable as reference, but weight carefully in Query Config / training.";
        }
        return "Safe to use in the enhanced pool.";
    }

    renderMatchingRunPicker() {
        const {
            matchingRuns,
            selectedMatchingRunId,
            matchReportSelectOpen,
            matchAnimVisible,
            busy,
        } = this.state;
        return (
            <React.Fragment>
                <p className="prepare-help" style={{ marginTop: 0 }}>
                    {this.matchingRunsSummaryText()}
                </p>
                {this.renderRunSelectionTable({
                    title: "Matching runs",
                    open: matchReportSelectOpen,
                    onToggle: () =>
                        this.setState({
                            matchReportSelectOpen: !matchReportSelectOpen,
                        }),
                    runs: matchingRuns,
                    selectedId: selectedMatchingRunId,
                    onSelect: (id) => this.setState({ selectedMatchingRunId: id }),
                    radioName: "matching-run-quality",
                    emptyHint: "No matching runs yet. Start Matching Task to create one.",
                    allowOnlyCompleted: false,
                    columns: [
                        {
                            key: "status",
                            label: "Status",
                            render: (r) => (
                                <span className={this.statusClass(r.status)} title={r.stale_reason || undefined}>
                                    {r.status || "—"}
                                </span>
                            ),
                        },
                        { key: "display_name", label: "Display name" },
                        {
                            key: "batch_size",
                            label: "Batch size",
                            render: (r) =>
                                (r.params && r.params.batch_size) ||
                                r.batch_size ||
                                "—",
                        },
                        {
                            key: "seed",
                            label: "Seed",
                            render: (r) =>
                                (r.params && r.params.seed) != null
                                    ? r.params.seed
                                    : r.seed != null
                                      ? r.seed
                                      : "—",
                        },
                        {
                            key: "deid_run",
                            label: "De-ID run",
                            render: (r) =>
                                (r.lineage && r.lineage.deid_shuffle_run_id) ||
                                (r.params && r.params.deid_shuffle_run_id) ||
                                "—",
                        },
                        {
                            key: "created_at",
                            label: "Created at",
                            render: (r) =>
                                r.created_at
                                    ? this.formatRunTime(r.created_at)
                                    : "—",
                        },
                        {
                            key: "updated_at",
                            label: "Updated at",
                            render: (r) =>
                                r.updated_at
                                    ? this.formatRunTime(r.updated_at)
                                    : "—",
                        },
                    ],
                    rowActions: (r) => (
                        <button
                            type="button"
                            className="linkish"
                            disabled={
                                matchAnimVisible ||
                                busy ||
                                r.status !== "completed"
                            }
                            onClick={() => this.viewMatchingQuality(r.run_id)}
                        >
                            View
                        </button>
                    ),
                })}
            </React.Fragment>
        );
    }

    renderMatchingResultOverview({
        q,
        cmp,
        pct,
        coverage,
        accuracy,
        riskyCount,
        multiAfter,
        matchedN,
        leftN,
        unmatchedN,
    }) {
        const funnel = (q && q.funnel) || {};
        const matchRun = (this.state.matchingRuns || []).find(
            (r) => r.run_id === this.state.selectedMatchingRunId
        );
        const batchN =
            funnel.batch_size != null
                ? Number(funnel.batch_size)
                : Number(
                      (matchRun && matchRun.params && matchRun.params.batch_size) ||
                          (matchRun && matchRun.batch_size) ||
                          (this.state.matchForm && this.state.matchForm.batch_size) ||
                          0
                  ) || null;
        const matchableN =
            funnel.matchable_left_count != null
                ? Number(funnel.matchable_left_count)
                : leftN || null;
        const unmatchableN =
            funnel.unmatchable_left_count != null
                ? Number(funnel.unmatchable_left_count)
                : batchN != null && matchableN != null
                  ? Math.max(0, batchN - matchableN)
                  : null;
        const acceptedN =
            funnel.accepted_count != null
                ? Number(funnel.accepted_count)
                : matchedN;
        const textNotAcceptedN =
            funnel.text_not_accepted_count != null
                ? Number(funnel.text_not_accepted_count)
                : matchableN != null && acceptedN != null
                  ? Math.max(0, matchableN - acceptedN)
                  : unmatchedN;
        const disp = (v) => (v == null || Number.isNaN(v) ? "—" : v);
        const hasGold = !!(q && q.has_gold);
        const goldCmp = (q && q.comparison) || {};
        const amongAccepted =
            goldCmp.accuracy_among_accepted != null
                ? goldCmp.accuracy_among_accepted
                : accuracy;
        const evalCoverage = goldCmp.match_coverage;
        const correctOverAll = goldCmp.correct_match_rate;

        return (
            <div className="match-result-overview">
                <div className="match-funnel-panel">
                    <h6 className="match-panel-title">
                        Data Funnel
</h6>
                    <div className="match-funnel-flow">
                        <div className="match-funnel-card tone-blue">
                            <div className="match-funnel-value">{disp(batchN)}</div>
                            <div className="match-funnel-label">Entities in this batch</div>
                            <div className="match-funnel-desc">
                                Structured entities in this closed-world batch
                            </div>
                        </div>
                        <div className="match-funnel-arrow" aria-hidden="true">
                            →
                        </div>
                        <div className="match-funnel-card tone-green">
                            <div className="match-funnel-value">{disp(matchableN)}</div>
                            <div className="match-funnel-label">Texts generated</div>
                            <div className="match-funnel-desc">
                                Have anonymized text and can enter matching
                            </div>
                        </div>
                        <div className="match-funnel-arrow" aria-hidden="true">
                            →
                        </div>
                        <div className="match-funnel-card tone-blue">
                            <div className="match-funnel-value">{disp(acceptedN)}</div>
                            <div className="match-funnel-label">Texts matched</div>
                            <div className="match-funnel-desc">
                                Accepted by conservative matching into the enhanced pool
                            </div>
                        </div>
                    </div>
                    <div className="match-funnel-branches">
                        <div className="match-funnel-card tone-amber">
                            <div className="match-funnel-value">
                                {disp(textNotAcceptedN)}
                            </div>
                            <div className="match-funnel-label">
                                Have text but were not reliably matched
                            </div>
                            <div className="match-funnel-desc">
                                Near ties, weak evidence, or conflicts are not force-matched
                            </div>
                        </div>
                        <div className="match-funnel-card tone-gray">
                            <div className="match-funnel-value">{disp(unmatchableN)}</div>
                            <div className="match-funnel-label">
                                No generated text; skipped matching
                            </div>
                            <div className="match-funnel-desc">
                                Not a matching failure — no text was available to match
                            </div>
                        </div>
                    </div>
                    <p className="prepare-help match-funnel-note">
                        Text coverage follows Step 3
                        settings and simulates incomplete text availability — not matching failure. Entities without text are excluded from the matching denominator. Coverage
                        and related metrics use texts matched / texts generated.
                    </p>
                </div>

                <div className="match-quality-summary-panel">
                    <h6 className="match-panel-title">
                        Matching Quality Summary
</h6>
                    <div className="match-quality-summary-list">
                        <div className="match-quality-summary-item tone-green">
                            <div className="match-quality-summary-value">
                                {pct(
                                    matchableN > 0 && acceptedN != null
                                        ? acceptedN / matchableN
                                        : coverage
                                )}
                            </div>
                            <div className="match-quality-summary-body">
                                <div className="match-quality-summary-label">
                                    Coverage
                                </div>
                                <div className="match-quality-summary-desc">
                                    Texts matched / Texts generated
                                    {matchableN != null && acceptedN != null
                                        ? `（${acceptedN} / ${matchableN}）`
                                        : ""}
                                </div>
                            </div>
                        </div>
                        <div className="match-quality-summary-item tone-blue">
                            <div className="match-quality-summary-value">
                                {hasGold ? pct(amongAccepted) : "—"}
                            </div>
                            <div className="match-quality-summary-body">
                                <div className="match-quality-summary-label">
                                    {hasGold
                                        ? "Accuracy among accepted"
                                        : "Estimated accuracy"}
                                </div>
                                <div className="match-quality-summary-desc">
                                    {hasGold
                                        ? "Correct / accepted matches only. Eval display; not used for matching."
                                        : "Computed when hidden gold exists; eval display only, not used for matching"}
                                </div>
                                {hasGold && evalCoverage != null ? (
                                    <div className="match-quality-summary-desc">
                                        Match coverage {pct(evalCoverage)}
                                        {goldCmp.accepted_count != null
                                            ? ` (${goldCmp.accepted_count} / ${goldCmp.evaluated_count})`
                                            : ""}
                                    </div>
                                ) : null}
                                {hasGold && correctOverAll != null ? (
                                    <div className="match-quality-summary-desc">
                                        Correct over all evaluated {pct(correctOverAll)}
                                        {goldCmp.correct_count != null
                                            ? ` (${goldCmp.correct_count} / ${goldCmp.evaluated_count})`
                                            : ""}
                                    </div>
                                ) : null}
                            </div>
                        </div>
                        <div className="match-quality-summary-item tone-amber">
                            <div className="match-quality-summary-value">
                                {disp(riskyCount)}
                            </div>
                            <div className="match-quality-summary-body">
                                <div className="match-quality-summary-label">
                                    Risky matches
                                </div>
                                <div className="match-quality-summary-desc">
                                    Flagged as risky — not necessarily wrong
                                </div>
                            </div>
                        </div>
                        <div className="match-quality-summary-item tone-gray">
                            <div className="match-quality-summary-value">
                                {disp(multiAfter)}
                            </div>
                            <div className="match-quality-summary-body">
                                <div className="match-quality-summary-label">
                                    One-to-one conflicts left
                                </div>
                                <div className="match-quality-summary-desc">
                                    0 after one-to-one conflicts are cleared
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    renderMatchingQualityPanels() {
        const q = this.state.matchingQuality;
        const showReport =
            !this.state.matchAnimVisible &&
            q &&
            this.state.matchingQualityReady;

        if (this.state.matchAnimVisible) {
            return (
                <div className="matching-quality-panel" style={{ marginTop: 16 }}>
                    <h5 className="prepare-section-title">Matching Result Quality</h5>
                    {this.renderMatchingRunPicker()}
                    <p className="prepare-help" style={{ marginTop: 12 }}>
                        None yet. A quality report is created after Matching completes.
                    </p>
                </div>
            );
        }

        if (!showReport) {
            return (
                <div className="matching-quality-panel" style={{ marginTop: 16 }}>
                    <h5 className="prepare-section-title">Matching Result Quality</h5>
                    {this.renderMatchingRunPicker()}
                    <p className="prepare-help" style={{ marginTop: 12 }}>
                        {(this.state.matchingRuns || []).some(
                            (r) => r.status === "completed"
                        )
                            ? "Select a version above and click View to load the detailed report."
                            : "None yet. A quality report is created after Matching completes."}
                    </p>
                </div>
            );
        }
        const dist = q.confidence_distribution || {};
        const buckets = dist.buckets || [];
        const wrong = (q.wrong_examples && q.wrong_examples.examples) || [];
        const wrongNote = (q.wrong_examples && q.wrong_examples.note) || null;
        const risky = q.risky_matches || q.low_confidence_pairs || [];
        const cmp = q.comparison || {};
        const mode = q.selection_mode || cmp.selection_mode || "adjusted_score_reranking";
        const pct = (v) =>
            v == null || v === "" ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
        // Denominator = lefts that entered matching (have text / annotated), not full batch N.
        const leftN = Number(cmp.left_entity_count) || 0;
        const matchedN =
            cmp.adjusted_selected_count != null
                ? Number(cmp.adjusted_selected_count)
                : null;
        const unmatchedN =
            cmp.unmatched_count != null
                ? Number(cmp.unmatched_count)
                : leftN && matchedN != null
                  ? Math.max(0, leftN - matchedN)
                  : null;
        const coverage =
            cmp.adjusted_coverage != null ? cmp.adjusted_coverage : null;
        const accuracy =
            cmp.adjusted_acc != null ? cmp.adjusted_acc : null;
        const riskyCount =
            cmp.risky_count != null ? cmp.risky_count : risky.length;
        const multiAfter =
            cmp.multi_match_after != null ? cmp.multi_match_after : "—";

        const highCount = buckets
            .filter((b) => b.range === "0.9-1.0" || b.range === "0.8-0.9")
            .reduce((s, b) => s + (Number(b.count) || 0), 0);
        const midCount = buckets
            .filter((b) => b.range === "0.7-0.8" || b.range === "0.6-0.7")
            .reduce((s, b) => s + (Number(b.count) || 0), 0);
        const lowCount = buckets
            .filter((b) => b.range === "0.5-0.6" || b.range === "<0.5")
            .reduce((s, b) => s + (Number(b.count) || 0), 0);

        const riskCats = [
            {
                key: "low_margin",
                title: "Near-tie candidates",
                desc: "Top-1 and Top-2 scores are close; low separation.",
            },
            {
                key: "field_conflict",
                title: "Field conflict",
                desc: "Text clues contradict structured fields under the dataset's matching-profile rules.",
            },
            {
                key: "insufficient_evidence",
                title: "Insufficient evidence",
                desc: "Too few decisive clues in the text.",
            },
            {
                key: "one_to_one_conflict",
                title: "One-to-one conflict",
                desc: "Multiple structured records compete for the same anonymized text.",
            },
        ];
        if (q.has_gold) {
            riskCats.push({
                key: "high_confidence_wrong",
                title: "High-confidence error",
                desc: "Eval-only: high confidence but disagrees with hidden gold (does not affect matching).",
            });
        }
        const riskCatCounts = {};
        risky.forEach((r) => {
            const mapped = new Set();
            this.parseRiskFlags(r.risk_flags).forEach((f) => {
                if (f === "unresolved_conflict") mapped.add("one_to_one_conflict");
                else mapped.add(f);
            });
            mapped.forEach((f) => {
                riskCatCounts[f] = (riskCatCounts[f] || 0) + 1;
            });
        });

        const wrongByEid = {};
        wrong.forEach((ex) => {
            if (ex && ex.entity_id != null) {
                wrongByEid[String(ex.entity_id)] = ex;
            }
        });
        const detailRows = [];
        const seenEid = new Set();
        risky.forEach((r) => {
            const eid = String(r.entity_id);
            seenEid.add(eid);
            detailRows.push({
                ...r,
                gold_anonymous_text_id: (wrongByEid[eid] || {}).gold_anonymous_text_id,
                is_benchmark_wrong: !!wrongByEid[eid],
            });
        });
        if (q.has_gold) {
            wrong.forEach((ex) => {
                const eid = String(ex.entity_id);
                if (seenEid.has(eid)) return;
                seenEid.add(eid);
                detailRows.push({
                    entity_id: ex.entity_id,
                    anonymous_text_id: ex.predicted_anonymous_text_id,
                    adjusted_confidence: ex.adjusted_confidence,
                    confidence: ex.confidence,
                    raw_confidence: ex.raw_confidence,
                    risk_flags: ex.risk_flags || "high_confidence_wrong",
                    gold_anonymous_text_id: ex.gold_anonymous_text_id,
                    is_benchmark_wrong: true,
                    margin: null,
                    field_conflicts: null,
                    hard_clue_count: null,
                    reason: ex.reason,
                });
            });
        }

        const advancedOpen = !!this.state.matchAdvancedOpen;
        const expandId = this.state.matchRiskyExpandId;

        const reportAt = this.state.matchingQualityReportAt;

        return (
            <div className="matching-quality-panel" style={{ marginTop: 16 }}>
                <h5 className="prepare-section-title">Matching Result Quality</h5>
                {this.renderMatchingRunPicker()}
                {reportAt ? (
                    <p className="prepare-help" style={{ marginTop: 12 }}>
                        Current report:{" "}
                        {this.state.selectedMatchingRunId || "—"} · Report time:{" "}
                        {this.formatRunTime(reportAt, { withSeconds: true })}
                    </p>
                ) : null}
                <p className="prepare-help">
                    Step 5 finished entity matching. The default strategy is{" "}
                    <code>adjusted score reranking</code>. This page shows reliability,
                    coverage, and risky examples for the current results.
                </p>
                <p className="prepare-help">
                    Entity matching is complete. This page reports how reliable the current
                    matches are — not a choice between algorithms.
                </p>

                {this.renderEffectiveMatchingConfig(q)}

                <h6 className="prepare-step2-subtitle">1. Result Overview</h6>
                {this.renderMatchingResultOverview({
                    q,
                    cmp,
                    pct,
                    coverage,
                    accuracy,
                    riskyCount,
                    multiAfter,
                    matchedN,
                    leftN,
                    unmatchedN,
                })}

                <h6 className="prepare-step2-subtitle">
                    2. Conservative Matching Policy
</h6>
                <p className="prepare-help match-policy-tagline">
                    Combines similarity, attribute consistency, and evidence coverage to reduce false matches.
                </p>
                <p className="prepare-help">
                    Instead of picking the highest raw-similarity text, candidates are re-ranked with three factors:
                    <strong>candidate margin</strong>, <strong>field conflict</strong>, and <strong>evidence sufficiency</strong>.
                    When separation is weak or key field conflicts exist, the system keeps the structured entity unmatched rather than force-linking text that could pollute the enhanced pool.
                </p>
                <div
                    className="match-policy-formula match-policy-formula-latex"
                    role="math"
                    aria-label="S final equals clip of S raw plus B margin minus P conflict minus P evidence"
                >
                    {typeof window !== "undefined" &&
                    window.katex &&
                    typeof window.katex.renderToString === "function" ? (
                        <span
                            dangerouslySetInnerHTML={{
                                __html: window.katex.renderToString(
                                    String.raw`S_{\mathrm{final}} = \mathrm{clip}\!\left(S_{\mathrm{raw}} + B_{\mathrm{margin}} - P_{\mathrm{conflict}} - P_{\mathrm{evidence}}\right)`,
                                    { throwOnError: false, displayMode: true }
                                ),
                            }}
                        />
                    ) : (
                        <span className="latex-fallback">
                            <em>S</em>
                            <sub>final</sub>
                            {" = clip("}
                            <em>S</em>
                            <sub>raw</sub>
                            {" + "}
                            <em>B</em>
                            <sub>margin</sub>
                            {" − "}
                            <em>P</em>
                            <sub>conflict</sub>
                            {" − "}
                            <em>P</em>
                            <sub>evidence</sub>
                            {")"}
                        </span>
                    )}
                </div>

                <h6 className="match-policy-subhead">Adjustment Factors</h6>
                <div className="el-attr-scroll quality-table-box match-policy-table-box">
                    <table className="el-attr-table quality-table match-policy-table">
                        <thead>
                            <tr>
                                <th>Factor</th>
                                <th>Purpose</th>
                                <th>Effect</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Candidate margin</td>
                                <td>Gap between best and second-best candidates; stability of the match</td>
                                <td>Larger margin → higher confidence</td>
                            </tr>
                            <tr>
                                <td>Attribute conflict</td>
                                <td>Penalize key field conflicts (year, fuel, transmission, mileage, price, …)</td>
                                <td>Stronger conflict → lower score (stackable)</td>
                            </tr>
                            <tr>
                                <td>Evidence coverage</td>
                                <td>Check whether verifiable clues in the text are sufficient</td>
                                <td>Insufficient clues reduce reliability</td>
                            </tr>
                        </tbody>
                    </table>
                </div>

                <h6 className="match-policy-subhead">Score Adjustment Rules</h6>
                <div className="match-policy-cards">
                    <div className="match-policy-card">
                        <strong>1. Candidate Margin</strong>
                        <p className="match-policy-card-desc">
                            Gap between best and second-best candidates
                        </p>
                        <table className="match-policy-mini-table">
                            <tbody>
                                <tr>
                                    <td>≥ 0.15</td>
                                    <td>+0.05</td>
                                </tr>
                                <tr>
                                    <td>0.05 – 0.15</td>
                                    <td>0</td>
                                </tr>
                                <tr>
                                    <td>&lt; 0.05</td>
                                    <td>−0.10</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                    <div className="match-policy-card">
                        <strong>2. Attribute Conflict</strong>
                        <p className="match-policy-card-desc">
                            Key field conflicts penalized by importance
                        </p>
                        <table className="match-policy-mini-table">
                            <tbody>
                                <tr>
                                    <td>Year</td>
                                    <td>−0.25</td>
                                </tr>
                                <tr>
                                    <td>Fuel Type</td>
                                    <td>−0.20</td>
                                </tr>
                                <tr>
                                    <td>Transmission</td>
                                    <td>−0.15</td>
                                </tr>
                                <tr>
                                    <td>Mileage</td>
                                    <td>−0.15</td>
                                </tr>
                                <tr>
                                    <td>Price</td>
                                    <td>−0.10</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                    <div className="match-policy-card">
                        <strong>3. Evidence Coverage</strong>
                        <p className="match-policy-card-desc">
                            Count of verifiable clues drives evidence sufficiency
                        </p>
                        <table className="match-policy-mini-table">
                            <tbody>
                                <tr>
                                    <td>≤ 1 clue</td>
                                    <td>−0.10</td>
                                </tr>
                                <tr>
                                    <td>2 clues</td>
                                    <td>−0.05</td>
                                </tr>
                                <tr>
                                    <td>≥ 3 clues</td>
                                    <td>0</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <h6 className="match-policy-subhead">Final Decision</h6>
                <p className="prepare-help">
                    For each structured entity, the system prefers the highest adjusted-score text. If several entities compete for one text, it disambiguates by adjusted score, candidate margin, then field-conflict count. Unmatched entities are kept as
                    missing text so the enhanced pool stays complete and reliable.
                </p>

                <h6 className="prepare-step2-subtitle">3. Confidence Reliability</h6>
                <p className="prepare-help">
                    Use this table to see whether confidence separates reliable vs unreliable results. When high-confidence bins are more accurate than low ones, confidence has some discriminative power — but it is not a calibrated probability (0.8 does not mean 80%
                    correct).
                </p>
                <p className="prepare-help">
                    High / Medium / Low counts (current selection): {highCount} / {midCount} /{" "}
                    {lowCount}
                </p>
                <div className="el-attr-scroll quality-table-box">
                    <table className="el-attr-table quality-table">
                        <thead>
                            <tr>
                                <th>confidence range</th>
                                <th>count</th>
                                <th>{q.has_gold ? "benchmark accuracy" : "accuracy"}</th>
                            </tr>
                        </thead>
                        <tbody>
                            {buckets.map((b) => (
                                <tr key={b.range}>
                                    <td>{b.range}</td>
                                    <td>{b.count}</td>
                                    <td>
                                        {b.accuracy != null
                                            ? `${(Number(b.accuracy) * 100).toFixed(1)}%`
                                            : q.has_gold
                                              ? "—"
                                              : "n/a (no gold)"}
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>

                <h6 className="prepare-step2-subtitle">4. Risk Summary</h6>
                <p className="prepare-help">
                    Main risk types identified in this batch. Counts are numbers of matches involved.
                </p>
                <div className="match-risk-summary-grid">
                    {riskCats.map((c) => (
                        <div className="match-risk-summary-item" key={c.key}>
                            <div className="risk-title-row">
                                <span className="risk-title">{c.title}</span>
                                <span className="risk-count">
                                    {riskCatCounts[c.key] != null
                                        ? `${riskCatCounts[c.key]}`
                                        : "0"}
                                </span>
                            </div>
                            <p className="risk-desc">{c.desc}</p>
                        </div>
                    ))}
                </div>

                <h6 className="prepare-step2-subtitle">5. Risky Match Details</h6>
                <p className="prepare-help">
                    Matches that need cautious use
                    {q.has_gold
                        ? "; if hidden gold exists, the table also shows predicted vs gold text for eval only."
                        : "。"}
                    No manual review actions are provided.
                </p>
                {detailRows.length ? (
                    <div className="el-attr-scroll quality-table-box quality-table-box-tall">
                        <table className="el-attr-table quality-table risky-detail-table">
                            <colgroup>
                                <col className="col-1" />
                                <col className="col-1" />
                                {q.has_gold ? <col className="col-1" /> : null}
                                <col className="col-1" />
                                <col className="col-1" />
                                <col className="col-2" />
                                <col className="col-2" />
                                <col className="col-1" />
                            </colgroup>
                            <thead>
                                <tr>
                                    <th>entity_id</th>
                                    <th>matched_text</th>
                                    {q.has_gold ? <th>gold_text</th> : null}
                                    <th>confidence</th>
                                    <th>risk level</th>
                                    <th>risk explanation</th>
                                    <th>action</th>
                                    <th />
                                </tr>
                            </thead>
                            <tbody>
                                {detailRows.slice(0, 20).map((r, i) => {
                                    const rowKey = `${r.entity_id}-${r.anonymous_text_id}-${i}`;
                                    const open = expandId === rowKey;
                                    const level = this.riskLevelFromFlags(r.risk_flags);
                                    const colSpan = q.has_gold ? 8 : 7;
                                    return (
                                        <React.Fragment key={rowKey}>
                                            <tr>
                                                <td>{r.entity_id}</td>
                                                <td>{r.anonymous_text_id}</td>
                                                {q.has_gold ? (
                                                    <td>
                                                        {r.gold_anonymous_text_id ||
                                                            (r.is_benchmark_wrong
                                                                ? "—"
                                                                : "—")}
                                                    </td>
                                                ) : null}
                                                <td>
                                                    {r.adjusted_confidence != null
                                                        ? Number(r.adjusted_confidence).toFixed(2)
                                                        : r.confidence != null
                                                          ? Number(r.confidence).toFixed(2)
                                                          : "—"}
                                                </td>
                                                <td>
                                                    <span className={`risk-level is-${level}`}>
                                                        {level}
                                                    </span>
                                                </td>
                                                <td className="step3-text-cell">
                                                    {this.explainRiskFlags(r.risk_flags)}
                                                    {r.is_benchmark_wrong
                                                        ? " Eval set: disagrees with hidden gold."
                                                        : ""}
                                                </td>
                                                <td className="step3-text-cell">
                                                    {this.riskActionHint(r.risk_flags)}
                                                </td>
                                                <td>
                                                    <button
                                                        type="button"
                                                        className="linkish"
                                                        onClick={() =>
                                                            this.setState({
                                                                matchRiskyExpandId: open
                                                                    ? null
                                                                    : rowKey,
                                                            })
                                                        }
                                                    >
                                                        {open ? "Hide" : "Details"}
                                                    </button>
                                                </td>
                                            </tr>
                                            {open ? (
                                                <tr className="match-risk-detail-row">
                                                    <td colSpan={colSpan}>
                                                        <div className="prepare-help">
                                                            Technical flags:{" "}
                                                            <code>{r.risk_flags || "—"}</code>
                                                            <br />
                                                            margin:{" "}
                                                            {r.margin != null ? r.margin : "—"} ·
                                                            field_conflicts:{" "}
                                                            {r.field_conflicts || "none"} · hard
                                                            clues:{" "}
                                                            {r.hard_clue_count != null
                                                                ? r.hard_clue_count
                                                                : "—"}
                                                            <br />
                                                            raw_confidence:{" "}
                                                            {r.raw_confidence != null
                                                                ? Number(r.raw_confidence).toFixed(
                                                                      2
                                                                  )
                                                                : "—"}{" "}
                                                            · adjusted_confidence:{" "}
                                                            {r.adjusted_confidence != null
                                                                ? Number(
                                                                      r.adjusted_confidence
                                                                  ).toFixed(2)
                                                                : "—"}
                                                            {r.gold_anonymous_text_id ? (
                                                                <span>
                                                                    <br />
                                                                    predicted:{" "}
                                                                    {r.anonymous_text_id} · gold:{" "}
                                                                    {r.gold_anonymous_text_id}
                                                                    (eval only)
                                                                </span>
                                                            ) : null}
                                                            <br />
                                                            {r.reason || ""}
                                                        </div>
                                                    </td>
                                                </tr>
                                            ) : null}
                                        </React.Fragment>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                ) : (
                    <p className="prepare-help">No risky matches requiring extra caution.</p>
                )}

                <div className="run-select-panel" style={{ marginTop: 14 }}>
                    <button
                        type="button"
                        className="run-select-toggle"
                        onClick={() =>
                            this.setState({ matchAdvancedOpen: !advancedOpen })
                        }
                    >
                        {advancedOpen ? "▾" : "▸"} 6. Advanced Evaluation Details
                        <span className="run-select-counts">
                            Baseline comparison · selection metrics
                        </span>
                    </button>
                    {advancedOpen ? (
                        <div style={{ marginTop: 8 }}>
                            <p className="prepare-help">
                                Developer / eval section. Error and risk details are merged into Risky Match
                                Details above. Hidden gold is eval-only and does not affect matching decisions.
                            </p>
                            {!q.has_gold && wrongNote ? (
                                <p className="prepare-help">{wrongNote}</p>
                            ) : null}

                            <h6 className="prepare-step2-subtitle">
                                Selection comparison (dev / eval)
                            </h6>
                            <div className="el-attr-scroll quality-table-box">
                                <table className="el-attr-table quality-table">
                                    <thead>
                                        <tr>
                                            <th>metric</th>
                                            <th>value</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        <tr>
                                            <td>Current selection mode</td>
                                            <td>
                                                <code>{mode}</code>
                                            </td>
                                        </tr>
                                        <tr>
                                            <td>Baseline raw top-1 accuracy</td>
                                            <td>{pct(cmp.raw_acc)}</td>
                                        </tr>
                                        <tr>
                                            <td>Current accuracy</td>
                                            <td>{pct(cmp.adjusted_acc)}</td>
                                        </tr>
                                        <tr>
                                            <td>Baseline raw coverage</td>
                                            <td>{pct(cmp.raw_coverage)}</td>
                                        </tr>
                                        <tr>
                                            <td>Current coverage</td>
                                            <td>{pct(cmp.adjusted_coverage)}</td>
                                        </tr>
                                        <tr>
                                            <td>Changed / improved / regressed</td>
                                            <td>
                                                {cmp.changed_pairs != null
                                                    ? cmp.changed_pairs
                                                    : "—"}{" "}
                                                /{" "}
                                                {cmp.improved_cases != null
                                                    ? cmp.improved_cases
                                                    : "—"}{" "}
                                                /{" "}
                                                {cmp.regressed_cases != null
                                                    ? cmp.regressed_cases
                                                    : "—"}
                                            </td>
                                        </tr>
                                        <tr>
                                            <td>Multi-match before → after</td>
                                            <td>
                                                {cmp.multi_match_before != null
                                                    ? cmp.multi_match_before
                                                    : "—"}{" "}
                                                → {multiAfter}
                                            </td>
                                        </tr>
                                    </tbody>
                                </table>
                            </div>
                            <p className="prepare-help">
                                Gains vs baseline mostly come from dropping conflict matches, not mass replacement with new correct ones.
                            </p>
                        </div>
                    ) : null}
                </div>

                <div className="prepare-actions" style={{ marginTop: 8 }}>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={() => this.loadMatchingQuality(this.state.selectedMatchingRunId)}
                        disabled={this.state.busy}
                    >
                        Refresh quality
                    </button>
                </div>
            </div>
        );
    }

    renderExistingTextRuns() {
        const { textRuns, selectedTextRunId, textRunsOpen, textGenProgress, busy } =
            this.state;
        const counts = this.runStatusCounts(textRuns);
        const generating =
            busy ||
            (textGenProgress &&
                ["running", "pending"].includes(textGenProgress.status));
        return (
            <div className="run-select-panel step3-section-e" style={{ marginTop: 12 }}>
                <button
                    type="button"
                    className="run-select-toggle"
                    onClick={() => this.setState({ textRunsOpen: !textRunsOpen })}
                >
                    {textRunsOpen ? "▾" : "▸"} E. Existing Text Runs
                    <span className="run-select-counts">
                        Completed: {counts.completed} · Running: {counts.running}
                        {counts.interrupted
                            ? ` · Interrupted: ${counts.interrupted}`
                            : ""}
                        {counts.partial ? ` · Partial: ${counts.partial}` : ""}
                        {generating ? " · Generating…" : ""}
                    </span>
                </button>
                {textRunsOpen ? (
                    textRuns && textRuns.length ? (
                        <div className="el-attr-scroll run-select-scroll">
                            <table className="el-attr-table run-select-table step3-text-runs-table">
                                <thead>
                                    <tr>
                                        <th>Use</th>
                                        <th>Status</th>
                                        <th>Display name</th>
                                        <th>Coverage</th>
                                        <th>Focus soft clues</th>
                                        <th>Soft clues per text</th>
                                        <th>Focus ratio</th>
                                        <th>Hard density</th>
                                        <th>Seed</th>
                                        <th>Text count</th>
                                        <th>Created at</th>
                                        <th>Actions</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {textRuns.map((r) => {
                                        const ok = ["completed", "stale"].includes(r.status);
                                        const st = String(r.status || "");
                                        const canDelete = st !== "running";
                                        const canCancel = ["pending", "running", "partial"].includes(st);
                                        const canResume = this.isResumableTextStatus(st);
                                        const canArchive =
                                            st !== "running" && st !== "archived";
                                        return (
                                            <tr
                                                key={r.run_id}
                                                className={
                                                    selectedTextRunId === r.run_id
                                                        ? "is-selected"
                                                        : ""
                                                }
                                            >
                                                <td>
                                                    <input
                                                        type="radio"
                                                        name="text-run-use"
                                                        disabled={!ok}
                                                        checked={selectedTextRunId === r.run_id}
                                                        onChange={() => this.selectTextRun(r.run_id)}
                                                    />
                                                </td>
                                                <td>
                                                    <span className={this.statusClass(r.status)} title={r.stale_reason || undefined}>
                                                        {r.status || "—"}
                                                    </span>
                                                </td>
                                                <td className="run-display-name">
                                                    {r.display_name || r.run_id}
                                                </td>
                                                <td>{this.formatCoverage(r.coverage)}</td>
                                                <td className="run-soft-clues">
                                                    {this.renderSoftCluesCell(
                                                        r.focus_soft_clues || r.selected_soft_clues
                                                    )}
                                                </td>
                                                <td>{r.soft_clues_per_text || "—"}</td>
                                                <td>
                                                    {r.focus_ratio != null
                                                        ? `${Math.round(Number(r.focus_ratio) * 100)}%`
                                                        : "—"}
                                                </td>
                                                <td>{r.hard_density || "—"}</td>
                                                <td>{r.seed != null ? r.seed : "—"}</td>
                                                <td>
                                                    {r.resumable
                                                        ? `${Number(r.checkpoint_done).toLocaleString()}${
                                                              r.checkpoint_total
                                                                  ? ` / ${Number(r.checkpoint_total).toLocaleString()}`
                                                                  : ""
                                                          }`
                                                        : r.text_count != null
                                                          ? r.text_count
                                                          : "—"}
                                                </td>
                                                <td>
                                                    {r.created_at
                                                        ? this.formatRunTime(r.created_at)
                                                        : "—"}
                                                </td>
                                                <td className="run-actions">
                                                    <div className="run-actions-col">
                                                        <button
                                                            type="button"
                                                            className="linkish"
                                                            onClick={() => this.loadTextPreview(r.run_id)}
                                                        >
                                                            Preview
                                                        </button>
                                                        <button
                                                            type="button"
                                                            className="linkish"
                                                            disabled={this.state.busy}
                                                            onClick={() => this.renameTextRun(r)}
                                                        >
                                                            Rename
                                                        </button>
                                                        {canResume ? (
                                                            <button
                                                                type="button"
                                                                className="linkish"
                                                                disabled={this.state.busy}
                                                                onClick={() => this.resumeTextRun(r)}
                                                            >
                                                                Continue
                                                            </button>
                                                        ) : null}
                                                        {canCancel ? (
                                                            <button
                                                                type="button"
                                                                className="linkish"
                                                                disabled={this.state.busy}
                                                                onClick={() => this.cancelTextRun(r)}
                                                            >
                                                                Cancel
                                                            </button>
                                                        ) : null}
                                                        {canArchive ? (
                                                            <button
                                                                type="button"
                                                                className="linkish"
                                                                disabled={this.state.busy}
                                                                onClick={() => this.archiveTextRun(r)}
                                                            >
                                                                Archive
                                                            </button>
                                                        ) : null}
                                                        <button
                                                            type="button"
                                                            className="linkish linkish-danger"
                                                            disabled={!canDelete || this.state.busy}
                                                            onClick={() => this.deleteTextRun(r)}
                                                        >
                                                            Delete
                                                        </button>
                                                        {!ok ? (
                                                            <span className="prepare-help">
                                                                not for Step 4
                                                            </span>
                                                        ) : null}
                                                    </div>
                                                </td>
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </div>
                    ) : (
                        <p className="prepare-help">
                            No text runs yet. Click Generate &amp; Extract to create the first version.
                        </p>
                    )
                ) : null}
                <div className="prepare-actions" style={{ marginTop: 8 }}>
                    <button
                        type="button"
                        className="styled-button"
                        onClick={this.loadTextRuns}
                        disabled={this.state.busy}
                    >
                        Refresh runs
                    </button>
                </div>
            </div>
        );
    }

    renderRunDetailPanel() {
        const { detailRunId, detailPayload } = this.state;
        if (!detailRunId) return null;
        const run = (detailPayload && detailPayload.run) || {};
        const logs = (detailPayload && detailPayload.logs) || [];
        const logLines = Array.isArray(logs)
            ? logs
            : String(logs || "")
                  .split("\n")
                  .filter(Boolean);
        return (
            <div className="run-detail-panel">
                <strong>Run details — {run.display_name || detailRunId}</strong>
                <div className="prepare-help" style={{ marginTop: 6 }}>
                    id: {run.run_id || detailRunId}
                    {run.status ? ` · status: ${run.status}` : ""}
                    {run.created_at
                        ? ` · created: ${this.formatRunTime(run.created_at, {
                              withSeconds: true,
                          })}`
                        : ""}
                </div>
                {run.message || run.error ? (
                    <div className="prepare-help" style={{ marginTop: 4 }}>
                        {run.message || run.error}
                    </div>
                ) : null}
                {run.params || run.focus_soft_clues || run.coverage != null ? (
                    <pre
                        style={{
                            marginTop: 8,
                            maxHeight: 160,
                            overflow: "auto",
                            fontSize: 12,
                            background: "#fff",
                            padding: 8,
                            border: "1px solid #e5e7eb",
                        }}
                    >
                        {JSON.stringify(
                            {
                                coverage: run.coverage,
                                seed: run.seed,
                                hard_density: run.hard_density,
                                soft_clues_per_text: run.soft_clues_per_text,
                                focus_ratio: run.focus_ratio,
                                focus_soft_clues:
                                    run.focus_soft_clues || run.selected_soft_clues,
                                params: run.params,
                                lineage: run.lineage,
                                artifacts: run.artifacts,
                            },
                            null,
                            2
                        )}
                    </pre>
                ) : (
                    <p className="prepare-help">Loading details…</p>
                )}
                {logLines.length ? (
                    <pre
                        style={{
                            marginTop: 8,
                            maxHeight: 140,
                            overflow: "auto",
                            fontSize: 11,
                            background: "#0f172a",
                            color: "#e2e8f0",
                            padding: 8,
                        }}
                    >
                        {logLines.slice(-60).join("\n")}
                    </pre>
                ) : null}
            </div>
        );
    }

    renderDeleteConfirmDialog() {
        const d = this.state.deleteConfirmDialog;
        if (!d || !d.run) return null;
        const run = d.run;
        const name = run.display_name || run.run_id;
        const refs = d.refs || [];
        const hasRefs = refs.length > 0;
        const kindLabel =
            d.runType === "text_generation"
                ? "text run"
                : d.runType === "deid_shuffle"
                  ? "De-ID & Shuffle run"
                  : "run";
        return (
            <div className="dup-dialog-backdrop" role="dialog" aria-modal="true">
                <div className="dup-dialog">
                    <h4>Delete {kindLabel}?</h4>
                    <p className="prepare-help">
                        Delete <strong>{name}</strong> (<code>{run.run_id}</code>)?
                        This removes the run directory and cannot be undone.
                    </p>
                    {hasRefs ? (
                        <p className="prepare-help delete-warn">
                            {d.serverMessage ||
                                `run is referenced by downstream runs: ${refs.join(
                                    ", "
                                )}. Archive is recommended, or delete with force.`}
                        </p>
                    ) : null}
                    <div className="dup-dialog-actions">
                        <button
                            type="button"
                            className="styled-button"
                            onClick={() => this.setState({ deleteConfirmDialog: null })}
                            disabled={this.state.busy}
                        >
                            Cancel
                        </button>
                        <button
                            type="button"
                            className="styled-button"
                            onClick={this.confirmDeleteDialog}
                            disabled={this.state.busy}
                        >
                            {hasRefs ? "Force delete" : "Delete"}
                        </button>
                    </div>
                </div>
            </div>
        );
    }

    renderDupDialog() {
        const d = this.state.dupDialog;
        if (!d) return null;
        const run = d.run || {};
        const name = run.display_name || run.run_id || "existing run";
        const completed = d.mode === "completed";
        return (
            <div className="dup-dialog-backdrop" role="dialog" aria-modal="true">
                <div className="dup-dialog">
                    <h4>Same parameters already used</h4>
                    <p className="prepare-help">
                        A {completed ? "completed" : run.status || "partial"} text run matches
                        the current settings: <strong>{name}</strong>
                        {run.created_at
                            ? ` (${this.formatRunTime(run.created_at)})`
                            : ""}
                        .
                        {run.resumable
                            ? ` Checkpoint ${Number(run.checkpoint_done).toLocaleString()}${
                                  run.checkpoint_total
                                      ? ` / ${Number(run.checkpoint_total).toLocaleString()}`
                                      : ""
                              } texts already saved.`
                            : !completed
                              ? " No checkpoint is on disk, so Continue will restart this run from 0."
                              : ""}
                    </p>
                    <div className="dup-options">
                        {completed ? (
                            <label>
                                <input
                                    type="radio"
                                    name="dup-choice"
                                    checked={d.choice === "use"}
                                    onChange={() =>
                                        this.setState({
                                            dupDialog: { ...d, choice: "use" },
                                        })
                                    }
                                />
                                <span>Use existing (select this run for Step 4)</span>
                            </label>
                        ) : (
                            <label>
                                <input
                                    type="radio"
                                    name="dup-choice"
                                    checked={d.choice === "resume"}
                                    onChange={() =>
                                        this.setState({
                                            dupDialog: { ...d, choice: "resume" },
                                        })
                                    }
                                />
                                <span>
                                    {run.resumable
                                        ? "Continue generation from checkpoint (same run, skip already generated texts)"
                                        : "Continue this run (same run folder; starts from 0 because no checkpoint was saved)"}
                                </span>
                            </label>
                        )}
                        <label>
                            <input
                                type="radio"
                                name="dup-choice"
                                checked={d.choice === "create"}
                                onChange={() =>
                                    this.setState({
                                        dupDialog: { ...d, choice: "create" },
                                    })
                                }
                            />
                            <span>Create new version (keep the old run)</span>
                        </label>
                        <label>
                            <input
                                type="radio"
                                name="dup-choice"
                                checked={d.choice === "overwrite"}
                                onChange={() =>
                                    this.setState({
                                        dupDialog: { ...d, choice: "overwrite" },
                                    })
                                }
                            />
                            <span>Overwrite (delete the matching run, then generate)</span>
                        </label>
                    </div>
                    <div className="dup-dialog-actions">
                        <button
                            type="button"
                            className="styled-button"
                            onClick={() => this.setState({ dupDialog: null })}
                        >
                            Cancel
                        </button>
                        <button
                            type="button"
                            className="styled-button"
                            onClick={this.confirmDupDialog}
                            disabled={this.state.busy}
                        >
                            Confirm
                        </button>
                    </div>
                </div>
            </div>
        );
    }

    sortedAttributesForCore4(attrs) {
        // Continuous numeric first, then categorical/text/id — keep relative order in each group
        const selectable = [];
        const disabled = [];
        (attrs || []).forEach((a) => {
            if (a.core4_eligible) selectable.push(a);
            else disabled.push(a);
        });
        return selectable.concat(disabled);
    }

    renderCore4Step() {
        const {
            attributeAnalysis,
            directionHints,
            selectedCore4,
            core4Report,
            busy,
        } = this.state;
        const attrs = (attributeAnalysis && attributeAnalysis.attributes) || [];
        const sortedAttrs = this.sortedAttributesForCore4(attrs);
        const profile = this.state.profile || {};
        const readinessBlocked = profile.core4_readiness === "not_ready";
        const readinessBlockers = profile.readiness_blockers || [];
        const ready = this.core4Ready() && !readinessBlocked;
        const unconfirmedDirs = this.unconfirmedDirectionNames();

        return (
            <div className="prepare-body-inner prepare-step2">
                <h4 className="prepare-section-title">
                    Step 2 — Structured Attribute Analysis &amp; Core Selection
                </h4>
                <p className="prepare-note">
                    Select exactly 4 monotonic numeric attributes as Core — continuous values, discrete integers, or binary 0/1 — then confirm directions and Start Core Cleaning.
                    Every numeric attribute with a direction dropdown must be higher-is-better or lower-is-better; uncertain on any of them blocks cleaning, not only the four cores.
                    Unordered categories, text, and IDs cannot be selected.
                    Upload keeps every row. Once these four columns enter cleaning, a row is still dropped when a selected value is missing or illegal.
                </p>
                {readinessBlocked ? (
                    <p className="prepare-error">
                        Core cannot start for this dataset.
                        {readinessBlockers.length
                            ? " " + readinessBlockers.map((b) => b.message).filter(Boolean).join(" ")
                            : " Four monotonic numeric columns are required."}
                    </p>
                ) : null}

                <div className="prepare-step2-main">
                    <div className="prepare-step2-left">
                        <h5 className="prepare-step2-subtitle">Structured attribute analysis</h5>
                        {!attributeAnalysis ? (
                            <p className="prepare-help">
                                {busy ? "Analyzing attributes…" : "Loading attribute analysis…"}
                            </p>
                        ) : (
                            <div className="el-attr-scroll">
                                <table className="el-attr-table">
                                    <thead>
                                        <tr>
                                            <th className="el-attr-check" />
                                            <th>Attribute</th>
                                            <th>Type</th>
                                            <th>Coverage</th>
                                            <th>LLM default direction</th>
                                            <th>Your direction</th>
                                            <th>Explanation</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {sortedAttrs.map((a) => {
                                            const eligible = !!a.core4_eligible;
                                            const dir = this.directionOf(a);
                                            const checked = selectedCore4.includes(a.name);
                                            const hint = directionHints[a.name];
                                            const dirOk =
                                                dir === "higher_is_better" ||
                                                dir === "lower_is_better";
                                            const llmUncertain =
                                                a.llm_default_direction === "uncertain";
                                            const explain = hint
                                                ? hint.message
                                                : a.llm_explanation ||
                                                  a.disabled_reason ||
                                                  "—";
                                            const meanings = a.direction_meanings || {};
                                            const directionMeaning = dirOk
                                                ? meanings[dir]
                                                : [meanings.higher_is_better, meanings.lower_is_better]
                                                      .filter(Boolean)
                                                      .join(" ");
                                            return (
                                                <tr
                                                    key={a.name}
                                                    className={
                                                        (checked ? "is-selected " : "") +
                                                        (!eligible ? "is-disabled" : "")
                                                    }
                                                >
                                                    <td className="el-attr-check">
                                                        <input
                                                            type="checkbox"
                                                            disabled={!eligible || (!dirOk && !checked)}
                                                            checked={checked}
                                                            onChange={() =>
                                                                this.toggleCore4(
                                                                    a.name,
                                                                    eligible,
                                                                    dir
                                                                )
                                                            }
                                                            title={
                                                                eligible
                                                                    ? "Select for Core"
                                                                    : a.disabled_reason ||
                                                                      "Not selectable"
                                                            }
                                                        />
                                                    </td>
                                                    <td>{a.name}</td>
                                                    <td className="type-red">
                                                        {a.field_type === "continuous_numeric" ? (
                                                            <React.Fragment>
                                                                continuous_num
                                                                <br />
                                                                eric
                                                            </React.Fragment>
                                                        ) : (
                                                            a.field_type
                                                        )}
                                                    </td>
                                                    <td>
                                                        {((a.coverage || 0) * 100).toFixed(1)}%
                                                    </td>
                                                    <td>
                                                        {DIR_LABEL[a.llm_default_direction] ||
                                                            a.llm_default_direction}
                                                    </td>
                                                    <td>
                                                        {eligible ? (
                                                            <select
                                                                className={
                                                                    dir === "uncertain" || llmUncertain
                                                                        ? "dir-select is-llm-uncertain"
                                                                        : "dir-select"
                                                                }
                                                                value={
                                                                    a.direction_locked
                                                                        ? "higher_is_better"
                                                                        : dir
                                                                }
                                                                disabled={!!a.direction_locked}
                                                                onChange={(e) =>
                                                                    this.onDirectionChange(
                                                                        a.name,
                                                                        e.target.value
                                                                    )
                                                                }
                                                            >
                                                                {DIR_OPTIONS.map((o) => (
                                                                    <option
                                                                        key={o.value}
                                                                        value={o.value}
                                                                    >
                                                                        {o.label}
                                                                    </option>
                                                                ))}
                                                            </select>
                                                        ) : (
                                                            <span className="prepare-help">
                                                                n/a
                                                            </span>
                                                        )}
                                                    </td>
                                                    <td>
                                                        <div
                                                            className={
                                                                "dir-hint" +
                                                                (hint && hint.warning
                                                                    ? " is-warning"
                                                                    : "")
                                                            }
                                                        >
                                                            {directionMeaning ? (
                                                                <div><strong>{directionMeaning}</strong></div>
                                                            ) : null}
                                                            {explain}
                                                        </div>
                                                    </td>
                                                </tr>
                                            );
                                        })}
                                    </tbody>
                                </table>
                            </div>
                        )}

                        <p className="prepare-help" style={{ marginTop: 8 }}>
                            Selected Core ({selectedCore4.length}/4):{" "}
                            <strong>{selectedCore4.join(", ") || "—"}</strong>
                            {readinessBlocked
                                ? " — Core is not ready for this dataset."
                                : selectedCore4.length !== 4
                                  ? " — select exactly 4 monotonic numeric attributes with confirmed directions."
                                  : unconfirmedDirs.length
                                    ? " — confirm a direction for every numeric attribute before cleaning."
                                    : null}
                        </p>
                        {unconfirmedDirs.length ? (
                            <p className="dir-uncertain-warn">
                                Cannot start Core cleaning while any numeric attribute is still uncertain:{" "}
                                <strong>{unconfirmedDirs.join(", ")}</strong>. Confirm higher-is-better or lower-is-better for all of them — not only the four selected cores.
                            </p>
                        ) : null}
                        <div>
                            <button
                                type="button"
                                className={
                                    "styled-button btn-core-clean" + (ready ? " is-ready" : "")
                                }
                                onClick={this.startCoreCleaning}
                                disabled={busy || !ready || readinessBlocked}
                            >
                                Start Core Cleaning
                            </button>
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.nextStep}
                                disabled={!core4Report}
                            >
                                Next
                            </button>
                        </div>
                    </div>

                    <div className="prepare-step2-right">
                        <h5 className="prepare-step2-subtitle">Core Cleaning Report</h5>
                        {core4Report ? (
                            this.renderCoreCleaningReport(core4Report)
                        ) : (
                            <div className="core-clean-report is-empty">
                                <p className="prepare-help" style={{ margin: 0 }}>
                                    None yet — select Core and click Start Core Cleaning to see the cleaning report.
                                </p>
                            </div>
                        )}
                    </div>
                </div>
            </div>
        );
    }

    renderCoreCleaningReport(report) {
        const core = new Set(report.selected_core_attributes || []);
        const before = report.attribute_coverage_before || {};
        const after = report.attribute_coverage_after || {};
        const keys = Object.keys(before);
        const breakdown = report.removal_breakdown || {};
        return (
            <div className="core-clean-report">
                <div className="prepare-grid-2">
                    <div className="prepare-field">
                        <label>Before core cleaning</label>
                        <div>{report.raw_records}</div>
                    </div>
                    <div className="prepare-field">
                        <label>After core cleaning</label>
                        <div>{report.valid_after_core_cleaning}</div>
                    </div>
                    <div className="prepare-field">
                        <label>Removed</label>
                        <div>{report.removed}</div>
                    </div>
                    <div className="prepare-field">
                        <label>Selected Core</label>
                        <div>{(report.selected_core_attributes || []).join(", ")}</div>
                    </div>
                </div>
                <div className="prepare-field">
                    <label>Removal breakdown</label>
                    <ul style={{ margin: "4px 0", fontSize: 13, color: "#555" }}>
                        {Object.keys(breakdown).map((k) => (
                            <li key={k}>
                                {k}: {breakdown[k]}
                            </li>
                        ))}
                    </ul>
                </div>
                <div className="coverage-scroll">
                    <table className="core4-table">
                        <thead>
                            <tr>
                                <th>Attribute</th>
                                <th>Before cleaning</th>
                                <th>After core cleaning</th>
                            </tr>
                        </thead>
                        <tbody>
                            {keys.map((k) => (
                                <tr key={k} className={core.has(k) ? "is-core4" : ""}>
                                    <td>{core.has(k) ? <strong>{k}</strong> : k}</td>
                                    <td>{((before[k] || 0) * 100).toFixed(1)}%</td>
                                    <td>{((after[k] || 0) * 100).toFixed(1)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
                <p className="prepare-help">
                    Bold attributes are the core cleaning constraints and must be complete after
                    cleaning. Non-core fields may remain below 100% coverage.
                </p>
            </div>
        );
    }

    renderStep() {
        const {
            step,
            datasetId,
            profile,
            rawOverview,
            enhancedOverview,
            matchForm,
            enrichForm,
            stageSummary,
            core4Report,
            core4Config,
        } = this.state;

        if (step === 1) {
            const { datasets, datasetId } = this.state;
            const options =
                datasets && datasets.length
                    ? datasets
                    : [{ dataset_id: "ukaudi", label: "UK Audi used cars", available: true }];
            return (
                <div className="prepare-body-inner prepare-step1">
                    <h4 className="prepare-section-title">
                        Step 1 — Dataset Selection &amp; Raw Overview
                    </h4>
                    <p className="prepare-note">
                        Choose a dataset and inspect the true raw table. This step does not run
                        Core cleaning or preference selection.
                    </p>
                    <div className="prepare-step1-row">
                        <div className="prepare-step1-left">
                            <div className="prepare-field">
                                <label>Dataset</label>
                                <div
                                    style={{
                                        display: "flex",
                                        gap: 8,
                                        alignItems: "center",
                                        flexWrap: "wrap",
                                    }}
                                >
                                    <select
                                        value={datasetId}
                                        onChange={this.onDatasetChange}
                                        style={{ flex: "1 1 180px", minWidth: 160 }}
                                    >
                                        {options.map((d) => (
                                            <option
                                                key={d.dataset_id}
                                                value={d.dataset_id}
                                                disabled={d.available === false}
                                            >
                                                {d.source_type === "user_upload"
                                                    ? `My Datasets / ${d.label || d.dataset_id}`
                                                    : d.label || d.dataset_id}
                                                {d.available === false ? " (soon)" : ""}
                                            </option>
                                        ))}
                                    </select>
                                    <button
                                        type="button"
                                        className="styled-button"
                                        onClick={this.openUploadModal}
                                    >
                                        Upload Dataset
                                    </button>
                                </div>
                            </div>
                            {profile ? (
                                <div className="prepare-grid-2">
                                    <div className="prepare-field">
                                        <label>Entity type</label>
                                        <div>{profile.entity_type}</div>
                                    </div>
                                    <div className="prepare-field">
                                        <label>Raw table</label>
                                        <div>{profile.raw_table || "audi.csv"}</div>
                                    </div>
                                </div>
                            ) : (
                                <p className="prepare-help">Loading profile…</p>
                            )}
                        </div>
                        <div className="prepare-dataset-desc">
                            {profile ? (
                                <React.Fragment>
                                    <h5>{profile.label || datasetId}</h5>
                                    <p style={{ margin: 0 }}>
                                        {profile.description ||
                                            "No description available for this dataset yet."}
                                    </p>
                                    {profile.source ? (
                                        <div className="meta-line">
                                            <strong>Source:</strong> {profile.source}
                                            {profile.source_url ? (
                                                <React.Fragment>
                                                    {" · "}
                                                    <a
                                                        href={profile.source_url}
                                                        target="_blank"
                                                        rel="noopener noreferrer"
                                                    >
                                                        open on Kaggle
                                                    </a>
                                                </React.Fragment>
                                            ) : null}
                                        </div>
                                    ) : null}
                                </React.Fragment>
                            ) : (
                                <p className="prepare-help" style={{ margin: 0 }}>
                                    Select a dataset to see its description.
                                </p>
                            )}
                        </div>
                    </div>
                    {!rawOverview ? (
                        <p className="prepare-help">
                            {this.state.busy ? "Loading…" : "Loading raw overview…"}
                        </p>
                    ) : (
                        <div
                            className="prepare-step1-overview"
                            key={`ov-${this.state.overviewRenderKey || 0}-${datasetId}`}
                        >
                            {rawOverview.is_working_view ? (
                                <p className="prepare-help" style={{ marginTop: 0 }}>
                                    {rawOverview.note ||
                                        "Working view: Accepted Step-2 transforms applied."}
                                    {rawOverview.accepted_overlay_count != null
                                        ? ` (${rawOverview.accepted_overlay_count} overlays)`
                                        : ""}
                                </p>
                            ) : null}
                            {this.renderProfileExplorer(rawOverview, { hideMeta: true })}
                        </div>
                    )}
                    <div className="prepare-step1-footer">
                        <div className="prepare-actions">
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.loadRaw}
                                disabled={this.state.busy}
                            >
                                Reload sample
                            </button>
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.nextStep}
                            >
                                Next
                            </button>
                        </div>
                        {rawOverview ? this.renderProfileMeta(rawOverview) : null}
                    </div>
                </div>
            );
        }

        if (step === 2) return this.renderCore4Step();

        if (step === 3) return this.renderTextGeneration();
        if (step === 4) return this.renderShuffleStep();

        if (step === 5) {
            const { deidRuns, selectedDeidRunId, matchSelectOpen } = this.state;
            return (
                <div className="prepare-body-inner prepare-step5">
                    {this.renderDeleteConfirmDialog()}
                    <h4 className="prepare-section-title">Step 5 — Entity Matching</h4>
                    <p className="prepare-note">
                        Closed-world batch matching on the de-identified, shuffled text pool.
                        Candidates come from GLEAM graph blocking; the LLM prompt and conflict
                        rules follow the dataset's matching profile. Select a completed De-ID
                        run — do not type file paths.
                    </p>
                    {this.renderRunSelectionTable({
                        title: "Selected De-ID & Shuffle Run",
                        open: matchSelectOpen,
                        onToggle: () =>
                            this.setState({ matchSelectOpen: !matchSelectOpen }),
                        runs: deidRuns,
                        selectedId: selectedDeidRunId,
                        onSelect: this.selectDeidRunForMatching,
                        emptyHint:
                            "No completed De-ID & Shuffle run is available. Please complete Step 4 first.",
                        columns: [
                            {
                                key: "status",
                                label: "Status",
                                render: (r) => (
                                    <span className={this.statusClass(r.status)} title={r.stale_reason || undefined}>
                                        {r.status || "—"}
                                    </span>
                                ),
                            },
                            { key: "display_name", label: "Display name" },
                            {
                                key: "batch_size",
                                label: "Batch size",
                                render: (r) =>
                                    (r.params && r.params.batch_size) || r.batch_size || "—",
                            },
                            {
                                key: "seed",
                                label: "Seed",
                                render: (r) => (r.params && r.params.seed) || r.seed || "—",
                            },
                            {
                                key: "text_run",
                                label: "Text run",
                                render: (r) =>
                                    (r.lineage && r.lineage.text_run_id) ||
                                    r.text_run_id ||
                                    "—",
                            },
                            {
                                key: "created_at",
                                label: "Created at",
                                render: (r) =>
                                    r.created_at
                                        ? this.formatRunTime(r.created_at)
                                        : "—",
                            },
                            {
                                key: "downstream",
                                label: "Downstream",
                                render: (r) => {
                                    const refs = this.downstreamMatchingIdsForDeid(
                                        r.run_id
                                    );
                                    if (!refs.length) {
                                        return (
                                            <span className="run-status run-status-pending">
                                                unused
                                            </span>
                                        );
                                    }
                                    return (
                                        <span
                                            className="run-status run-status-completed"
                                            title={refs.join(", ")}
                                        >
                                            used ({refs.length})
                                        </span>
                                    );
                                },
                            },
                        ],
                        rowActions: (r) => (
                            <button
                                type="button"
                                className="linkish linkish-danger"
                                disabled={
                                    this.state.busy ||
                                    r.status === "running" ||
                                    this.state.matchAnimVisible
                                }
                                onClick={() => this.requestDeleteDeidRun(r)}
                            >
                                Delete
                            </button>
                        ),
                    })}
                    <div className="prepare-grid-2">
                        <div className="prepare-field">
                            <label>Batch size</label>
                            <div className="prepare-readonly-value">
                                {matchForm.batch_size}
                            </div>
                            <p className="prepare-help">
                                Locked to the selected De-ID &amp; Shuffle run (must match n).
                            </p>
                        </div>
                        <div className="prepare-field">
                            <label>Seed</label>
                            <div className="prepare-readonly-value">{matchForm.seed}</div>
                            <p className="prepare-help">
                                Locked to the selected De-ID &amp; Shuffle run.
                            </p>
                        </div>
                        <div className="prepare-field">
                            <label>LLM top-k</label>
                            <select
                                value={matchForm.llm_topk}
                                onChange={(e) =>
                                    this.setState({
                                        matchForm: {
                                            ...matchForm,
                                            llm_topk: parseInt(e.target.value, 10),
                                        },
                                    })
                                }
                            >
                                <option value={20}>20</option>
                                <option value={50}>50</option>
                            </select>
                        </div>
                        <div className="prepare-field">
                            <label>Blocking method</label>
                            <select
                                value={matchForm.blocking_method}
                                onChange={(e) =>
                                    this.setState({
                                        matchForm: {
                                            ...matchForm,
                                            blocking_method: e.target.value,
                                        },
                                    })
                                }
                            >
                                <option value="gleam_graph">GLEAM graph (default)</option>
                                <option value="tfidf">TF-IDF (comparison)</option>
                                <option
                                    value="a3_vehicle"
                                    disabled={
                                        !!this.state.matchingProfile &&
                                        !this.profileHasVehicleFields(this.state.matchingProfile)
                                    }
                                >
                                    A3 field-aware (vehicle baseline)
                                </option>
                            </select>
                            <p className="prepare-help">
                                {matchForm.blocking_method === "gleam_graph"
                                    ? `Official GenRWBlockerNgramSqt, candidate k = 50, walk_len = ${matchForm.walk_len}; field weights from the matching profile.`
                                    : matchForm.blocking_method === "tfidf"
                                      ? "TF-IDF cosine over the profile verbalization, candidate k = 50."
                                      : "Vehicle-only baseline (model / year / fuel / transmission)."}
                            </p>
                        </div>
                    </div>
                    {this.renderMatchingProfilePanel()}
                    <div className="run-select-panel prepare-match-dev-options">
                        <button
                            type="button"
                            className="run-select-toggle"
                            onClick={() =>
                                this.setState({
                                    matchDevOptionsOpen: !this.state.matchDevOptionsOpen,
                                })
                            }
                        >
                            {this.state.matchDevOptionsOpen ? "▾" : "▸"} Advanced developer options
                        </button>
                        {this.state.matchDevOptionsOpen ? (
                            <div className="prepare-match-dev-body">
                                <div className="prepare-field">
                                    <label>
                                        <input
                                            type="checkbox"
                                            checked={!!matchForm.run_llm_match}
                                            onChange={(e) =>
                                                this.setState({
                                                    matchForm: {
                                                        ...matchForm,
                                                        run_llm_match: e.target.checked,
                                                    },
                                                })
                                            }
                                        />{" "}
                                        Run LLM matching after prepare
                                    </label>
                                    <p className="prepare-help">
                                        Default on. Unchecked = prepare batch only
                                        (fast). Checked = long GLEAM LLM matcher.
                                    </p>
                                </div>
                                <div className="prepare-field">
                                    <label>LLM matching left limit</label>
                                    <input
                                        type="number"
                                        min={0}
                                        step={10}
                                        value={matchForm.llm_left_limit}
                                        onChange={(e) =>
                                            this.setState({
                                                matchForm: {
                                                    ...matchForm,
                                                    llm_left_limit: Math.max(
                                                        0,
                                                        parseInt(e.target.value || "0", 10) || 0
                                                    ),
                                                },
                                            })
                                        }
                                    />
                                    <p className="prepare-help">
                                        0 = all matchable records. A small value (e.g. 30–50) runs a
                                        low-cost pilot; blocking still covers the whole batch.
                                    </p>
                                </div>
                                <div className="prepare-field">
                                    <label>Unmatched Backfill Top-K</label>
                                    <input
                                        type="number"
                                        min={0}
                                        max={matchForm.llm_topk || 20}
                                        step={1}
                                        value={matchForm.min_candidates}
                                        onChange={(e) =>
                                            this.setState({
                                                matchForm: {
                                                    ...matchForm,
                                                    min_candidates: Math.max(
                                                        0,
                                                        parseInt(e.target.value || "0", 10) || 0
                                                    ),
                                                },
                                            })
                                        }
                                    />
                                    <p className="prepare-help">
                                        When no match is accepted, check additional unreviewed
                                        candidates within the Top-K ranking. Set 0 to disable.
                                    </p>
                                </div>
                            </div>
                        ) : null}
                    </div>
                    <div className="prepare-actions">
                        <button
                            type="button"
                            className="styled-button"
                            onClick={this.startMatchTask}
                            disabled={this.state.busy || this.state.matchAnimVisible}
                        >
                            Start Matching Task
                        </button>
                        <button
                            type="button"
                            className="styled-button"
                            onClick={this.stopMatchTask}
                            disabled={!this.state.matchAnimVisible}
                        >
                            Stop
                        </button>
                        <button type="button" className="styled-button" onClick={this.nextStep}>
                            Next
                        </button>
                    </div>
                    {this.renderMatchingAnimation()}
                    {this.renderMatchingQualityPanels()}
                </div>
            );
        }

        // step 6: Enhanced Entity Pool
        return this.renderStep6Readiness();
    }

    handoffEnhancedPoolToTraining = () => {
        const en = this.state.enhancedOverview;
        const poolId =
            (en && en.enhanced_run_id) || this.state.selectedEnhancedRunId || null;
        if (!poolId) {
            this.setState({ error: "Build an enhanced pool before entering Training." });
            return;
        }
        saveLastTrainingDataset({
            brand_id: this.state.datasetId || "ukaudi",
            pool_mode: "enhanced",
            enhanced_pool_id: poolId,
            sample_n: (en && (en.pool_size || en.entity_count)) || undefined,
        });
        if (typeof this.props.goTraining === "function") {
            this.props.goTraining();
        }
    };

    step6PreviewRows = (preview) => {
        if (!preview) return [];
        let rows = preview.sample_rows || [];
        const filter = this.state.step6PreviewFilter || "all";
        const q = String(this.state.step6PreviewSearch || "")
            .trim()
            .toLowerCase();
        if (filter === "matched") {
            rows = rows.filter((r) => {
                const miss = r.missing_text;
                const st = String(r.matching_status || "").toLowerCase();
                if (miss === true || miss === "True" || miss === "true" || miss === 1)
                    return false;
                return st !== "unmatched";
            });
        } else if (filter === "missing") {
            rows = rows.filter((r) => {
                const miss = r.missing_text;
                const st = String(r.matching_status || "").toLowerCase();
                if (miss === true || miss === "True" || miss === "true" || miss === 1)
                    return true;
                return st === "unmatched";
            });
        }
        if (q) {
            rows = rows.filter((r) =>
                String(r.entity_id != null ? r.entity_id : "").toLowerCase().includes(q)
            );
        }
        return rows;
    };

    isMissingTextRow = (row) => {
        if (!row) return false;
        const miss = row.missing_text;
        if (miss === true || miss === "True" || miss === "true" || miss === 1) return true;
        if (String(row.matching_status || "").toLowerCase() === "unmatched") return true;
        const tid = row.matched_text_id != null ? row.matched_text_id : row.anonymous_text_id;
        return tid == null || tid === "" || String(tid).toLowerCase() === "nan";
    };

    formatPreviewCell = (val, colName) => {
        if (val == null || val === "") return "";
        const s = String(val).trim();
        if (
            !s ||
            s === "nan" ||
            s === "None" ||
            s === "NaN" ||
            s.toUpperCase() === "NA" ||
            s.toUpperCase() === "N/A"
        ) {
            return "";
        }
        if (
            colName === "matched_text_id" ||
            colName === "anonymous_text_id" ||
            colName === "text_id"
        ) {
            const n = Number(val);
            if (Number.isFinite(n)) {
                return String(Math.trunc(n) === n ? Math.trunc(n) : n);
            }
        }
        return s.length > 80 ? `${s.slice(0, 80)}…` : s;
    };

    renderEnhancedPoolPreviewTable(preview) {
        if (!preview) return null;
        const hideCols = new Set([
            "matching_status",
            "missing_text",
            "description_text",
            "matching_confidence",
            "adjusted_confidence",
            "matching_reason",
            "risk_flags",
            "model",
            "fuelType",
            "transmission",
        ]);
        const columns = (preview.columns || []).filter((c) => !hideCols.has(c.name));
        if (!columns.length) {
            return <p className="prepare-help">No preview columns.</p>;
        }
        const groupOrder = [
            { key: "structured", label: "Structured Fields" },
            { key: "matched_text", label: "Matched Text" },
            { key: "matching", label: "Matched Text" }, // legacy API group name
            { key: "text_enhanced", label: "Text-derived Attributes" },
            { key: "metadata", label: "Metadata" },
        ];
        const byGroup = {};
        columns.forEach((c) => {
            let g = c.group || "structured";
            if (g === "matching") g = "matched_text";
            if (!byGroup[g]) byGroup[g] = [];
            byGroup[g].push(c);
        });
        const orderedGroups = groupOrder
            .filter((g) => g.key !== "matching")
            .filter((g) => (byGroup[g.key] || []).length);
        Object.keys(byGroup).forEach((k) => {
            if (!orderedGroups.some((g) => g.key === k)) {
                orderedGroups.push({ key: k, label: k });
            }
        });
        const flatCols = orderedGroups.flatMap((g) => byGroup[g.key] || []);
        const rows = this.step6PreviewRows(preview);
        const selectedId = this.state.step6InspectEntityId;

        return (
            <div className="step6-pool-preview">
                <div className="step6-preview-toolbar">
                    <label>
                        Filter{" "}
                        <select
                            value={this.state.step6PreviewFilter || "all"}
                            onChange={(e) =>
                                this.setState({ step6PreviewFilter: e.target.value })
                            }
                        >
                            <option value="all">All rows</option>
                            <option value="matched">Matched text</option>
                            <option value="missing">Missing text</option>
                        </select>
                    </label>
                    <label>
                        entity_id{" "}
                        <input
                            type="search"
                            value={this.state.step6PreviewSearch || ""}
                            placeholder="Search…"
                            onChange={(e) =>
                                this.setState({ step6PreviewSearch: e.target.value })
                            }
                        />
                    </label>
                    <button
                        type="button"
                        className="linkish"
                        onClick={this.loadEnhanced}
                        disabled={this.state.busy}
                    >
                        Reload sample
                    </button>
                </div>
                <div className="profile-scroll step6-preview-scroll">
                    <table className="profile-table step6-preview-table">
                        <thead>
                            <tr className="step6-group-row">
                                {orderedGroups.map((g) => (
                                    <th
                                        key={g.key}
                                        colSpan={(byGroup[g.key] || []).length}
                                        className={`step6-group-head is-${g.key}`}
                                    >
                                        {g.label}
                                    </th>
                                ))}
                            </tr>
                            <tr>
                                {flatCols.map((col) => (
                                    <th
                                        key={col.name}
                                        className={
                                            "profile-col-head" +
                                            (col.narrow || col.name === "entity_id"
                                                ? " is-narrow"
                                                : "") +
                                            (col.group === "text_enhanced"
                                                ? " is-text-enhanced"
                                                : "")
                                        }
                                    >
                                        <div className="profile-col-name">
                                            {col.kind !== "meta" ? (
                                                <span className="kind-icon">
                                                    {col.kind === "numeric" ? "#" : "△"}
                                                </span>
                                            ) : null}
                                            {col.name}
                                        </div>
                                        <div className="profile-col-sub">{col.label}</div>
                                    </th>
                                ))}
                            </tr>
                            <tr>
                                {flatCols.map((col) => {
                                    const narrow =
                                        col.narrow || col.name === "entity_id";
                                    const showDist =
                                        col.show_distribution !== false &&
                                        col.kind !== "meta" &&
                                        col.name !== "description_text";
                                    return (
                                        <td
                                            key={col.name}
                                            className={
                                                "profile-viz" +
                                                (narrow ? " is-narrow" : "") +
                                                (!showDist ? " is-empty" : "") +
                                                (col.group === "text_enhanced"
                                                    ? " is-text-enhanced"
                                                    : "")
                                            }
                                        >
                                            {!showDist ? (
                                                <div
                                                    className="profile-viz-filler"
                                                    aria-hidden="true"
                                                />
                                            ) : col.kind === "categorical" ? (
                                                this.renderCatViz(
                                                    (preview.categorical_stats || {})[
                                                        col.name
                                                    ]
                                                )
                                            ) : (
                                                this.renderNumViz(
                                                    (preview.numeric_stats || {})[
                                                        col.name
                                                    ]
                                                )
                                            )}
                                        </td>
                                    );
                                })}
                            </tr>
                        </thead>
                        <tbody>
                            {rows.length ? (
                                rows.map((row, i) => {
                                    const eid = row.entity_id;
                                    const missing = this.isMissingTextRow(row);
                                    const selected =
                                        selectedId != null &&
                                        String(selectedId) === String(eid);
                                    return (
                                        <tr
                                            key={`${eid}-${i}`}
                                            className={
                                                (missing ? "is-missing-text " : "") +
                                                (selected ? "is-selected-row" : "")
                                            }
                                            onClick={() =>
                                                this.setState({
                                                    step6InspectEntityId: eid,
                                                })
                                            }
                                        >
                                            {flatCols.map((col) => (
                                                <td
                                                    key={col.name}
                                                    className={
                                                        "profile-cell" +
                                                        (col.narrow ||
                                                        col.name === "entity_id"
                                                            ? " is-narrow"
                                                            : "") +
                                                        (col.group === "text_enhanced"
                                                            ? " is-text-enhanced"
                                                            : "")
                                                    }
                                                    title={
                                                        row[col.name] == null
                                                            ? "NA"
                                                            : String(row[col.name])
                                                    }
                                                >
                                                    {this.formatPreviewCell(
                                                        row[col.name],
                                                        col.name
                                                    )}
                                                </td>
                                            ))}
                                        </tr>
                                    );
                                })
                            ) : (
                                <tr>
                                    <td colSpan={flatCols.length}>
                                        <span className="prepare-help">
                                            No rows match the current filter.
                                        </span>
                                    </td>
                                </tr>
                            )}
                        </tbody>
                    </table>
                </div>
                <div className="prepare-step1-footer">
                    {this.renderProfileMeta(preview)}
                </div>
            </div>
        );
    }

    renderStep6RowInspector(en) {
        const eid = this.state.step6InspectEntityId;
        const details = (en && en.entity_details) || [];
        let ent =
            eid != null
                ? details.find((d) => String(d.entity_id) === String(eid))
                : null;
        // Fallback: synthesize from preview row when detail sample does not include it
        if (!ent && eid != null && en && en.pool_preview) {
            const row = (en.pool_preview.sample_rows || []).find(
                (r) => String(r.entity_id) === String(eid)
            );
            if (row) {
                const missing = this.isMissingTextRow(row);
                const structured = {};
                (en.pool_preview.columns || [])
                    .filter((c) => c.group === "structured" && c.name !== "entity_id")
                    .forEach((c) => {
                        structured[c.name] = row[c.name];
                    });
                const textAttrs = (en.pool_preview.columns || [])
                    .filter((c) => c.group === "text_enhanced")
                    .map((c) => ({
                        attribute: c.name,
                        score: row[c.name],
                        source: "text_enhanced",
                    }))
                    .filter((a) => a.score != null && a.score !== "");
                ent = {
                    entity_id: eid,
                    matching_status: missing ? "unmatched" : "matched",
                    structured_fields: structured,
                    matched_text_id: row.matched_text_id || row.anonymous_text_id,
                    matching_confidence:
                        row.adjusted_confidence != null
                            ? row.adjusted_confidence
                            : row.matching_confidence,
                    matched_text: row.description_text,
                    text_enhanced_attributes: textAttrs,
                    missing_text_note: missing
                        ? "No reliable matched text attached. Text-derived attributes are missing."
                        : null,
                };
            }
        }
        if (!ent) {
            return (
                <p className="prepare-help step6-row-inspector-hint">
                    Click a row in the table above to inspect that entity.
                </p>
            );
        }
        const matched = ent.matching_status === "matched";
        const confStr =
            ent.matching_confidence != null && ent.matching_confidence !== ""
                ? Number(ent.matching_confidence).toFixed(2)
                : "";
        const textBody =
            ent.matched_text != null && String(ent.matched_text).trim()
                ? String(ent.matched_text)
                : "";
        const textIdDisp = this.formatPreviewCell(
            ent.matched_text_id,
            "matched_text_id"
        );
        return (
            <div className="entity-detail-card step6-row-inspector">
                <strong>
                    Entity {ent.entity_id}{" "}
                    <span
                        className={`verify-status ${
                            matched ? "is-pass" : "is-warning"
                        }`}
                    >
                        {ent.matching_status || ""}
                    </span>
                </strong>
                <p className="prepare-help">
                    <strong>Structured fields</strong>
                    <br />
                    {Object.entries(ent.structured_fields || {})
                        .map(([k, v]) => {
                            const disp = this.formatPreviewCell(v, k);
                            return disp ? `${k}: ${disp}` : null;
                        })
                        .filter(Boolean)
                        .join(" · ") || ""}
                </p>
                <p className="prepare-help step3-text-cell">
                    <strong>Matched text</strong>
                    <br />
                    {matched ? (
                        <span>
                            {textIdDisp ? `text_id: ${textIdDisp}` : ""}
                            {textIdDisp && confStr ? " · " : ""}
                            {confStr ? `confidence: ${confStr}` : ""}
                            {textIdDisp || confStr ? <br /> : null}
                            {textBody}
                        </span>
                    ) : (
                        "No reliable matched text attached."
                    )}
                </p>
                {(ent.text_enhanced_attributes || []).length ? (
                    <ul className="step3-quality-list">
                        {(ent.text_enhanced_attributes || []).map((a) => (
                            <li key={a.attribute}>
                                <strong>
                                    {String(a.attribute).replace("_score", "")}
                                </strong>
                                :{" "}
                                {a.score != null ? Number(a.score).toFixed(2) : ""}
                                {a.confidence != null
                                    ? `, conf ${Number(a.confidence).toFixed(2)}`
                                    : ""}
                                {a.evidence
                                    ? ` — “${String(a.evidence).slice(0, 100)}”`
                                    : ""}
                            </li>
                        ))}
                    </ul>
                ) : (
                    <p className="prepare-help">
                        {matched
                            ? "No text-derived attributes on this sample."
                            : "Text-derived attributes missing because no reliable text match was attached."}
                    </p>
                )}
                {ent.missing_text_note ? (
                    <p className="prepare-help">{ent.missing_text_note}</p>
                ) : null}
            </div>
        );
    }

    renderStep6Readiness() {
        const en = this.state.enhancedOverview;
        const readiness = (en && en.readiness) || {};
        const train = readiness.training_readiness || {};
        const {
            matchingRuns,
            selectedMatchingRunId,
            enrichSelectOpen,
            enhancedNeedsBuild,
        } = this.state;
        const pct = (x) =>
            x == null || x === "" ? "—" : `${(Number(x) * 100).toFixed(1)}%`;
        const poolSize =
            readiness.pool_size != null
                ? readiness.pool_size
                : en && en.pool_size != null
                  ? en.pool_size
                  : en && en.entity_count;
        const nMatched =
            readiness.reliable_matched_entities != null
                ? readiness.reliable_matched_entities
                : en && en.reliable_matched_entities;
        const nUnmatched =
            readiness.unmatched_or_missing_text_entities != null
                ? readiness.unmatched_or_missing_text_entities
                : en && en.unmatched_or_missing_text_entities;
        const statusClass = (s) => {
            const k = String(s || "").toLowerCase();
            if (k === "ready" || k === "good" || k === "pass") return "is-pass";
            if (k === "not_ready" || k === "fail") return "is-fail";
            return "is-warning";
        };
        const selectedMatch = (matchingRuns || []).find(
            (r) => r.run_id === selectedMatchingRunId
        );
        const structuredCols =
            (en && en.structured_column_count) != null
                ? en.structured_column_count
                : en && en.pool_preview
                  ? (en.pool_preview.columns || []).filter(
                        (c) => c.group === "structured"
                    ).length
                  : "—";
        const textDerivedCols =
            (en && en.text_derived_column_count) != null
                ? en.text_derived_column_count
                : (en && en.text_score_fields && en.text_score_fields.length) ||
                  (en && en.attribute_catalog && en.attribute_catalog.length) ||
                  "—";

        return (
            <div className="prepare-body-inner prepare-step6">
                <h4 className="prepare-section-title">
                    Step 6 — Enhanced Entity Pool
</h4>
                <p className="prepare-note">
                    Step 5 answers which text belongs to which entity. Step 6 builds and
                    inspects the enhanced entity table from those matching pairs —
                    structured records + matched text + text-derived attributes.
                </p>

                {/* 1. Source Matching Run */}
                <h5 className="prepare-step2-subtitle">1. Source Matching Run</h5>
                <div className="step6-source-card">
                    <div className="step6-source-main">
                        <div>
                            <div className="match-overview-label">Selected matching run</div>
                            <div className="step6-source-id">
                                <code>{selectedMatchingRunId || "—"}</code>
                                {selectedMatch ? (
                                    <span className={this.statusClass(selectedMatch.status)}>
                                        {" "}
                                        {selectedMatch.status}
                                    </span>
                                ) : null}
                            </div>
                            <p className="prepare-help">
                                batch{" "}
                                {(selectedMatch &&
                                    ((selectedMatch.params &&
                                        selectedMatch.params.batch_size) ||
                                        selectedMatch.batch_size)) ||
                                    "—"}
                                {" · "}text{" "}
                                <code>
                                    {(selectedMatch &&
                                        ((selectedMatch.lineage &&
                                            selectedMatch.lineage.text_run_id) ||
                                            selectedMatch.text_run_id)) ||
                                        "—"}
                                </code>
                                {" · "}enhanced{" "}
                                <code>
                                    {(en && en.enhanced_run_id) ||
                                        this.state.selectedEnhancedRunId ||
                                        (enhancedNeedsBuild ? "not built" : "—")}
                                </code>
                            </p>
                            {enhancedNeedsBuild && !en ? (
                                <p className="prepare-help delete-warn">
                                    No enhanced pool built from this matching run yet. Click
                                    Build Enhanced Pool to create one.
                                </p>
                            ) : null}
                        </div>
                        <div className="prepare-actions">
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.startEnrichTask}
                                disabled={
                                    this.state.busy ||
                                    !(
                                        selectedMatchingRunId &&
                                        (matchingRuns || []).some(
                                            (r) =>
                                                r.run_id === selectedMatchingRunId &&
                                                r.status === "completed"
                                        )
                                    )
                                }
                            >
                                Build Enhanced Pool
                            </button>
                            <button
                                type="button"
                                className="styled-button"
                                onClick={this.loadEnhanced}
                                disabled={this.state.busy}
                            >
                                Refresh
                            </button>
                        </div>
                    </div>
                </div>
                {this.renderRunSelectionTable({
                    title: "Change source matching run",
                    open: enrichSelectOpen,
                    onToggle: () =>
                        this.setState({ enrichSelectOpen: !enrichSelectOpen }),
                    runs: matchingRuns,
                    selectedId: selectedMatchingRunId,
                    onSelect: (id) =>
                        this.setState(
                            {
                                selectedMatchingRunId: id,
                                step6InspectEntityId: null,
                            },
                            () => {
                                this.loadMatchingQuality(id);
                                this.loadEnhanced();
                            }
                        ),
                    emptyHint:
                        "No completed matching run is available. Please complete Step 5 first.",
                    columns: [
                        {
                            key: "status",
                            label: "Status",
                            render: (r) => (
                                <span className={this.statusClass(r.status)} title={r.stale_reason || undefined}>
                                    {r.status || "—"}
                                </span>
                            ),
                        },
                        { key: "display_name", label: "Display name" },
                        {
                            key: "batch_size",
                            label: "Batch size",
                            render: (r) =>
                                (r.params && r.params.batch_size) || r.batch_size || "—",
                        },
                        {
                            key: "text_run",
                            label: "Text run",
                            render: (r) =>
                                (r.lineage && r.lineage.text_run_id) ||
                                r.text_run_id ||
                                "—",
                        },
                        {
                            key: "created_at",
                            label: "Created at",
                            render: (r) =>
                                r.created_at ? this.formatRunTime(r.created_at) : "—",
                        },
                    ],
                })}

                {!en ? (
                    <p className="prepare-help">
                        {this.state.busy
                            ? "Building / loading enhanced pool…"
                            : enhancedNeedsBuild
                              ? "This matching run has no enhanced_run yet. Click Build Enhanced Pool first."
                              : "Build or refresh to load the enhanced dataset."}
                    </p>
                ) : (
                    <React.Fragment>
                        {/* 2. Summary */}
                        <h5 className="prepare-step2-subtitle">
                            2. Enhanced Dataset Summary
                        </h5>
                        <div className="match-overview-grid">
                            <div className="match-overview-item">
                                <div className="match-overview-label">Rows</div>
                                <div className="match-overview-value">{poolSize}</div>
                            </div>
                            <div className="match-overview-item">
                                <div className="match-overview-label">
                                    Structured columns
                                </div>
                                <div className="match-overview-value">{structuredCols}</div>
                            </div>
                            <div className="match-overview-item">
                                <div className="match-overview-label">
                                    Text attached rows
                                </div>
                                <div className="match-overview-value">
                                    {nMatched != null ? nMatched : "—"}
                                </div>
                            </div>
                            <div className="match-overview-item">
                                <div className="match-overview-label">
                                    Rows with missing text
                                </div>
                                <div className="match-overview-value">
                                    {nUnmatched != null ? nUnmatched : "—"}
                                </div>
                            </div>
                            <div className="match-overview-item">
                                <div className="match-overview-label">
                                    Text-derived columns
                                </div>
                                <div className="match-overview-value">{textDerivedCols}</div>
                            </div>
                            <div className="match-overview-item">
                                <div className="match-overview-label">Enhanced run</div>
                                <div
                                    className="match-overview-value"
                                    style={{ fontSize: 16 }}
                                >
                                    <code>
                                        {en.enhanced_run_id ||
                                            this.state.selectedEnhancedRunId ||
                                            "—"}
                                    </code>
                                </div>
                            </div>
                        </div>
                        <p className="prepare-help">
                            Unmatched entities stay in the pool with structured fields only;
                            matched text and text-derived attributes are missing (NA).
                        </p>

                        {/* 3. Table Preview — core module */}
                        <h5 className="prepare-step2-subtitle">
                            3. Enhanced Pool Table Preview
                        </h5>
                        <p className="prepare-help">
                            Final enhanced entity table (structured + matched text id +
                            text-derived attributes). Click a row to inspect below.
                            Horizontal scroll when columns overflow.
                        </p>
                        {en.pool_preview &&
                        (en.pool_preview.columns || []).length ? (
                            this.renderEnhancedPoolPreviewTable(en.pool_preview)
                        ) : (
                            <p className="prepare-help">No preview rows.</p>
                        )}
                        {this.renderStep6RowInspector(en)}

                        {/* 4. Training Handoff */}
                        <h5 className="prepare-step2-subtitle">4. Training Handoff</h5>
                        <div
                            className={`step3-quality-verdict is-${
                                train.status === "ready"
                                    ? "usable"
                                    : train.status === "not_ready"
                                      ? "rerun_recommended"
                                      : "usable_with_warning"
                            }`}
                        >
                            <div className="step3-quality-verdict-label">
                                Ready for Query Config:{" "}
                                <span className={`verify-status ${statusClass(train.status)}`}>
                                    {train.label || "—"}
                                </span>
                            </div>
                            <p className="prepare-help">
                                {train.reason ||
                                    "This enhanced dataset can enter Query Config. Rows with missing text-enhanced attributes are handled in the later missing-value stage."}
                            </p>
                        </div>
                        <div className="prepare-actions" style={{ marginTop: 8 }}>
                            <button
                                type="button"
                                className="styled-button"
                                style={{ background: "#1a7f37" }}
                                onClick={this.handoffEnhancedPoolToTraining}
                                disabled={!en || train.status === "not_ready"}
                            >
                                Use this enhanced pool in Training
                            </button>
                        </div>
                    </React.Fragment>
                )}

            </div>
        );
    }

    startAgain = () => {
        this.props.restartedAgain();
    };

    render() {
        const { error, uploadModalOpen } = this.state;
        return (
            <div className="prepare-root">
                <h1 className="cool-title">PREPARE DATA</h1>
                <p className="prepare-note">
                    Workflow: Upload dataset (optional) → dataset selection → structured core setup → LLM text generation & attribute extraction → de-ID shuffle → closed-world matching → enhanced pool construction.
                    Supplementary attributes, skyline, and training config are handled later in Training → Query Config.
                </p>
                {this.renderStepsBar()}
                {error ? <div className="prepare-error">{error}</div> : null}
                <div className="prepare-body">{this.renderStep()}</div>
                {uploadModalOpen ? (
                    <DatasetUploadModal
                        onClose={this.closeUploadModal}
                        onImported={this.onDatasetUploaded}
                    />
                ) : null}
                <div className="prepare-return-wrap">
                    <br />
                    <button className="styled-button layout-return-btn" onClick={() => this.startAgain()}>
                        Return
                    </button>
                </div>
            </div>
        );
    }
}

const mapDispatchToProps = (dispatch) => ({
    restartedAgain: () => dispatch(setActiveComponent("Welcome")),
    goTraining: () => dispatch(setActiveComponent("TrainingPage")),
});

export default connect(null, mapDispatchToProps)(PrepareDataPage);
