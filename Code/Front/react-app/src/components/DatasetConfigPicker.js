import React, { Component } from "react";
import SupplementAttrModal from "./SupplementAttrModal";
import InferenceAttrModal from "./InferenceAttrModal";
import { loadLastTrainingDataset, saveLastTrainingDataset } from "./lastTrainingDataset";
import { fetchQueryConfigAttrs, estimateCandidatePool } from "../api/preprocessApi";

function datasetDisplayLabel(datasetId) {
    const d = String(datasetId || "ukaudi").toLowerCase();
    if (d === "ukaudi" || d === "uk_audi" || d === "audi") return "uk-audi";
    return d;
}

const LEGACY_CORE = ["year", "price", "mileage", "tax"];

/**
 * Dataset picker: Brand + sample size + core attrs (from selected enhanced pool
 * snapshot) + supplement recommend modal.
 */
class DatasetConfigPicker extends Component {
    constructor(props) {
        super(props);
        this.state = {
            catalog: null,
            catalogError: null,
            brandId: "audi",
            sampleN: 100,
            seed: 42,
            extraAttrs: [],
            filterAttrs: [],
            filterValues: {},
            filterValueOptions: {},
            recommendMeta: null,
            modalOpen: false,
            useLegacyCar: false,
            poolMode: "near_skyline",
            poolMultiplier: 2.5,
            poolMinExtra: 50,
            // From enhanced_run snapshot
            coreAttrs: [...LEGACY_CORE],
            structuredExtras: ["mpg", "engineSize"],
            filterExtras: [],
            textExtras: [],
            poolAttrsLegacyFallback: false,
            poolAttrsError: null,
            sourceCore4ConfigId: null,
            preferenceDirections: {},
            coreDetailsOpen: false,
            supplementSelectMax: 3,
            poolRowsHint: null,
            sampleCustomMode: false,
            sampleCustomValue: "",
            strictSkylineCount: null,
        };
    }

    componentDidMount() {
        this.fetchCatalog();
        this.loadPoolAttrs(this.props.enhancedPoolId);
    }

    componentDidUpdate(prevProps, prevState) {
        const changed = ["coreAttrs", "extraAttrs", "filterValues", "sampleN", "poolRowsHint"]
            .some((key) => prevState[key] !== this.state[key]);
        if (changed || prevProps.enhancedPoolId !== this.props.enhancedPoolId ||
            prevProps.datasetId !== this.props.datasetId) {
            this.refreshSkylineCount();
        }
        if (
            prevProps.enhancedPoolId !== this.props.enhancedPoolId ||
            prevProps.datasetId !== this.props.datasetId
        ) {
            this.loadPoolAttrs(this.props.enhancedPoolId);
        }
        if (prevProps.disabled !== this.props.disabled && !this.props.disabled) {
            this.emitChange();
        }
        if (prevProps.prefill !== this.props.prefill && this.props.prefill) {
            this.applyPrefill(this.props.prefill);
        }
    }

    componentWillUnmount() {
        clearTimeout(this._skylineTimer);
        this._skylineRequest = (this._skylineRequest || 0) + 1;
    }

    refreshSkylineCount = () => {
        clearTimeout(this._skylineTimer);
        const request = this._skylineRequest = (this._skylineRequest || 0) + 1;
        this.setState({ strictSkylineCount: null });
        if (!this.props.enhancedPoolId) return;
        this._skylineTimer = setTimeout(async () => {
            try {
                const result = await estimateCandidatePool(this.props.datasetId || "ukaudi", {
                    enhanced_pool_id: this.props.enhancedPoolId,
                    attributes: [...this.state.coreAttrs, ...this.state.extraAttrs],
                    filter_values: this.state.filterValues,
                    n: this.state.sampleN,
                });
                if (request === this._skylineRequest) {
                    this.setState({ strictSkylineCount: result.strict_skyline_size });
                }
            } catch (e) {
                // Keep an unavailable count distinct from a genuine zero.
            }
        }, 300);
    };

    applyPrefill = (prefill) => {
        if (!prefill) return;
        const cores = prefill.selected_core_attributes || prefill.core_attrs || this.state.coreAttrs;
        const extras = (prefill.selected_supplement_attributes || prefill.extra_attrs || []).map(
            (a) => String(a).toLowerCase()
        );
        const filters = (prefill.filter_attrs || []).map((a) => String(a));
        this.setState(
            {
                brandId: prefill.brand_id || this.state.brandId,
                sampleN: prefill.sample_n != null ? Number(prefill.sample_n) : this.state.sampleN,
                seed: prefill.seed != null ? Number(prefill.seed) : this.state.seed,
                poolMode: prefill.pool_mode || prefill.candidate_pool_strategy || this.state.poolMode,
                poolMultiplier:
                    prefill.pool_multiplier != null
                        ? Number(prefill.pool_multiplier)
                        : this.state.poolMultiplier,
                extraAttrs: extras.filter((a) => !filters.map((f) => f.toLowerCase()).includes(a)),
                filterAttrs: filters,
                filterValues: prefill.filter_values || this.state.filterValues,
                preferenceDirections:
                    prefill.preference_directions || this.state.preferenceDirections,
                useLegacyCar: !!prefill.use_legacy_car,
            },
            () => this.emitChange()
        );
    };

    loadPoolAttrs = (enhancedPoolId) => {
        const datasetId = this.props.datasetId || "ukaudi";
        if (!enhancedPoolId) {
            this.setState(
                {
                    coreAttrs: [...LEGACY_CORE],
                    structuredExtras: ["mpg", "engineSize"],
                    textExtras: [],
                    filterExtras: [],
                    filterValueOptions: {},
                    textExtras: [],
                    poolAttrsLegacyFallback: true,
                    poolAttrsError: null,
                    sourceCore4ConfigId: null,
                },
                () => this.emitChange()
            );
            return;
        }
        fetchQueryConfigAttrs(datasetId, enhancedPoolId)
            .then((data) => {
                const prefill = this.props.prefill;
                const core =
                    (prefill &&
                        prefill.selected_core_attributes &&
                        prefill.selected_core_attributes.length &&
                        prefill.selected_core_attributes) ||
                    data.selected_core_attributes ||
                    LEGACY_CORE;
                const extras = (
                    (prefill && prefill.selected_supplement_attributes) ||
                    this.state.extraAttrs ||
                    []
                ).filter(
                    (a) => !core.map((c) => String(c).toLowerCase()).includes(String(a).toLowerCase())
                );
                const filterSet = new Set(
                    (data.filter_only_candidates || []).map((a) => String(a).toLowerCase())
                );
                const savedFilters = (prefill && prefill.filter_attrs) || this.state.filterAttrs || [];
                this.setState(
                    {
                        coreAttrs: core,
                        structuredExtras: data.structured_extra_candidates || [],
                        filterExtras: data.filter_only_candidates || [],
                        textExtras: data.text_enhanced_attributes || [],
                        poolAttrsLegacyFallback: !!data.legacy_fallback,
                        poolAttrsError: null,
                        sourceCore4ConfigId: data.source_core4_config_id || null,
                        preferenceDirections: data.preference_directions || {},
                        supplementSelectMax: data.supplement_select_max || 3,
                        poolRowsHint:
                            data.pool_size != null ? Number(data.pool_size) : null,
                        extraAttrs: extras.filter(
                            (a) => !filterSet.has(String(a).toLowerCase())
                        ),
                        filterAttrs: [
                            ...new Set(
                                [
                                    ...savedFilters,
                                    ...extras.filter((a) => filterSet.has(String(a).toLowerCase())),
                                ].filter(Boolean)
                            ),
                        ],
                        filterValueOptions: data.filter_value_options || {},
                    },
                    () => {
                        this.emitChange();
                        if (this.props.onPoolAttrsLoaded) {
                            this.props.onPoolAttrsLoaded(data);
                        }
                    }
                );
            })
            .catch((e) => {
                this.setState(
                    {
                        coreAttrs: [...LEGACY_CORE],
                        structuredExtras: ["mpg", "engineSize"],
                        filterExtras: [],
                        filterValueOptions: {},
                        textExtras: [],
                        poolAttrsLegacyFallback: true,
                        poolAttrsError: String(e && e.message ? e.message : e),
                        sourceCore4ConfigId: null,
                        preferenceDirections: {},
                    },
                    () => this.emitChange()
                );
            });
    };

    fetchCatalog = () => {
        const ws = new WebSocket("ws://localhost:8000/");
        ws.onopen = () => ws.send(JSON.stringify({ type: "catalog" }));
        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                if (data.type === "dataset_catalog") {
                    const brands = data.brands || [];
                    const first = brands.find((b) => b.available) || brands[0];
                    const sizes = data.sample_sizes || [100, 200];
                    const saved = this.props.mode === "infer" ? loadLastTrainingDataset() : null;
                    const prefill = this.props.prefill;
                    const brandOk =
                        (prefill && brands.some((b) => b.id === prefill.brand_id && b.available)) ||
                        (saved && brands.some((b) => b.id === saved.brand_id && b.available));
                    const sampleFromPrefill =
                        prefill && prefill.sample_n != null ? Number(prefill.sample_n) : null;
                    const sampleN =
                        sampleFromPrefill != null
                            ? sampleFromPrefill
                            : saved && sizes.includes(Number(saved.sample_n))
                              ? Number(saved.sample_n)
                              : sizes[0] || 100;
                    this.setState(
                        {
                            catalog: data,
                            brandId: brandOk
                                ? (prefill && prefill.brand_id) || saved.brand_id
                                : first
                                  ? first.id
                                  : "audi",
                            sampleN,
                            seed:
                                (prefill && prefill.seed != null
                                    ? Number(prefill.seed)
                                    : null) ||
                                (saved && saved.seed) ||
                                data.default_seed ||
                                42,
                            extraAttrs:
                                prefill && Array.isArray(prefill.selected_supplement_attributes)
                                    ? prefill.selected_supplement_attributes.map((a) =>
                                          String(a).toLowerCase()
                                      )
                                    : saved && Array.isArray(saved.extra_attrs)
                                      ? saved.extra_attrs
                                      : [],
                            recommendMeta: null,
                            poolMode:
                                (prefill &&
                                    (prefill.pool_mode || prefill.candidate_pool_strategy)) ||
                                (saved && saved.pool_mode) ||
                                data.default_pool_mode ||
                                "near_skyline",
                            poolMultiplier:
                                (prefill && prefill.pool_multiplier != null
                                    ? Number(prefill.pool_multiplier)
                                    : null) ||
                                (data.default_pool_multiplier != null
                                    ? data.default_pool_multiplier
                                    : 2.5),
                            poolMinExtra:
                                data.default_pool_min_extra != null
                                    ? data.default_pool_min_extra
                                    : 50,
                            catalogError: null,
                            // Prefer snapshot core; fall back to catalog only if no pool yet
                            coreAttrs: this.props.enhancedPoolId
                                ? (prefill &&
                                  prefill.selected_core_attributes &&
                                  prefill.selected_core_attributes.length
                                      ? prefill.selected_core_attributes
                                      : this.state.coreAttrs)
                                : (prefill && prefill.selected_core_attributes) ||
                                  (saved && saved.core_attrs) ||
                                  data.core_attrs ||
                                  LEGACY_CORE,
                            preferenceDirections:
                                (prefill && prefill.preference_directions) ||
                                this.state.preferenceDirections,
                            useLegacyCar: !!(prefill && prefill.use_legacy_car),
                        },
                        () => {
                            this.emitChange();
                            this._allowPersist = this.props.mode !== "infer";
                            if (saved && saved.enhanced_pool_id && this.props.mode === "infer") {
                                this.loadPoolAttrs(saved.enhanced_pool_id);
                            }
                        }
                    );
                    try {
                        ws.close();
                    } catch (e) {
                        /* ignore */
                    }
                }
            } catch (e) {
                this.setState({ catalogError: String(e) });
            }
        };
        ws.onerror = () => {
            this.setState({
                catalogError: "Cannot reach backend catalog (ws://localhost:8000)",
            });
        };
        ws.onclose = () => {};
    };

    currentBrand = () => {
        const { catalog, brandId } = this.state;
        if (!catalog) return null;
        return (catalog.brands || []).find((b) => b.id === brandId) || null;
    };

    poolTargetFor = (sampleN) => {
        const { catalog, poolMultiplier, poolMinExtra } = this.state;
        const mult =
            catalog && catalog.default_pool_multiplier != null
                ? catalog.default_pool_multiplier
                : poolMultiplier;
        const extra =
            catalog && catalog.default_pool_min_extra != null
                ? catalog.default_pool_min_extra
                : poolMinExtra;
        return Math.max(Math.floor(sampleN * mult), sampleN + extra);
    };

    buildConfigId = () => {
        const { useLegacyCar, sampleN, seed, extraAttrs, poolMode, coreAttrs } = this.state;
        if (useLegacyCar) return "car";
        const brand = this.currentBrand();
        const core = coreAttrs && coreAttrs.length ? coreAttrs : LEGACY_CORE;
        const extrasSorted = [...extraAttrs].map((a) => a.toLowerCase()).sort();
        const attributes = [...core, ...extrasSorted];
        const datasetId = this.props.datasetId || "ukaudi";
        const prefix =
            datasetId === "ukaudi" || datasetId === "uk_audi" || datasetId === "audi"
                ? brand
                    ? brand.prefix
                    : "ukaudi"
                : datasetId;
        const mode = poolMode || "near_skyline";
        if (mode === "strict" || mode === "strict_skyline") {
            return `${prefix}_s${seed}_n${sampleN}_strict_attrs-${attributes.join("-")}`;
        }
        const poolTarget = this.poolTargetFor(sampleN);
        return `${prefix}_s${seed}_n${sampleN}_pool${poolTarget}_near_attrs-${attributes.join("-")}`;
    };

    emitChange = () => {
        if (!this.props.onChange) return;
        const {
            useLegacyCar,
            brandId,
            sampleN,
            seed,
            extraAttrs,
            filterAttrs,
            poolMode,
            poolMultiplier,
            poolMinExtra,
            recommendMeta,
            coreAttrs,
            poolAttrsLegacyFallback,
            sourceCore4ConfigId,
        } = this.state;
        const brand = this.currentBrand();
        const core = coreAttrs && coreAttrs.length ? coreAttrs : LEGACY_CORE;
        const extrasSorted = [...extraAttrs].map((a) => a.toLowerCase()).sort();
        const attributes = [...core, ...extrasSorted];
        const datasetId = this.props.datasetId || "ukaudi";
        const prefix =
            datasetId === "ukaudi" || datasetId === "uk_audi" || datasetId === "audi"
                ? brand
                    ? brand.prefix
                    : "ukaudi"
                : datasetId;
        const configId = this.buildConfigId();
        const poolTarget = this.poolTargetFor(sampleN);
        const enhancedPoolId =
            this.props.enhancedPoolId ||
            (this.props.mode === "infer" &&
                loadLastTrainingDataset() &&
                loadLastTrainingDataset().enhanced_pool_id) ||
            null;

        this.props.onChange({
            use_legacy_car: useLegacyCar,
            brand_id: brandId,
            brand_label: brand ? brand.label : undefined,
            sample_n: sampleN,
            seed,
            extra_attrs: extrasSorted,
            filter_attrs: [...(filterAttrs || [])],
            filter_values: { ...(this.state.filterValues || {}) },
            core_attrs: core,
            selected_core_attributes: core,
            attributes,
            config_id: configId,
            dim: attributes.length,
            prefix,
            pool_mode: poolMode || "near_skyline",
            pool_target: poolTarget,
            pool_multiplier: poolMultiplier,
            pool_min_extra: poolMinExtra,
            enhanced_pool_id: enhancedPoolId || undefined,
            dataset_id: this.props.datasetId || "ukaudi",
            dataset_label: datasetDisplayLabel(this.props.datasetId || "ukaudi"),
            legacy_core_fallback: !!poolAttrsLegacyFallback,
            source_core4_config_id: sourceCore4ConfigId || undefined,
            attribute_recommendation: recommendMeta || undefined,
        });
        if (this.props.mode !== "infer" && this._allowPersist) {
            saveLastTrainingDataset({
                brand_id: brandId,
                sample_n: sampleN,
                seed,
                extra_attrs: extrasSorted,
                filter_attrs: [...(filterAttrs || [])],
                filter_values: { ...(this.state.filterValues || {}) },
                core_attrs: core,
                attributes,
                config_id: configId,
                pool_mode: poolMode || "near_skyline",
                use_legacy_car: useLegacyCar,
                enhanced_pool_id: enhancedPoolId || undefined,
                dataset_id: this.props.datasetId || undefined,
            });
        }
    };

    setField = (patch) => {
        this.setState(patch, () => this.emitChange());
    };

    handleModalConfirm = (selected, meta) => {
        const maxN = (this.state.catalog && this.state.catalog.supplement_select_max) || 3;
        const coreLower = (this.state.coreAttrs || []).map((c) => String(c).toLowerCase());
        const filterSet = new Set(
            (this.state.filterExtras || []).map((a) => String(a).toLowerCase())
        );
        const picked = (selected || [])
            .filter((a) => !coreLower.includes(String(a).toLowerCase()))
            .slice(0, maxN);
        const extras = picked.filter((a) => !filterSet.has(String(a).toLowerCase()));
        const filters = picked.filter((a) => filterSet.has(String(a).toLowerCase()));
        const rawValues = (meta && meta.filter_values) || {};
        const filterValues = {};
        filters.forEach((name) => {
            const vals =
                rawValues[name] ||
                rawValues[String(name).toLowerCase()] ||
                [];
            if (vals.length) filterValues[name] = vals;
        });
        this.setState(
            {
                extraAttrs: extras,
                filterAttrs: filters,
                filterValues,
                recommendMeta: meta || null,
                modalOpen: false,
            },
            () => this.emitChange()
        );
    };

    clearExtras = () => {
        this.setField({ extraAttrs: [], filterAttrs: [], filterValues: {}, recommendMeta: null });
    };

    formatDirection = (attr) => {
        const dirs = this.state.preferenceDirections || {};
        const raw = dirs[attr] || "";
        if (raw === "higher_is_better" || raw === "higher_better") return "higher is better";
        if (raw === "lower_is_better" || raw === "lower_better") return "lower is better";
        return raw || "direction not set";
    };

    render() {
        const { disabled, mode, enhancedPoolId, hideConfigPreview, layout } = this.props;
        const isInfer = mode === "infer";
        const workspace = layout === "queryWorkspace";
        const {
            catalog,
            catalogError,
            brandId,
            sampleN,
            extraAttrs,
            filterAttrs,
            filterValues,
            filterValueOptions,
            filterExtras,
            useLegacyCar,
            poolMode,
            modalOpen,
            coreAttrs,
            structuredExtras,
            textExtras,
            poolAttrsLegacyFallback,
            poolAttrsError,
            coreDetailsOpen,
            supplementSelectMax,
            poolRowsHint,
            sampleCustomMode,
            sampleCustomValue,
        } = this.state;
        const brand = this.currentBrand();
        const opacity = disabled ? 0.65 : 1;
        const core = coreAttrs && coreAttrs.length ? coreAttrs : LEGACY_CORE;
        const sizes = (catalog && catalog.sample_sizes) || [100, 200];
        const preview = this.buildConfigId();
        const poolTarget = this.poolTargetFor(sampleN);
        const maxExtras =
            supplementSelectMax ||
            (catalog && catalog.supplement_select_max) ||
            3;
        const defaults = (catalog && catalog.attribute_recommend_defaults) || undefined;
        const effectiveEnhancedId =
            enhancedPoolId ||
            (isInfer && loadLastTrainingDataset() && loadLastTrainingDataset().enhanced_pool_id) ||
            null;
        const settingsDisabled = disabled || useLegacyCar;
        const supplementDisabled =
            disabled || useLegacyCar || (!isInfer && !enhancedPoolId);
        const datasetLabel = datasetDisplayLabel(this.props.datasetId || "ukaudi");

        const brandSelect = (
            <label className="qc-field">
                Brand{" "}
                <select
                    disabled={settingsDisabled}
                    value={brandId}
                    onChange={(e) =>
                        this.setField({
                            brandId: e.target.value,
                            extraAttrs: [],
                            recommendMeta: null,
                        })
                    }
                >
                    {(catalog
                        ? catalog.brands
                        : [{ id: "audi", label: "Audi", available: true }]
                    ).map((b) => (
                        <option key={b.id} value={b.id} disabled={!b.available}>
                            {b.label}
                            {!b.available ? " (soon)" : ""}
                        </option>
                    ))}
                </select>
            </label>
        );

        const sampleSelect = (
            <label className="qc-field">
                Sample n{" "}
                <select
                    disabled={settingsDisabled}
                    value={sampleN}
                    onChange={(e) =>
                        this.setField({ sampleN: parseInt(e.target.value, 10) })
                    }
                >
                    {sizes.map((n) => (
                        <option key={n} value={n}>
                            {n}
                        </option>
                    ))}
                </select>
            </label>
        );

        const strategySelect = (
            <label className="qc-field">
                Candidate pool strategy{" "}
                <select
                    disabled={settingsDisabled}
                    value={poolMode || "near_skyline"}
                    onChange={(e) => this.setField({ poolMode: e.target.value })}
                >
                    <option value="near_skyline">near-skyline (×2.5)</option>
                    <option value="strict">strict skyline</option>
                </select>
            </label>
        );

        const coreBlock = (
            <div className="qc-core-block">
                <span>
                    core ({core.join(", ")}) · supplements (
                    {extraAttrs && extraAttrs.length ? extraAttrs.join(", ") : "none"})
                    {!useLegacyCar && poolMode !== "strict" ? ` · candidate pool≈${poolTarget}` : ""}
                </span>
                <button
                    type="button"
                    className="qc-link-btn"
                    onClick={() => this.setState({ coreDetailsOpen: !coreDetailsOpen })}
                >
                    {coreDetailsOpen ? "Hide details" : "View details"}
                </button>
                {coreDetailsOpen && (
                    <ul className="qc-core-list">
                        {core.map((a) => (
                            <li key={a}>
                                {a} — {this.formatDirection(a)}
                            </li>
                        ))}
                        {(extraAttrs || []).map((a) => (
                            <li key={`sup-${a}`}>
                                {a} (supplement) — {this.formatDirection(a)}
                            </li>
                        ))}
                    </ul>
                )}
                {poolAttrsLegacyFallback && (
                    <div className="qc-legacy-warn">
                        Legacy fallback: this enhanced pool has no saved core snapshot (or
                        snapshot was backfilled). Core attributes are inferred from legacy
                        defaults.
                        {poolAttrsError ? ` (${poolAttrsError})` : ""}
                    </div>
                )}
            </div>
        );

        const supplementBtn = (
            <button
                type="button"
                className="qc-supplement-btn"
                disabled={supplementDisabled}
                onClick={() => this.setState({ modalOpen: true })}
                title={
                    !isInfer && !enhancedPoolId
                        ? "Select an enhanced pool first"
                        : undefined
                }
            >
                {isInfer ? "View / Edit Supplement Attributes" : "Add Supplement Attributes"}
            </button>
        );

        const selectedSupplements = [...(extraAttrs || []), ...(filterAttrs || [])];
        const supplementSummary = (
            <span className="qc-supplement-summary">
                Selected: {selectedSupplements.length} / {maxExtras}
                {" · "}
                {selectedSupplements.length
                    ? `Supplement attributes: ${selectedSupplements.join(", ")}`
                    : "Supplement attributes: none selected"}
                {(filterAttrs || []).length
                    ? ` · filter: ${filterAttrs
                          .map((a) => {
                              const vals = (filterValues && filterValues[a]) || [];
                              return vals.length
                                  ? `${a}=${vals.slice(0, 4).join("|")}${
                                        vals.length > 4 ? "…" : ""
                                    }`
                                  : a;
                          })
                          .join(", ")}`
                    : ""}
                {selectedSupplements.length > 0 && (
                    <button
                        type="button"
                        disabled={settingsDisabled}
                        onClick={this.clearExtras}
                        className="qc-link-btn"
                    >
                        Clear
                    </button>
                )}
            </span>
        );

        const modals = (
            <>
                {catalogError && (
                    <span style={{ color: "#b00020", fontSize: 12 }}>{catalogError}</span>
                )}
                {modalOpen && !isInfer && (
                    <SupplementAttrModal
                        defaults={defaults}
                        initialSelected={selectedSupplements}
                        maxSelect={maxExtras}
                        enhancedPoolId={effectiveEnhancedId}
                        datasetId={this.props.datasetId || "ukaudi"}
                        coreAttributes={core}
                        structuredExtras={structuredExtras}
                        filterExtras={filterExtras}
                        filterValueOptions={filterValueOptions}
                        initialFilterValues={filterValues}
                        textExtras={textExtras}
                        onClose={() => this.setState({ modalOpen: false })}
                        onConfirm={this.handleModalConfirm}
                    />
                )}
                {modalOpen && isInfer && (
                    <InferenceAttrModal
                        initialSelected={selectedSupplements}
                        maxSelect={maxExtras}
                        lastTraining={loadLastTrainingDataset()}
                        filterAttrs={filterExtras}
                        filterValueOptions={filterValueOptions}
                        initialFilterValues={filterValues}
                        structuredAttrs={
                            structuredExtras.length
                                ? structuredExtras
                                : (brand && brand.structured_extra_attrs) || ["mpg", "engineSize"]
                        }
                        textAttrs={
                            textExtras.length
                                ? textExtras
                                : (brand && brand.text_extra_attrs) || []
                        }
                        coreAttributes={core}
                        onClose={() => this.setState({ modalOpen: false })}
                        onConfirm={(selected, meta) =>
                            this.handleModalConfirm(selected, meta || null)
                        }
                    />
                )}
            </>
        );

        if (workspace) {
            return (
                <div className="qc-picker-workspace qc-cd-row" style={{ opacity }}>
                    <div className="qc-block qc-block--c">
                        <h5 className="qc-block-title">
                            C. Build Training Candidate Set
                        </h5>
                        <p className="qc-block-help">
                            The selected enhanced pool defines the source entities. The selected
                            attributes define the utility space. The system then applies prior
                            fallback for selected text-enhanced attributes, builds a candidate
                            pool (strategy below), and samples the final training set for
                            algorithm_input. Closed-world size is fixed by the Enhanced Pool above.
                        </p>
                        <div className="qc-flow-strip" aria-label="pipeline">
                            A Enhanced Pool → D Attributes → Prior fallback → Candidate Pool
                            Strategy → Training sample size → algorithm_input
                        </div>

                        <div className="qc-readonly-grid qc-readonly-grid--4">
                            <div>
                                <span className="qc-ro-label">Dataset / Brand</span>
                                <span className="qc-ro-value">{datasetLabel}</span>
                            </div>
                            <div>
                                <span className="qc-ro-label">Enhanced pool</span>
                                <span className="qc-ro-value">
                                    <code>{enhancedPoolId || "—"}</code>
                                </span>
                            </div>
                            <div>
                                <span className="qc-ro-label">Pool rows</span>
                                <span className="qc-ro-value">
                                    {poolRowsHint != null ? poolRowsHint : "—"}
                                </span>
                            </div>
                            <div>
                                <span className="qc-ro-label">Core (from pool)</span>
                                <span className="qc-ro-value">{core.join(", ")}</span>
                            </div>
                        </div>

                        <div className="qc-strategy-block">
                            <div className="qc-field-label">Candidate Pool Strategy</div>
                            <label className="qc-radio-card">
                                <input
                                    type="radio"
                                    name="poolStrategy"
                                    disabled={settingsDisabled}
                                    checked={(poolMode || "near_skyline") === "near_skyline"}
                                    onChange={() => this.setField({ poolMode: "near_skyline" })}
                                />
                                <span>
                                    <strong>near-skyline (recommended)</strong>
                                    <span className="qc-radio-desc">
                                        Keep all skyline points when fewer than the sample size,
                                        then sample the remainder from near-skyline candidates.
                                        Otherwise, sample only skyline points.
                                    </span>
                                </span>
                            </label>
                            <label className="qc-radio-card">
                                <input
                                    type="radio"
                                    name="poolStrategy"
                                    disabled={settingsDisabled}
                                    checked={poolMode === "strict"}
                                    onChange={() => this.setField({ poolMode: "strict" })}
                                />
                                <span>
                                    <strong>strict skyline ({this.state.strictSkylineCount == null
                                        ? "count unavailable"
                                        : `${this.state.strictSkylineCount} points`})</strong>
                                    <span className="qc-radio-desc">
                                        Use only Pareto skyline entities. Cleaner pool, but may be
                                        too small for larger sample sizes.
                                    </span>
                                </span>
                            </label>
                        </div>

                        <div className="qc-sample-block">
                            <div className="qc-field-label">Training sample size</div>
                            <p className="qc-field-hint">
                                Number of entities exported to algorithm_input. Sampling is from
                                the candidate pool after the strategy above — it does{" "}
                                <strong>not</strong> change the selected enhanced pool.
                            </p>
                            <div className="qc-sample-options">
                                {sizes.map((n) => (
                                    <label key={n} className="qc-chip">
                                        <input
                                            type="radio"
                                            name="sampleN"
                                            disabled={settingsDisabled}
                                            checked={!sampleCustomMode && sampleN === n}
                                            onChange={() =>
                                                this.setField({
                                                    sampleN: n,
                                                    sampleCustomMode: false,
                                                    sampleCustomValue: "",
                                                })
                                            }
                                        />{" "}
                                        {n}
                                    </label>
                                ))}
                                <label className="qc-chip">
                                    <input
                                        type="radio"
                                        name="sampleN"
                                        disabled={settingsDisabled}
                                        checked={!!sampleCustomMode}
                                        onChange={() =>
                                            this.setState({ sampleCustomMode: true }, () => {
                                                const v = parseInt(sampleCustomValue, 10);
                                                if (Number.isFinite(v) && v > 0) {
                                                    this.setField({ sampleN: v });
                                                }
                                            })
                                        }
                                    />{" "}
                                    Custom…
                                </label>
                                {sampleCustomMode ? (
                                    <input
                                        type="number"
                                        className="qc-custom-n"
                                        min={1}
                                        disabled={settingsDisabled}
                                        value={sampleCustomValue}
                                        placeholder="e.g. 150"
                                        onChange={(e) => {
                                            const raw = e.target.value;
                                            this.setState({ sampleCustomValue: raw });
                                            const v = parseInt(raw, 10);
                                            if (Number.isFinite(v) && v > 0) {
                                                this.setField({
                                                    sampleN: v,
                                                    sampleCustomMode: true,
                                                });
                                            }
                                        }}
                                    />
                                ) : null}
                            </div>
                        </div>
                    </div>
                    <div className="qc-block qc-block--d">
                        <h5 className="qc-block-title">D. Supplement Attributes</h5>
                        <p className="qc-block-help">
                            Add up to 3 supplements. Nominal filters shrink the pool by
                            category value, then skyline runs on Core + numeric supplements.
                        </p>
                        <p className="qc-block-help qc-d-skyline-note">
                            Changing supplement attributes may change the skyline and available
                            candidate pool size.
                        </p>
                        <div className="qc-row qc-row--stack">
                            {supplementBtn}
                            {supplementSummary}
                        </div>
                        {coreBlock}
                    </div>
                    {modals}
                    {!hideConfigPreview && (
                        <code className="qc-config-code">{preview}</code>
                    )}
                </div>
            );
        }

        return (
            <div
                style={{
                    display: "flex",
                    flexWrap: "wrap",
                    alignItems: "center",
                    gap: "8px 12px",
                    opacity,
                }}
            >
                {brandSelect}
                {sampleSelect}
                {strategySelect}
                {coreBlock}
                {supplementBtn}
                {supplementSummary}
                <label style={{ fontSize: 12 }}>
                    <input
                        type="checkbox"
                        disabled={disabled}
                        checked={useLegacyCar}
                        onChange={(e) =>
                            this.setField({
                                useLegacyCar: e.target.checked,
                                extraAttrs: e.target.checked ? [] : this.state.extraAttrs,
                                recommendMeta: e.target.checked ? null : this.state.recommendMeta,
                            })
                        }
                    />{" "}
                    legacy car.txt
                </label>
                {!hideConfigPreview && (
                    <code
                        style={{
                            fontSize: 11,
                            background: "#f0f0f0",
                            padding: "2px 6px",
                            borderRadius: 4,
                        }}
                    >
                        {preview}
                    </code>
                )}
                {modals}
            </div>
        );
    }
}

export default DatasetConfigPicker;
