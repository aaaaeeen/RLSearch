import React, { Component } from "react";
import "./../css/SupplementAttrModal.css";

const METRIC_ORDER = [
    "coverage",
    "confidence",
    "variance",
    "non_redundancy",
    "interpretability",
];

const DEFAULT_SLIDERS = {
    coverage: 20,
    confidence: 25,
    variance: 20,
    non_redundancy: 25,
    interpretability: 10,
};

const SLIDER_HINTS = {
    coverage: {
        label: "Coverage",
        high: "Higher: prefer attributes with more complete values and fewer missing entries.",
        low: "Lower: allow sparser but more distinctive attributes.",
    },
    confidence: {
        label: "Confidence",
        high: "Higher: prefer attributes with clearer extraction evidence and higher confidence.",
        low: "Lower: allow weaker evidence that may still be informative.",
    },
    variance: {
        label: "Discriminability",
        high: "Higher: prefer attributes that separate cars more clearly.",
        low: "Lower: allow attributes with milder score differences.",
    },
    non_redundancy: {
        label: "Complementarity",
        high: "Higher: prefer attributes that add new information beyond original fields.",
        low: "Lower: allow attributes related to mpg, mileage, price, etc.",
    },
    interpretability: {
        label: "Interpretability",
        high: "Higher: prefer clear semantics that are easy to explain in the UI.",
        low: "Lower: allow more technical attributes that are harder to explain.",
    },
};

/** Mirror backend preference_summary — updates locally as sliders move. */
function buildPreferenceSummary(sliders) {
    const raw = { ...DEFAULT_SLIDERS, ...(sliders || {}) };
    let total = 0;
    METRIC_ORDER.forEach((k) => {
        total += Math.max(0, Number(raw[k]) || 0);
    });
    const weights = {};
    if (total <= 1e-12) {
        const d = DEFAULT_SLIDERS;
        const dt = METRIC_ORDER.reduce((s, k) => s + d[k], 0);
        METRIC_ORDER.forEach((k) => {
            weights[k] = d[k] / dt;
        });
        return "Using default preferences: emphasize confidence and complementarity, with moderate coverage and discriminability.";
    }
    METRIC_ORDER.forEach((k) => {
        weights[k] = Math.max(0, Number(raw[k]) || 0) / total;
    });
    const ordered = METRIC_ORDER.slice().sort((a, b) => weights[b] - weights[a]);
    const top = ordered.filter((k) => weights[k] > 0).slice(0, 2);
    if (!top.length) {
        return "Using default preferences: emphasize confidence and complementarity, with moderate coverage and discriminability.";
    }
    if (top.length === 1) {
        const focus = SLIDER_HINTS[top[0]].label;
        return (
            `You currently emphasize ${focus}, so recommendations prioritize that criterion; ` +
            "other criteria have lower weight and are relaxed."
        );
    }
    const a = SLIDER_HINTS[top[0]].label;
    const b = SLIDER_HINTS[top[1]].label;
    const covW = weights.coverage;
    const covNote =
        covW >= 0.22
            ? "Coverage is weighted high, so more complete attributes are preferred."
            : covW >= 0.12
              ? "Coverage is moderate, so limited missing values are acceptable."
              : "Coverage weight is low, so sparser distinctive attributes are allowed.";
    return `You currently emphasize ${a} and ${b}, so recommendations prioritize those aspects; ${covNote}`;
}

/**
 * Training-front modal: 5 preference sliders → weighted Top3 → pick ≤3 supplements.
 */
class SupplementAttrModal extends Component {
    constructor(props) {
        super(props);
        const defaults = (props.defaults && { ...DEFAULT_SLIDERS, ...props.defaults }) || {
            ...DEFAULT_SLIDERS,
        };
        this.state = {
            sliders: { ...defaults },
            preferenceSummary: buildPreferenceSummary(defaults),
            selected: Array.isArray(props.initialSelected) ? [...props.initialSelected] : [],
            filterValues: { ...(props.initialFilterValues || {}) },
            filterSearch: {},
            result: null,
            loading: false,
            error: null,
            showMoreText: false,
            policyDetailsOpen: false,
            lastRecommendMeta: null,
        };
        this._ws = null;
    }

    componentDidMount() {
        this.fetchRecommend();
    }

    componentWillUnmount() {
        this._closeWs();
    }

    _closeWs = () => {
        if (this._ws) {
            try {
                this._ws.close();
            } catch (e) {
                /* ignore */
            }
            this._ws = null;
        }
    };

    fetchRecommend = () => {
        this._closeWs();
        this.setState({ loading: true, error: null });
        const ws = new WebSocket("ws://localhost:8000/");
        this._ws = ws;
        ws.onopen = () => {
            const payload = {
                type: "recommend_attributes",
                sliders: this.state.sliders,
                top_k: 3,
            };
            if (this.props.enhancedPoolId) {
                payload.enhanced_pool_id = this.props.enhancedPoolId;
                payload.dataset_id = this.props.datasetId || "ukaudi";
            }
            ws.send(JSON.stringify(payload));
        };
        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                if (data.type === "attribute_recommend_error") {
                    this.setState({ loading: false, error: data.message || "Recommendation failed" });
                    return;
                }
                if (data.type === "attribute_recommend") {
                    const topNames = (data.recommended_top || []).map((t) => t.name);
                    let selected = this.state.selected.filter(Boolean);
                    if (selected.length === 0 && topNames.length) {
                        selected = topNames.slice(0, data.supplement_select_max || 3);
                    }
                    const maxN = data.supplement_select_max || 3;
                    selected = selected.slice(0, maxN);
                    this.setState((prev) => ({
                        loading: false,
                        result: data,
                        selected,
                        lastRecommendMeta: {
                            weights_normalized: data.weights_normalized,
                            sliders: prev.sliders,
                            preference_summary: prev.preferenceSummary,
                            recommended_top: data.recommended_top,
                            core_attributes: data.core_attributes,
                            structured_extra_attributes: data.structured_extra_attributes,
                            candidate_text_attributes: data.candidate_text_attributes,
                        },
                        error: null,
                    }));
                }
            } catch (e) {
                this.setState({ loading: false, error: String(e) });
            } finally {
                try {
                    ws.close();
                } catch (e2) {
                    /* ignore */
                }
            }
        };
        ws.onerror = () => {
            this.setState({
                loading: false,
                error: "Cannot reach backend (ws://localhost:8000) for attribute recommendation",
            });
        };
    };

    setSlider = (key, value) => {
        this.setState((prev) => {
            const sliders = { ...prev.sliders, [key]: Number(value) };
            return {
                sliders,
                preferenceSummary: buildPreferenceSummary(sliders),
            };
        });
    };

    toggleSelect = (name) => {
        const maxN =
            (this.state.result && this.state.result.supplement_select_max) ||
            this.props.maxSelect ||
            3;
        this.setState((prev) => {
            const has = prev.selected.includes(name);
            if (has) {
                const nextValues = { ...prev.filterValues };
                delete nextValues[name];
                return {
                    selected: prev.selected.filter((x) => x !== name),
                    filterValues: nextValues,
                };
            }
            if (prev.selected.length >= maxN) {
                return null;
            }
            return { selected: [...prev.selected, name] };
        });
    };

    isFilterName = (name) => {
        const struct = (this.props.structuredExtras || []).map((a) => String(a));
        if (struct.includes(name)) return false;
        const fromProps = (this.props.filterExtras || []).map((a) => String(a));
        if (fromProps.includes(name)) return true;
        const cands = (this.state.result && this.state.result.filter_candidates) || [];
        return cands.some((c) => c.name === name);
    };

    filterOptionList = (name) => {
        const opts = (this.props.filterValueOptions || {})[name] || {};
        return opts.values || [];
    };

    toggleFilterValue = (attr, value) => {
        this.setState((prev) => {
            const cur = new Set(prev.filterValues[attr] || []);
            if (cur.has(value)) cur.delete(value);
            else cur.add(value);
            return {
                filterValues: { ...prev.filterValues, [attr]: Array.from(cur) },
            };
        });
    };

    setAllFilterValues = (attr, on) => {
        const all = this.filterOptionList(attr).map((v) => v.value);
        this.setState((prev) => ({
            filterValues: { ...prev.filterValues, [attr]: on ? all : [] },
        }));
    };

    adoptTop3 = () => {
        const top = (this.state.result && this.state.result.recommended_top) || [];
        const maxN = (this.state.result && this.state.result.supplement_select_max) || 3;
        this.setState({
            selected: top.map((t) => t.name).filter(Boolean).slice(0, maxN),
        });
    };

    handleConfirm = () => {
        const { selected, lastRecommendMeta, result, sliders, preferenceSummary, filterValues } = this.state;
        const activeFilterValues = {};
        selected.forEach((name) => {
            if (!this.isFilterName(name)) return;
            const vals = (filterValues[name] || []).filter(Boolean);
            if (vals.length) activeFilterValues[name] = vals;
        });
        const meta = {
            ...(lastRecommendMeta || {}),
            selected_supplementary_attributes: selected,
            sliders: sliders,
            weights_normalized:
                (result && result.weights_normalized) ||
                (lastRecommendMeta && lastRecommendMeta.weights_normalized),
            recommended_top3: ((result && result.recommended_top) || []).slice(0, 3).map((t) => ({
                attribute: t.name,
                score: t.recommend_score,
                reason: t.reason,
                source: t.source,
            })),
            missing_policy: "prior_fallback_confidence_weighted",
            preference_summary: preferenceSummary,
            soft_training_notes: (result && result.soft_training_notes) || null,
            filter_values: activeFilterValues,
            selected_training_notes: selected.reduce((acc, name) => {
                const all = [
                    ...((result && result.recommended_top) || []),
                    ...((result && result.text_candidates) || []),
                    ...((result && result.structured_candidates) || []),
                    ...((result && result.filter_candidates) || []),
                ];
                const hit = all.find((t) => t.name === name);
                if (hit && hit.training_notes && hit.training_notes.length) {
                    acc[name] = hit.training_notes;
                }
                return acc;
            }, {}),
        };
        if (this.props.onConfirm) {
            this.props.onConfirm(selected, meta);
        }
    };

    renderPreviewCard = (item) => (
        <div key={item.name} className="sam-preview-card">
            <div className="sam-preview-title">
                <span className="sam-rank">#{item.rank || ""}</span>
                {item.label || item.name}
                <span className="sam-badge">Recommended</span>
            </div>
            <div className="sam-attr-meta sam-score-badge">
                {item.recommend_score != null
                    ? `score ${Number(item.recommend_score).toFixed(2)}`
                    : ""}
                {item.metrics
                    ? ` · cov ${(item.metrics.coverage * 100).toFixed(0)}%`
                    : ""}
                {item.prior_n_estimate != null ? ` · prior_n≈${item.prior_n_estimate}` : ""}
            </div>
            {item.reason ? <div className="sam-attr-reason">{item.reason}</div> : null}
        </div>
    );

    renderAttrRow = (item, opts = {}) => {
        const { selected } = this.state;
        const name = item.name;
        const checked = selected.includes(name);
        const disabledPick = !checked && selected.length >= (opts.maxN || 3);
        const isRec = opts.recommendedNames && opts.recommendedNames.has(name);
        return (
            <label
                key={name}
                className={`sam-attr-row${item.passes_hard_filter === false ? " sam-attr-dim" : ""}`}
            >
                <input
                    type="checkbox"
                    checked={checked}
                    disabled={disabledPick && !checked}
                    onChange={() => this.toggleSelect(name)}
                />
                <span className="sam-attr-name">
                    {item.label || name}
                    {item.filter_only || item.is_filter_only ? (
                        <span className="sam-badge">Filter</span>
                    ) : null}
                    {isRec ? <span className="sam-badge">Recommended</span> : null}
                </span>
                <span className={`sam-attr-meta${opts.scoreBadge ? " sam-score-badge" : ""}`}>
                    {item.filter_only || item.is_filter_only
                        ? `filter only${
                              item.n_distinct_values != null
                                  ? ` · ${item.n_distinct_values} values`
                                  : ""
                          }`
                        : item.recommend_score != null
                          ? `score ${Number(item.recommend_score).toFixed(2)}`
                          : item.reject_reason
                            ? `Not ranked: ${item.reject_reason}`
                            : ""}
                    {item.metrics
                        ? ` · cov ${(item.metrics.coverage * 100).toFixed(0)}%`
                        : ""}
                    {item.prior_n_estimate != null ? ` · prior_n≈${item.prior_n_estimate}` : ""}
                </span>
                {item.reason ? <div className="sam-attr-reason">{item.reason}</div> : null}
            </label>
        );
    };

    renderFilterAttr = (item, opts = {}) => {
        const name = item.name;
        const checked = this.state.selected.includes(name);
        const options = this.filterOptionList(name);
        const picked = this.state.filterValues[name] || [];
        const pickedSet = new Set(picked);
        const q = String((this.state.filterSearch || {})[name] || "")
            .trim()
            .toLowerCase();
        const shown = q
            ? options.filter((v) => String(v.value).toLowerCase().includes(q))
            : options;
        const kept = picked.reduce((sum, val) => {
            const hit = options.find((v) => v.value === val);
            return sum + (hit ? Number(hit.count) || 0 : 0);
        }, 0);
        const nPool =
            ((this.props.filterValueOptions || {})[name] || {}).n_pool || null;
        return (
            <div key={name} className="sam-filter-block">
                {this.renderAttrRow(item, opts)}
                {checked ? (
                    <div className="sam-filter-values">
                        <div className="sam-filter-values-head">
                            <span>
                                Pick values to keep before skyline
                                {picked.length
                                    ? ` · ${picked.length} values · ${kept}${
                                          nPool != null ? ` / ${nPool}` : ""
                                      } entities`
                                    : " · none selected (required)"}
                            </span>
                            <span className="sam-filter-values-actions">
                                <button
                                    type="button"
                                    className="sam-btn ghost"
                                    onClick={() => this.setAllFilterValues(name, true)}
                                >
                                    All
                                </button>
                                <button
                                    type="button"
                                    className="sam-btn ghost"
                                    onClick={() => this.setAllFilterValues(name, false)}
                                >
                                    Clear
                                </button>
                            </span>
                        </div>
                        {options.length > 12 ? (
                            <input
                                className="sam-filter-search"
                                type="search"
                                placeholder={`Search ${name}…`}
                                value={(this.state.filterSearch || {})[name] || ""}
                                onChange={(e) =>
                                    this.setState((prev) => ({
                                        filterSearch: {
                                            ...(prev.filterSearch || {}),
                                            [name]: e.target.value,
                                        },
                                    }))
                                }
                            />
                        ) : null}
                        <div className="sam-filter-value-list">
                            {shown.length === 0 ? (
                                <p className="sam-muted">No matching values.</p>
                            ) : (
                                shown.map((v) => (
                                    <label key={v.value} className="sam-filter-value-row">
                                        <input
                                            type="checkbox"
                                            checked={pickedSet.has(v.value)}
                                            onChange={() =>
                                                this.toggleFilterValue(name, v.value)
                                            }
                                        />
                                        <span>{v.value}</span>
                                        <span className="sam-filter-count">{v.count}</span>
                                    </label>
                                ))
                            )}
                        </div>
                    </div>
                ) : null}
            </div>
        );
    };

    missingFilterValues = () => {
        return (this.state.selected || []).filter((name) => {
            if (!this.isFilterName(name)) return false;
            return !(this.state.filterValues[name] || []).length;
        });
    };

    renderDataPolicyBlock = () => {
        const { policyDetailsOpen } = this.state;
        return (
            <div className="sam-policy">
                <h4 className="sam-policy-title">Data processing policy</h4>
                <p className="sam-policy-brief">
                    <strong>Missing-value handling: </strong>
                    When Training exports algorithm_input, selected text-enhanced attributes use
                    prior fallback. Entities without clear text evidence are kept and filled with
                    the median of non-empty scores; scores with text evidence are confidence-weighted.
                </p>
                <p className="sam-policy-brief">
                    <strong>Skyline filtering: </strong>
                    The system computes a Pareto skyline from the selected attributes and
                    preference directions, removing dominated candidates so the training pool
                    focuses on entities that can still be optimal.
                </p>
                <button
                    type="button"
                    className="sam-policy-toggle"
                    onClick={() =>
                        this.setState({ policyDetailsOpen: !policyDetailsOpen })
                    }
                >
                    {policyDetailsOpen ? "▾" : "▸"} Full details
                </button>
                {policyDetailsOpen ? (
                    <div className="sam-policy-details">
                        <p>
                            <strong>Missing-value policy: </strong>
                            For each selected text-enhanced attribute, the system uses the median
                            of non-empty extracted scores as the prior. Entities without clear text
                            evidence fall back to that prior. With text evidence, the extracted
                            score and prior are confidence-weighted:
                        </p>
                        <pre className="sam-policy-formula">
                            {`adjusted_score = confidence × extracted_score + (1 - confidence) × prior`}
                        </pre>
                        <p>
                            Missing text-enhanced attributes therefore do not drop entities and are
                            not filled with a neutral 0.5. Only when an attribute is empty for every
                            entity does the system use 0.5 as a last-resort prior.
                        </p>
                        <p>
                            <strong>Skyline data policy: </strong>
                            When exporting algorithm_input, the system computes a Pareto skyline
                            from the Query Config attributes and preference directions. Dominated
                            entities are removed so interactive search is not wasted on candidates
                            that cannot be optimal.
                        </p>
                    </div>
                ) : null}
            </div>
        );
    };

    render() {
        const { onClose } = this.props;
        const {
            sliders,
            preferenceSummary,
            result,
            loading,
            error,
            selected,
            showMoreText,
        } = this.state;
        const maxN = (result && result.supplement_select_max) || this.props.maxSelect || 3;
        const top = (result && result.recommended_top) || [];
        const recommendedNames = new Set(top.map((t) => t.name));
        const byName = {};
        ((result && result.structured_candidates) || []).forEach((t) => {
            if (t && t.name) byName[t.name] = t;
        });
        ((result && result.filter_candidates) || []).forEach((t) => {
            if (t && t.name) byName[t.name] = t;
        });
        const snapFilters = this.props.filterExtras || [];
        const snapStruct = this.props.structuredExtras || [];
        const structNameSet = new Set(
            snapStruct.length
                ? snapStruct
                : ((result && result.structured_candidates) || []).map((t) => t.name)
        );
        const filterNamesList = (
            snapFilters.length
                ? snapFilters
                : ((result && result.filter_candidates) || []).map((t) => t.name)
        ).filter((name) => name && !structNameSet.has(name));
        const filterCands = filterNamesList.map(
            (name) =>
                byName[name] || {
                    name,
                    label: name,
                    filter_only: true,
                    is_filter_only: true,
                    reason: "Nominal filter: pick category values to keep before skyline.",
                }
        );
        const filterNames = new Set(filterNamesList);
        const structured = (
            snapStruct.length
                ? snapStruct.map(
                      (name) =>
                          byName[name] || {
                              name,
                              label: name,
                              is_structured_extra: true,
                              reason: "Numeric extra from the original table.",
                          }
                  )
                : (result && result.structured_candidates) || []
        ).filter((t) => t && t.name && !filterNames.has(t.name))
            .slice()
            .sort((a, b) => {
                const scoreA = a.recommend_score == null ? -Infinity : Number(a.recommend_score);
                const scoreB = b.recommend_score == null ? -Infinity : Number(b.recommend_score);
                return scoreB - scoreA;
            });
        const textAll = ((result && result.text_candidates) || []).filter(
            (t) => !filterNames.has(t.name)
        ).sort((a, b) => {
            const scoreA = a.recommend_score == null ? -Infinity : Number(a.recommend_score);
            const scoreB = b.recommend_score == null ? -Infinity : Number(b.recommend_score);
            return scoreB - scoreA;
        });
        const textOther = textAll.filter((t) => !recommendedNames.has(t.name));
        const textShown = showMoreText
            ? textAll
            : textAll.filter((t) => recommendedNames.has(t.name) || selected.includes(t.name));

        return (
            <div className="sam-backdrop" onClick={onClose}>
                <div className="sam-modal" onClick={(e) => e.stopPropagation()} role="dialog">
                    <div className="sam-header">
                        <div>
                            <h2>Select Supplement Attributes</h2>
                            <p className="sam-sub">
                                Adjust preference sliders on the left, click Re-recommend, then pick at
                                most {this.props.maxSelect || 3} supplements below. Sliders only re-rank
                                Text-enhanced Top3 — Structured supplements are listed for manual
                                selection. Export policies are under Selected supplements.
                            </p>
                        </div>
                        <button type="button" className="sam-close" onClick={onClose} aria-label="Close">
                            ×
                        </button>
                    </div>

                    <div className="sam-body">
                        <div className="sam-sliders">
                            <h3>Recommendation preferences (0–100)</h3>
                            {METRIC_ORDER.map((key) => {
                                const hint = SLIDER_HINTS[key] || {};
                                return (
                                    <div key={key} className="sam-slider-block">
                                        <div className="sam-slider-label">
                                            <span>{hint.label || key}</span>
                                            <strong>{sliders[key]}</strong>
                                        </div>
                                        <input
                                            type="range"
                                            min={0}
                                            max={100}
                                            value={sliders[key]}
                                            onChange={(e) => this.setSlider(key, e.target.value)}
                                        />
                                        <div className="sam-slider-hint">
                                            {hint.high || ""}
                                            {hint.low ? ` ${hint.low}` : ""}
                                        </div>
                                    </div>
                                );
                            })}

                            <div className="sam-pref-summary">
                                <strong>Preference explanation</strong>
                                <p>{preferenceSummary}</p>
                                <p className="sam-pref-scope">
                                    These weights only affect Text-enhanced Top3 ranking. Structured
                                    supplements are not included in automatic recommendations — select
                                    them manually in section 2.
                                </p>
                            </div>

                            <button
                                type="button"
                                className="sam-btn primary"
                                onClick={this.fetchRecommend}
                                disabled={loading}
                            >
                                {loading ? "Recommending…" : "Re-recommend with current preferences"}
                            </button>
                        </div>

                        <div className="sam-results">
                            {error && <div className="sam-error">{error}</div>}
                            {!result && loading && <div className="sam-loading">Computing recommendations…</div>}

                            {result ? (
                                <>
                                    <div className="sam-section">
                                        <h3>All optional supplements (max {maxN})</h3>
                                        <p className="sam-section-hint">
                                            Nominal filters shrink the pool by category. Structured
                                            supplements are numeric extras. Text-enhanced attributes
                                            come from generated text. Top3 ranking only applies to
                                            text-enhanced options.
                                        </p>

                                        <div className="sam-block">
                                            <h4 className="sam-subhead">1. Nominal filters</h4>
                                            <p className="sam-section-hint">
                                                Upload-time Nominal columns only. Check one, then pick
                                                the category values to keep. Filtering happens before
                                                skyline. Not a linear training dimension.
                                            </p>
                                            {filterCands.length === 0 ? (
                                                <p className="sam-muted">(none)</p>
                                            ) : (
                                                filterCands.map((t) =>
                                                    this.renderFilterAttr(t, { maxN, recommendedNames })
                                                )
                                            )}
                                        </div>

                                        <div className="sam-block">
                                            <h4 className="sam-subhead">2. Structured supplements</h4>
                                            <p className="sam-section-hint">
                                                Numeric extras from the original table. Manual pick —
                                                not covered by Top3 recommendation.
                                            </p>
                                            {structured.length === 0 ? (
                                                <p className="sam-muted">(none)</p>
                                            ) : (
                                                structured.map((t) =>
                                                    this.renderAttrRow(t, { maxN, recommendedNames, scoreBadge: true })
                                                )
                                            )}
                                        </div>

                                        <div className="sam-text-sections">
                                        <div className="sam-section sam-section-preview">
                                            <div className="sam-section-head">
                                                <h4 className="sam-subhead" style={{ margin: 0 }}>
                                                    3. Recommended preview (text Top3)
                                                </h4>
                                                <button
                                                    type="button"
                                                    className="sam-btn ghost"
                                                    onClick={this.adoptTop3}
                                                >
                                                    Adopt Top3
                                                </button>
                                            </div>
                                            <p className="sam-section-hint">
                                                Suggestion only for Text-enhanced attributes. Does not
                                                auto-select Structured or Nominal fields. Check boxes
                                                in section 4 (or Adopt Top3) to apply toward the quota.
                                            </p>
                                            {top.length ? (
                                                <div className="sam-preview-list">
                                                    {top.map((t) => this.renderPreviewCard(t))}
                                                </div>
                                            ) : null}
                                            {top.length < 3 ? (
                                                <p className="sam-top-shortfall">
                                                    {top.length === 0
                                                        ? "No candidate attributes met the ranking criteria under the current preferences. Remaining candidates can still be picked manually in section 4."
                                                        : "Remaining candidate attributes did not meet the ranking criteria under the current preferences. You can still pick them manually in section 4."}
                                                </p>
                                            ) : null}
                                        </div>

                                        <div className="sam-block">
                                            <div className="sam-section-head">
                                                <h4 className="sam-subhead" style={{ margin: 0 }}>
                                                    4. Text-enhanced
                                                </h4>
                                                <button
                                                    type="button"
                                                    className="sam-btn ghost"
                                                    onClick={() =>
                                                        this.setState({ showMoreText: !showMoreText })
                                                    }
                                                >
                                                    {showMoreText
                                                        ? "Show recommended & selected"
                                                        : `Show more candidates (${textOther.length})`}
                                                </button>
                                            </div>
                                            {textShown.length === 0 ? (
                                                <p className="sam-muted">No text candidates.</p>
                                            ) : (
                                                textShown.map((t) =>
                                                    this.renderAttrRow(t, { maxN, recommendedNames, scoreBadge: true })
                                                )
                                            )}
                                        </div>
                                        </div>
                                    </div>

                                    <div className="sam-selected">
                                        Selected supplements {selected.length}/{maxN}:{" "}
                                        {selected.length ? selected.join(", ") : "(none)"}
                                        {this.missingFilterValues().length ? (
                                            <div className="sam-attr-note">
                                                Pick at least one value for:{" "}
                                                {this.missingFilterValues().join(", ")}
                                            </div>
                                        ) : null}
                                    </div>
                                    {this.renderDataPolicyBlock()}
                                </>
                            ) : null}
                        </div>
                    </div>

                    <div className="sam-footer">
                        <button type="button" className="sam-btn" onClick={onClose}>
                            Cancel
                        </button>
                        <button
                            type="button"
                            className="sam-btn primary"
                            onClick={this.handleConfirm}
                            disabled={this.missingFilterValues().length > 0}
                        >
                            Confirm for training config
                        </button>
                    </div>
                </div>
            </div>
        );
    }
}

export default SupplementAttrModal;
