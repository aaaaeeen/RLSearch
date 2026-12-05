import React, { Component } from "react";
import "./../css/SupplementAttrModal.css";

/**
 * Inference-only picker: show last training supplements and let the user edit them.
 */
class InferenceAttrModal extends Component {
    constructor(props) {
        super(props);
        const initial = Array.isArray(props.initialSelected) ? [...props.initialSelected] : [];
        this.state = {
            selected: initial.slice(0, props.maxSelect || 3),
            filterValues: { ...(props.initialFilterValues || {}) },
            showMoreText: false,
        };
    }

    toggleSelect = (name) => {
        const maxN = this.props.maxSelect || 3;
        this.setState((prev) => {
            const has = prev.selected.includes(name);
            if (has) {
                const next = { ...prev.filterValues };
                delete next[name];
                return { selected: prev.selected.filter((x) => x !== name), filterValues: next };
            }
            if (prev.selected.length >= maxN) return null;
            return { selected: [...prev.selected, name] };
        });
    };

    toggleFilterValue = (attr, value) => {
        this.setState((prev) => {
            const cur = new Set(prev.filterValues[attr] || []);
            if (cur.has(value)) cur.delete(value);
            else cur.add(value);
            return { filterValues: { ...prev.filterValues, [attr]: Array.from(cur) } };
        });
    };

    restoreLast = () => {
        const last = (this.props.lastTraining && this.props.lastTraining.extra_attrs) || [];
        const maxN = this.props.maxSelect || 3;
        this.setState({
            selected: last.slice(0, maxN),
            filterValues: { ...((this.props.lastTraining && this.props.lastTraining.filter_values) || {}) },
            showMoreText: false,
        });
    };

    handleConfirm = () => {
        if (this.props.onConfirm) {
            this.props.onConfirm(this.state.selected, {
                filter_values: this.state.filterValues || {},
            });
        }
    };

    renderRow = (name, recommended) => {
        const { selected } = this.state;
        const maxN = this.props.maxSelect || 3;
        const checked = selected.includes(name);
        const disabledPick = !checked && selected.length >= maxN;
        return (
            <label key={name} className="sam-attr-row">
                <input
                    type="checkbox"
                    checked={checked}
                    disabled={disabledPick}
                    onChange={() => this.toggleSelect(name)}
                />
                <span className="sam-attr-name">
                    {name}
                    {recommended ? <span className="sam-badge">Last training</span> : null}
                </span>
            </label>
        );
    };

    render() {
        const { onClose, lastTraining, structuredAttrs, textAttrs, filterAttrs, maxSelect, coreAttributes } = this.props;
        const { selected, showMoreText } = this.state;
        const maxN = maxSelect || 3;
        const coreSet = new Set(
            (coreAttributes || (lastTraining && lastTraining.core_attrs) || []).map((a) =>
                String(a).toLowerCase()
            )
        );
        const filterCore = (list) =>
            (list || []).filter((name) => !coreSet.has(String(name).toLowerCase()));
        const filterList = filterCore(filterAttrs);
        const filterSet = new Set(filterList);
        const structList = filterCore(structuredAttrs).filter((name) => !filterSet.has(name));
        const textList = filterCore(textAttrs).filter((name) => !filterSet.has(name));
        const lastExtras = (lastTraining && lastTraining.extra_attrs) || [];
        const lastSet = new Set(lastExtras);
        const textShown = showMoreText
            ? textList
            : textList.filter((name) => lastSet.has(name) || selected.includes(name));

        const lastLine = lastTraining
            ? `Last training: n=${lastTraining.sample_n || "?"}, ${
                lastTraining.pool_mode === "strict" ? "strict" : "near"
              }, supplements ${lastExtras.length ? lastExtras.join(", ") : "(none)"}`
            : "No saved training config yet. Pick manually, or confirm supplements on the Training page first.";

        return (
            <div className="sam-backdrop" onClick={onClose}>
                <div className="sam-modal" onClick={(e) => e.stopPropagation()} role="dialog">
                    <div className="sam-header">
                        <div>
                            <h2>Inference Supplement Attributes</h2>
                            <p className="sam-sub">
                                Defaults to the last training selection. You may change checkboxes, but the attribute
                                set must match a trained model or weights will not be found.
                            </p>
                        </div>
                        <button type="button" className="sam-close" onClick={onClose} aria-label="Close">
                            ×
                        </button>
                    </div>
                    <div className="sam-body" style={{ gridTemplateColumns: "1fr" }}>
                        <div className="sam-results">
                            <div className="sam-pref-summary">
                                <strong>Last training record</strong>
                                <p>{lastLine}</p>
                            </div>
                            <div className="sam-section">
                                <div className="sam-section-head">
                                    <h3>Optional supplements (max {maxN})</h3>
                                    <button
                                        type="button"
                                        className="sam-btn ghost"
                                        onClick={this.restoreLast}
                                        disabled={!lastTraining}
                                    >
                                        Restore last training selection
                                    </button>
                                </div>
                                <div className="sam-block">
                                    <h4 className="sam-subhead">1. Nominal filters</h4>
                                    <p className="sam-section-hint">
                                        Upload-time Nominal columns only. Check one, then pick
                                        category values to keep before skyline.
                                    </p>
                                    {filterList.length === 0 ? (
                                        <p className="sam-muted">(none)</p>
                                    ) : (
                                        filterList.map((name) => (
                                            <div key={name}>
                                                {this.renderRow(name, lastSet.has(name))}
                                                {selected.includes(name) ? (
                                                    <div className="sam-filter-values">
                                                        {(((this.props.filterValueOptions || {})[name] || {})
                                                            .values || []
                                                        ).map((v) => (
                                                            <label
                                                                key={v.value}
                                                                className="sam-filter-value-row"
                                                            >
                                                                <input
                                                                    type="checkbox"
                                                                    checked={(
                                                                        this.state.filterValues[name] ||
                                                                        []
                                                                    ).includes(v.value)}
                                                                    onChange={() =>
                                                                        this.toggleFilterValue(
                                                                            name,
                                                                            v.value
                                                                        )
                                                                    }
                                                                />
                                                                <span>{v.value}</span>
                                                                <span className="sam-filter-count">
                                                                    {v.count}
                                                                </span>
                                                            </label>
                                                        ))}
                                                    </div>
                                                ) : null}
                                            </div>
                                        ))
                                    )}
                                </div>
                                <div className="sam-block">
                                    <h4 className="sam-subhead">2. Structured supplements</h4>
                                    <p className="sam-section-hint">
                                        Numeric extras from the original table.
                                    </p>
                                    {structList.length === 0 ? (
                                        <p className="sam-muted">(none)</p>
                                    ) : (
                                        structList.map((name) => this.renderRow(name, lastSet.has(name)))
                                    )}
                                </div>
                                <div className="sam-block">
                                    <div className="sam-section-head">
                                        <h4 className="sam-subhead" style={{ margin: 0 }}>
                                            3. Text-enhanced
                                        </h4>
                                        <button
                                            type="button"
                                            className="sam-btn ghost"
                                            onClick={() =>
                                                this.setState({ showMoreText: !showMoreText })
                                            }
                                        >
                                            {showMoreText
                                                ? "Show last training & selected"
                                                : "Show all text attributes"}
                                        </button>
                                    </div>
                                    {textShown.length === 0 ? (
                                        <p className="sam-muted">
                                            No text attributes from last training. Expand to see all.
                                        </p>
                                    ) : (
                                        textShown.map((name) => this.renderRow(name, lastSet.has(name)))
                                    )}
                                </div>
                            </div>
                            <div className="sam-selected">
                                For inference {selected.length}/{maxN}:{" "}
                                {selected.length ? selected.join(", ") : "(none — core 4 only)"}
                            </div>
                        </div>
                    </div>
                    <div className="sam-footer">
                        <button type="button" className="sam-btn" onClick={onClose}>
                            Cancel
                        </button>
                        <button type="button" className="sam-btn primary" onClick={this.handleConfirm}>
                            Confirm for inference
                        </button>
                    </div>
                </div>
            </div>
        );
    }
}

export default InferenceAttrModal;
