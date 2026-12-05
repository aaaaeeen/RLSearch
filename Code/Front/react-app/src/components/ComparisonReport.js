import React, { Component } from "react";
import Chart from "chart.js";

function fmt(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(4);
}

function guaranteeOf(summary) {
    if (summary.guarantee_code && summary.guarantee_label) {
        return { code: summary.guarantee_code, label: summary.guarantee_label };
    }
    const algorithm = summary.algorithm;
    const code = summary.termination_code;
    if (algorithm === "EA" && code === "lemma6_terminal") {
        return { code: "epsilon_regret", label: "ε-regret guarantee" };
    }
    if (algorithm === "AA" && code === "epsilon_met") {
        return { code: "lemma9_approximation", label: "Approximation bound (Lemma 9)" };
    }
    if (!code && !algorithm) return { code: "", label: "—" };
    return { code: "forced", label: "Forced termination — no certified bound" };
}

function formatValue(v) {
    if (typeof v !== "number") return String(v);
    const n = Number(v);
    return Number.isInteger(n) ? String(n) : n.toFixed(4);
}

/** Two attributes per row for the final recommendation cell. */
function formatEntity(coord, labels) {
    if (!coord || !coord.length) return "—";
    const labs = labels && labels.length
        ? labels
        : coord.map((_, i) => `Dim ${i + 1}`);
    const rows = [];
    for (let i = 0; i < coord.length; i += 2) {
        rows.push([
            { label: labs[i] || `Dim ${i + 1}`, value: coord[i] },
            i + 1 < coord.length
                ? { label: labs[i + 1] || `Dim ${i + 2}`, value: coord[i + 1] }
                : null,
        ]);
    }
    return (
        <table className="cmp-entity-table">
            <tbody>
                {rows.map((pair, ri) => (
                    <tr key={ri}>
                        <th>
                            <div className="attr-th-scroll">{pair[0].label}</div>
                        </th>
                        <td>{formatValue(pair[0].value)}</td>
                        {pair[1] ? (
                            <>
                                <th>
                                    <div className="attr-th-scroll">{pair[1].label}</div>
                                </th>
                                <td>{formatValue(pair[1].value)}</td>
                            </>
                        ) : (
                            <>
                                <th></th>
                                <td></td>
                            </>
                        )}
                    </tr>
                ))}
            </tbody>
        </table>
    );
}

function regretSignature(summaries) {
    const aa = (summaries && summaries.AA && summaries.AA.maximum_regret_history) || [];
    const ea = (summaries && summaries.EA && summaries.EA.maximum_regret_history) || [];
    const pack = (rows) => rows.map((r) => `${r.round}:${r.estimated_maximum_regret_ratio}`).join("|");
    return `${pack(aa)}@@${pack(ea)}`;
}

class ComparisonReport extends Component {
    chartRef = React.createRef();
    chart = null;
    chartSig = "";

    componentDidMount() {
        this.draw();
    }

    componentDidUpdate() {
        this.draw();
    }

    componentWillUnmount() {
        if (this.chart) {
            this.chart.destroy();
            this.chart = null;
        }
    }

    draw() {
        const canvas = this.chartRef.current;
        if (!canvas) return;
        const sig = regretSignature(this.props.summaries);
        if (this.chart && this.chartSig === sig) return;
        this.chartSig = sig;

        const aa = (this.props.summaries && this.props.summaries.AA) || {};
        const ea = (this.props.summaries && this.props.summaries.EA) || {};
        const aaRows = aa.maximum_regret_history || [];
        const eaRows = ea.maximum_regret_history || [];
        const rounds = Array.from(new Set([
            ...aaRows.map((row) => row.round),
            ...eaRows.map((row) => row.round),
        ])).sort((a, b) => a - b);
        const pick = (rows, round) => {
            const found = rows.find((row) => row.round === round);
            if (!found || found.estimated_maximum_regret_ratio == null) return null;
            return found.estimated_maximum_regret_ratio;
        };
        if (!rounds.length) {
            if (this.chart) {
                this.chart.destroy();
                this.chart = null;
            }
            return;
        }
        const aaData = rounds.map((round) => pick(aaRows, round));
        const eaData = rounds.map((round) => pick(eaRows, round));
        const labels = rounds.map(String);
        if (this.chart) {
            this.chart.data.labels = labels;
            this.chart.data.datasets[0].data = aaData;
            this.chart.data.datasets[1].data = eaData;
            this.chart.update();
            return;
        }
        this.chart = new Chart(canvas, {
            type: "line",
            data: {
                labels,
                datasets: [
                    {
                        label: "AA",
                        data: aaData,
                        borderColor: "rgba(24, 144, 255, 1)",
                        backgroundColor: "rgba(24, 144, 255, 0.85)",
                        fill: false,
                        spanGaps: false,
                        lineTension: 0,
                        pointRadius: 4,
                        pointHoverRadius: 6,
                    },
                    {
                        label: "EA",
                        data: eaData,
                        borderColor: "rgba(250, 140, 22, 1)",
                        backgroundColor: "rgba(250, 140, 22, 0.85)",
                        fill: false,
                        spanGaps: false,
                        lineTension: 0,
                        pointRadius: 5,
                        pointHoverRadius: 7,
                    },
                ],
            },
            options: {
                responsive: true,
                legend: { display: true, position: "bottom" },
                scales: {
                    xAxes: [{ scaleLabel: { display: true, labelString: "Interaction round" } }],
                    yAxes: [{ scaleLabel: { display: true, labelString: "Estimated maximum regret ratio" } }],
                },
            },
        });
    }

    render() {
        const shared = this.props.shared || {};
        const aa = (this.props.summaries && this.props.summaries.AA) || {};
        const ea = (this.props.summaries && this.props.summaries.EA) || {};
        const labels = shared.attribute_labels || [];
        const aaHist = aa.maximum_regret_history || [];
        const eaHist = ea.maximum_regret_history || [];
        const rows = [
            ["Interaction rounds", aa.interaction_rounds, ea.interaction_rounds],
            ["Actual regret ratio", fmt(aa.actual_regret_ratio), fmt(ea.actual_regret_ratio)],
            ["Execution time (s)", fmt(aa.elapsed_sec), fmt(ea.elapsed_sec)],
            ["Final recommendation id", aa.final_recommendation_id, ea.final_recommendation_id],
            ["Termination", aa.termination_reason, ea.termination_reason],
        ];
        const protocol = aa.maximum_regret_protocol || ea.maximum_regret_protocol
            || (shared && shared.maximum_regret_protocol);
        const aaGuarantee = guaranteeOf({ ...aa, algorithm: "AA" });
        const eaGuarantee = guaranteeOf({ ...ea, algorithm: "EA" });
        return (
            <div className="cmp-report">
                <h2>Comparison Report</h2>
                <p className="cmp-report-note">
                    Same candidate pool, hidden test preference, and epsilon. Actual regret ratio
                    uses the entity each algorithm returned. A forced stop has no certified bound;
                    it does not by itself mean the recommendation is poor. Execution time uses the
                    same inference interval for AA and EA, and excludes LLM narration, frontend
                    replay, waiting, and offline regret evaluation.
                </p>
                <div className="cmp-summary-block">
                    <div className="cmp-summary-meta-row">
                        <div className="cmp-summary-meta cmp-summary-config">
                            <strong>Config</strong>
                            <span>{shared.config_id || "—"}</span>
                        </div>
                        <div className="cmp-summary-meta cmp-summary-pool">
                            <strong>Pool</strong>
                            <span>{shared.enhanced_pool_id || "—"}</span>
                        </div>
                        <div className="cmp-summary-meta cmp-summary-eps">
                            <strong>Epsilon</strong>
                            <span>{shared.epsilon != null ? shared.epsilon : "—"}</span>
                        </div>
                    </div>
                    <div className="cmp-summary-pref-heading">Hidden preference</div>
                    <div className="cmp-summary-pref-row">
                        {(shared.attribute_labels || []).map((label, i) => {
                            const raw = (shared.hidden_utility || [])[i];
                            const n = Number(raw);
                            const pct = Number.isFinite(n)
                                ? (n <= 1 ? Math.round(n * 100) : Math.round(n))
                                : 0;
                            return (
                                <div key={`${label}-${i}`} className="cmp-summary-pref">
                                    <div className="cmp-summary-pref-label">
                                        <span>{label}</span>
                                        <strong>
                                            {Number.isFinite(n) ? (n <= 1 ? n.toFixed(2) : String(n)) : "—"}
                                        </strong>
                                    </div>
                                    <input
                                        type="range"
                                        min={0}
                                        max={100}
                                        value={pct}
                                        disabled
                                        readOnly
                                        aria-label={`${label} hidden preference`}
                                    />
                                </div>
                            );
                        })}
                    </div>
                </div>
                <table className="cmp-table">
                    <thead>
                        <tr>
                            <th>Metric</th>
                            <th>AA</th>
                            <th>EA</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows.map((row) => (
                            <tr key={row[0]}>
                                <td>{row[0]}</td>
                                <td>{row[1] != null ? String(row[1]) : "—"}</td>
                                <td>{row[2] != null ? String(row[2]) : "—"}</td>
                            </tr>
                        ))}
                        <tr>
                            <td>Final recommendation</td>
                            <td>{formatEntity(aa.final_recommendation_coord, labels)}</td>
                            <td>{formatEntity(ea.final_recommendation_coord, labels)}</td>
                        </tr>
                        <tr>
                            <td>Theoretical guarantee</td>
                            <td>
                                <span className={`cmp-guarantee cmp-guarantee-${aaGuarantee.code || "empty"}`}>
                                    {aaGuarantee.label}
                                </span>
                            </td>
                            <td>
                                <span className={`cmp-guarantee cmp-guarantee-${eaGuarantee.code || "empty"}`}>
                                    {eaGuarantee.label}
                                </span>
                            </td>
                        </tr>
                    </tbody>
                </table>
                <p className="cmp-report-note">
                    {shared.tie_break_note || "AA and EA use the same comparison tie rule."}
                    {" "}
                    {shared.ea_action_pool_note || ""}
                </p>
                <h3>Estimated maximum regret ratio</h3>
                <p className="cmp-report-note">
                    {protocol || "Per-round estimate from that round's hyperplanes, using the inscribed-center entity."}
                </p>
                <p className="cmp-report-note">
                    AA has {aaHist.length} recorded after-update round{aaHist.length === 1 ? "" : "s"}
                    {aaHist.length ? ` (rounds ${(aaHist.map((r) => r.round).join(", "))})` : ""}.
                    {" "}
                    EA has {eaHist.length} recorded after-update round{eaHist.length === 1 ? "" : "s"}
                    {eaHist.length ? ` (rounds ${(eaHist.map((r) => r.round).join(", "))})` : ""}.
                    {eaHist.length <= 1
                        ? " EA stopped early, so its series may appear as a single marker rather than a long line."
                        : ""}
                </p>
                {aaHist.length || eaHist.length ? (
                    <canvas ref={this.chartRef} className="cmp-regret-chart" />
                ) : (
                    <p className="cmp-report-note">No per-round estimated maximum regret samples were recorded.</p>
                )}
                <button type="button" className="styled-button" onClick={this.props.onReplay}>
                    Replay AA vs EA
                </button>
            </div>
        );
    }
}

export default ComparisonReport;
