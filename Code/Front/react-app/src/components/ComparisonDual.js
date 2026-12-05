import React, { Component } from "react";
import Chart from "chart.js";
import ConvexHull from "./ConvexHull";
import Legend from "./Legend";
import { choiceFor, frameFor, maxRound } from "./comparisonPlayback";
import { groupTableColPercents } from "./groupTableLayout";

function attrLabelsOf(frame) {
    if (frame && frame.attribute_labels && frame.attribute_labels.length) {
        return frame.attribute_labels;
    }
    const n = Math.max(
        ((frame && frame.data_group_1) || []).length,
        ((frame && frame.data_group_2) || []).length,
        ((frame && frame.vertices && frame.vertices[0]) || []).length,
        0
    );
    return Array.from({ length: n }, (_, i) => `Attr ${i + 1}`);
}

function QuestionTable({ frame, choice, finished }) {
    const labels = attrLabelsOf(frame);
    const g1 = (frame && frame.data_group_1) || [];
    const g2 = (frame && frame.data_group_2) || [];
    if (!g1.length) {
        return <p className="cmp-help">No recorded pair for this round.</p>;
    }
    const trailing = !(finished || !g2.length);
    const colPercents = groupTableColPercents(
        labels,
        trailing ? [g1, g2] : [g1],
        trailing
    );
    const colgroup = (
        <colgroup>
            {colPercents.map((p, i) => (
                <col key={i} style={{ width: `${p}%` }} />
            ))}
        </colgroup>
    );
    if (finished || !g2.length) {
        return (
            <table className="group-table cmp-dual-qtable">
                {colgroup}
                <thead>
                    <tr>
                        <th><div className="attr-th-scroll">Entity</div></th>
                        {labels.map((lab, i) => (
                            <th key={`${lab}-${i}`}><div className="attr-th-scroll">{lab}</div></th>
                        ))}
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>1</td>
                        {g1.map((item, index) => (
                            <td key={index}>{item}</td>
                        ))}
                    </tr>
                </tbody>
            </table>
        );
    }
    return (
        <table className="group-table cmp-dual-qtable">
            {colgroup}
            <thead>
                <tr>
                    <th><div className="attr-th-scroll">Entity</div></th>
                    {labels.map((lab, i) => (
                        <th key={`${lab}-${i}`}><div className="attr-th-scroll">{lab}</div></th>
                    ))}
                    <th><div className="attr-th-scroll" /></th>
                </tr>
            </thead>
            <tbody>
                <tr className={choice === 1 ? "cmp-chosen" : ""}>
                    <td>1</td>
                    {g1.map((item, index) => (
                        <td key={index}>{item}</td>
                    ))}
                    <td>
                        {choice === 1 ? <span className="cmp-choice-tag">Automated choice</span> : null}
                    </td>
                </tr>
                <tr className={choice === 2 ? "cmp-chosen" : ""}>
                    <td>2</td>
                    {g2.map((item, index) => (
                        <td key={index}>{item}</td>
                    ))}
                    <td>
                        {choice === 2 ? <span className="cmp-choice-tag">Automated choice</span> : null}
                    </td>
                </tr>
            </tbody>
        </table>
    );
}

/** Distance line chart — same Chart.js setup as InteractionPage Middle Results. */
class DualDistanceChart extends Component {
    canvasRef = React.createRef();
    chart = null;

    componentDidMount() {
        this.draw();
    }

    componentDidUpdate(prevProps) {
        const prev = (prevProps.history || []).join(",");
        const next = (this.props.history || []).join(",");
        if (prev !== next) this.draw();
    }

    componentWillUnmount() {
        if (this.chart) {
            this.chart.destroy();
            this.chart = null;
        }
    }

    draw() {
        const canvas = this.canvasRef.current;
        if (!canvas) return;
        const history = (this.props.history || []).map((d) => Number(d));
        if (!this.chart) {
            this.chart = new Chart(canvas, {
                type: "line",
                data: {
                    labels: history.map((_, i) => String(i)),
                    datasets: [{
                        label: "Distance",
                        data: history,
                        borderColor: "rgba(75, 192, 192, 1)",
                        borderWidth: 2,
                        fill: false,
                        tension: 0,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    legend: { display: false },
                    scales: {
                        xAxes: [{
                            scaleLabel: { display: false },
                            ticks: {
                                autoSkip: false,
                                maxRotation: 60,
                                minRotation: 45,
                            },
                        }],
                        yAxes: [{
                            scaleLabel: {
                                display: true,
                                labelString: "Distance",
                            },
                        }],
                    },
                },
            });
            return;
        }
        this.chart.data.labels = history.map((_, i) => String(i));
        this.chart.data.datasets[0].data = history;
        this.chart.update();
    }

    render() {
        return <canvas ref={this.canvasRef} className="cmp-dual-dist-canvas" />;
    }
}

/**
 * Utility Range from snapshot vertices (not Redux) — same ConvexHull + Legend as inference.
 */
class DualUtilityRange extends Component {
    constructor(props) {
        super(props);
        const verts = props.vertices || [];
        this.state = {
            index: 0,
            convexHullVertices: verts.map((v) => v.slice(0, 3)),
        };
    }

    updateHull = (index, vertices) => {
        const verts = vertices || [];
        if (!verts.length) {
            this.setState({ index, convexHullVertices: [] });
            return;
        }
        const convexHullVertices = verts.map((vertex) => {
            const vert = [];
            for (let i = 0; i < 3; ++i) {
                vert.push(vertex[(i + index) % vertex.length]);
            }
            return vert;
        });
        this.setState({ index, convexHullVertices });
    };

    componentDidUpdate(prevProps) {
        if (this.props.vertices !== prevProps.vertices) {
            this.updateHull(this.state.index, this.props.vertices);
        }
    }

    changeStartingIndex = (index) => {
        this.updateHull(index, this.props.vertices);
    };

    render() {
        const verts = this.props.vertices || [];
        if (!verts.length) {
            return <p className="cmp-help">No utility-range vertices recorded for this frame.</p>;
        }
        return (
            <div className="cmp-dual-utility">
                <div className="cmp-dual-hull-wrap">
                    <div className="cmp-dual-hull-mount">
                        <ConvexHull
                            vertices={this.state.convexHullVertices}
                            width="220px"
                            height="180px"
                        />
                    </div>
                    <Legend
                        changeStartingIndex={this.changeStartingIndex}
                        attributeLabels={this.props.attributeLabels}
                    />
                </div>
            </div>
        );
    }
}

function distHistoryOf(frame) {
    if (!frame) return [];
    if (frame.dist_history && frame.dist_history.length) return frame.dist_history;
    if (frame.distance_history && frame.distance_history.length) return frame.distance_history;
    return [];
}

function MiddleResults({ frame }) {
    const distHistory = distHistoryOf(frame);
    const hyperplanes = (frame && frame.hyperplanes) || [];
    const vertices = (frame && frame.vertices) || [];
    const labels = attrLabelsOf(frame);
    const dim = Math.max(
        (hyperplanes[0] && hyperplanes[0].length) || 0,
        labels.length,
        1
    );
    return (
        <div className="cmp-dual-middle">
            <div className="cmp-dual-middle-block">
                <div className="info-title">Distance</div>
                {distHistory.length ? (
                    <DualDistanceChart history={distHistory} />
                ) : (
                    <p className="cmp-help">No distance history recorded for this frame.</p>
                )}
            </div>
            <div className="cmp-dual-middle-block">
                <div className="info-title">Utility Range</div>
                <DualUtilityRange vertices={vertices} attributeLabels={labels} />
            </div>
            <div className="cmp-dual-middle-block">
                <div className="info-title">Hyperplanes</div>
                {hyperplanes.length ? (
                    <div className="cmp-dual-hyper-wrap">
                        <table className="cmp-dual-hyper">
                            <thead>
                                <tr>
                                    {Array.from({ length: dim }, (_, i) => (
                                        <th key={i}>{labels[i] || `Dim ${i + 1}`}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {hyperplanes.slice(0, 8).map((row, index) => (
                                    <tr key={index}>
                                        {(row || []).map((value, i) => (
                                            <td key={i}>{Number(value).toFixed(4)}</td>
                                        ))}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                        {hyperplanes.length > 8 ? (
                            <p className="cmp-help">Showing 8 of {hyperplanes.length} hyperplanes.</p>
                        ) : null}
                    </div>
                ) : (
                    <p className="cmp-help">No hyperplanes recorded for this frame.</p>
                )}
            </div>
        </div>
    );
}

function ArmColumn({ algorithm, trace, round, phase }) {
    const max = maxRound(trace);
    // phase === "final" after dual replay ends; round > max when this arm finished early.
    const finished = phase === "final" || (max > 0 && round > max);
    const before = finished ? null : frameFor(trace, round, "before");
    const after = finished ? null : frameFor(trace, round, "after");
    const finalFrame = frameFor(trace, max || 1, "final");
    const lastAfter = max > 0 ? frameFor(trace, max, "after") : null;
    const frame = finished
        ? finalFrame
        : (phase === "after" || phase === "chosen" ? (after || before) : before);
    // Prefer final dist_history; fall back to last after-update (older arms used distance_history only).
    const middleFrame = finished
        ? (distHistoryOf(finalFrame).length || (finalFrame && finalFrame.vertices && finalFrame.vertices.length)
            ? finalFrame
            : (lastAfter || finalFrame))
        : (phase === "before" ? before : (after || before));
    const choice = finished
        ? null
        : (phase === "before" ? null : choiceFor(trace, Math.min(round, max || round)));
    const path = ((phase === "before" ? before : (after || before)) || frame || {}).path || [];
    const questionTitle = finished
        ? "Final recommendation"
        : (frame && (frame.integer_value || frame.round)
            ? `Question ${frame.integer_value || frame.round}: Recorded comparison`
            : "Interactive Question");

    return (
        <div className="cmp-dual-col">
            <h3>{algorithm}</h3>
            <p className="cmp-dual-round">
                {finished ? `Completed at round ${max}` : `Round ${round}`}
                {" · "}
                {algorithm === "AA" ? "Recorded path on the preview tree" : "Recorded branch path"}
                {": "}
                {path.length ? path.join(" / ") : "root"}
            </p>

            <div className="info-title">Interactive Question</div>
            <div className="question-section cmp-dual-question" style={{ height: 200 }}>
                <div className="question-title">{questionTitle}</div>
                <QuestionTable frame={frame} choice={choice} finished={finished} />
            </div>

            <div className="info-title">Middle Results</div>
            <MiddleResults frame={middleFrame} />
        </div>
    );
}

export default function ComparisonDual({
    aaTrace,
    eaTrace,
    round,
    phase,
    focus,
    playing,
    onFocus,
    onPause,
    onResume,
    onStep,
    onRestart,
    onReturn,
}) {
    const limit = Math.max(maxRound(aaTrace), maxRound(eaTrace), 1);
    const finished = phase === "final" || (!playing && round >= limit);
    return (
        <div className="cmp-dual">
            <div className="cmp-dual-head">
                <strong>AA vs EA — Replay</strong>
                <span>
                    Same Interaction card layout as the inference page: recorded question pairs with
                    automated-choice highlighting, plus Middle Results for each arm.
                </span>
            </div>
            <div className="cmp-focus-row">
                <button type="button" className={focus === "both" ? "is-on" : ""} onClick={() => onFocus("both")}>
                    Compare Both
                </button>
                <button type="button" className={focus === "AA" ? "is-on" : ""} onClick={() => onFocus("AA")}>
                    Focus AA
                </button>
                <button type="button" className={focus === "EA" ? "is-on" : ""} onClick={() => onFocus("EA")}>
                    Focus EA
                </button>
                {playing ? (
                    <button type="button" onClick={onPause}>Pause</button>
                ) : (
                    <button type="button" onClick={onResume}>Resume</button>
                )}
                <button type="button" onClick={onStep}>Step</button>
                {finished && onRestart ? (
                    <button type="button" className="cmp-dual-restart" onClick={onRestart}>
                        Restart
                    </button>
                ) : null}
                <span>{Math.min(round, limit)} / {limit}{finished ? " · done" : ""}</span>
            </div>
            {focus === "both" ? (
                <div className="cmp-dual-grid">
                    <ArmColumn algorithm="AA" trace={aaTrace} round={round} phase={phase} />
                    <ArmColumn algorithm="EA" trace={eaTrace} round={round} phase={phase} />
                </div>
            ) : (
                <div className="cmp-dual-grid cmp-dual-grid-one">
                    <ArmColumn
                        algorithm={focus}
                        trace={focus === "AA" ? aaTrace : eaTrace}
                        round={round}
                        phase={phase}
                    />
                </div>
            )}
            {onReturn ? (
                <div className="cmp-dual-footer">
                    <button type="button" className="styled-button cmp-dual-return" onClick={onReturn}>
                        Return
                    </button>
                </div>
            ) : null}
        </div>
    );
}
