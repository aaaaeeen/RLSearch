import React from "react";
import "../css/TaskPanel.css";
import { fetchHealth, fetchTaskLogs, fetchTasks } from "../api/preprocessApi";

const KIND_LABEL = {
    text_generation: "Text Generation",
    text_generation_and_extraction: "Text Gen & Extract",
    deid_shuffle: "De-ID & Shuffle",
    entity_matching: "Entity Matching",
    build_enhanced_pool: "Build Enhanced Pool",
};

class TaskPanel extends React.Component {
    state = {
        open: false,
        tasks: [],
        selectedId: null,
        detailTab: "overview",
        logs: [],
        apiOk: null,
        toast: null,
        knownCompleted: {},
        primed: false,
    };

    pollTimer = null;

    formatLocalTime(iso) {
        if (!iso) return "—";
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) {
            return String(iso).replace("T", " ").replace(/Z$/, "").slice(0, 19);
        }
        const pad = (n) => String(n).padStart(2, "0");
        return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(
            d.getHours()
        )}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    }

    /** Hide raw python.exe / long argv lines from the overview Message field. */
    displayMessage(t) {
        const msg = (t && t.message) || "";
        if (!msg) return "—";
        const low = msg.toLowerCase();
        if (
            low.includes("python.exe") ||
            (low.includes(".py") && msg.includes(" --")) ||
            (msg.length > 160 && (msg.includes("--out") || msg.includes("--coverage")))
        ) {
            const prog = (t && t.progress) || {};
            if (prog.total > 0) {
                return `Generated ${prog.current || 0}/${prog.total}`;
            }
            return "running…";
        }
        return msg;
    }

    componentDidMount() {
        this.refresh();
        this.pollTimer = setInterval(this.refresh, 4000);
    }

    componentWillUnmount() {
        if (this.pollTimer) clearInterval(this.pollTimer);
    }

    refresh = async () => {
        try {
            await fetchHealth();
            this.setState({ apiOk: true });
            const data = await fetchTasks();
            const tasks = (data && data.tasks) || [];
            const known = { ...this.state.knownCompleted };
            let toast = this.state.toast;
            if (!this.state.primed) {
                tasks.forEach((t) => {
                    if (t.status === "completed" || t.status === "failed") {
                        known[t.task_id] = true;
                    }
                });
                this.setState({ tasks, knownCompleted: known, primed: true, apiOk: true });
                return;
            }
            tasks.forEach((t) => {
                if (
                    (t.status === "completed" || t.status === "failed") &&
                    !known[t.task_id]
                ) {
                    known[t.task_id] = true;
                    toast =
                        t.status === "completed"
                            ? `${KIND_LABEL[t.kind] || t.kind} completed.`
                            : `${KIND_LABEL[t.kind] || t.kind} failed.`;
                }
            });
            this.setState({ tasks, knownCompleted: known, toast });
            if (toast) {
                setTimeout(() => this.setState({ toast: null }), 6000);
            }
            if (this.state.selectedId && this.state.detailTab === "logs") {
                this.loadLogs(this.state.selectedId);
            }
        } catch (e) {
            this.setState({ apiOk: false });
        }
    };

    loadLogs = async (taskId) => {
        try {
            const data = await fetchTaskLogs(taskId, 200);
            this.setState({ logs: (data && data.lines) || [] });
        } catch (e) {
            this.setState({ logs: [`(failed to load logs: ${e.message})`] });
        }
    };

    selectTask = (id) => {
        if (this.state.selectedId === id) {
            this.setState({ selectedId: null });
            return;
        }
        this.setState({ selectedId: id, detailTab: "overview" }, () => {
            this.loadLogs(id);
        });
    };

    runningCount = () =>
        this.state.tasks.filter((t) => t.status === "running" || t.status === "pending")
            .length;

    selected = () => this.state.tasks.find((t) => t.task_id === this.state.selectedId);

    progressText = (t) => {
        const p = (t && t.progress) || {};
        const params = (t && t.params) || {};
        const batchFromParams = Number(params.batch_size || params.n) || 0;
        let total = Number(p.total) || batchFromParams || 0;
        let current = Number(p.current) || 0;
        if (t && t.status === "completed" && total > 0 && current < total) {
            current = total;
        }
        if (total > 0) return `${current} / ${total}`;
        if (p.stage) return String(p.stage);
        return t.message || "—";
    };

    renderDetail() {
        const t = this.selected();
        if (!t) {
            return <p style={{ color: "#888", fontSize: 13 }}>Select a task.</p>;
        }
        const { detailTab, logs } = this.state;
        return (
            <div>
                <div className="task-detail-tabs">
                    {["overview", "logs", "artifacts"].map((tab) => (
                        <button
                            key={tab}
                            type="button"
                            className={detailTab === tab ? "active" : ""}
                            onClick={() => {
                                this.setState({ detailTab: tab });
                                if (tab === "logs") this.loadLogs(t.task_id);
                            }}
                        >
                            {tab}
                        </button>
                    ))}
                </div>
                {detailTab === "overview" && (
                    <div style={{ fontSize: 13, lineHeight: 1.5 }}>
                        <div>
                            <strong>{KIND_LABEL[t.kind] || t.kind}</strong>
                            <span className={`task-status ${t.status}`}>{t.status}</span>
                        </div>
                        <div>Progress: {this.progressText(t)}</div>
                        <div>Message: {this.displayMessage(t)}</div>
                        <div>Started: {this.formatLocalTime(t.started_at)}</div>
                        <div>Finished: {this.formatLocalTime(t.finished_at)}</div>
                        {t.error ? (
                            <div style={{ color: "#a94442" }}>Error: {t.error}</div>
                        ) : null}
                        {t.output_dir ? <div>Output: {t.output_dir}</div> : null}
                    </div>
                )}
                {detailTab === "logs" && (
                    <div className="task-log">{(logs || []).join("\n") || "(empty)"}</div>
                )}
                {detailTab === "artifacts" && (
                    <ul style={{ fontSize: 12, paddingLeft: 18 }}>
                        {(t.artifacts || []).length
                            ? t.artifacts.map((a) => <li key={a}>{a}</li>)
                            : <li>(none yet)</li>}
                    </ul>
                )}
            </div>
        );
    }

    render() {
        const { open, tasks, selectedId, apiOk, toast } = this.state;
        const running = this.runningCount();
        return (
            <React.Fragment>
                <button
                    type="button"
                    className="task-fab"
                    onClick={() => this.setState({ open: !open })}
                >
                    Tasks
                    {running > 0 ? <span className="badge">{running}</span> : null}
                </button>
                {toast ? <div className="task-toast">{toast}</div> : null}
                {open ? (
                    <div className="task-drawer">
                        <div className="task-drawer-header">
                            <h3>Background tasks</h3>
                            <button
                                type="button"
                                style={{
                                    width: "auto",
                                    height: "auto",
                                    padding: "4px 10px",
                                    fontSize: 13,
                                    background: "#888",
                                }}
                                onClick={() => this.setState({ open: false })}
                            >
                                Close
                            </button>
                        </div>
                        <div className="task-drawer-body">
                            {apiOk === false ? (
                                <div className="task-api-warn">
                                    Cannot reach preprocess API (http://127.0.0.1:8001). Start
                                    backend <code>python main.py</code>.
                                </div>
                            ) : null}
                            <div style={{ marginBottom: 12 }}>
                                <strong style={{ fontSize: 13 }}>Simple</strong>
                                {(tasks || []).length === 0 ? (
                                    <p style={{ fontSize: 12, color: "#888" }}>No tasks yet.</p>
                                ) : (
                                    tasks.map((t) => (
                                        <React.Fragment key={t.task_id}>
                                            <div
                                                className={
                                                    "task-item" +
                                                    (selectedId === t.task_id ? " active" : "")
                                                }
                                                onClick={() => this.selectTask(t.task_id)}
                                            >
                                                <div className="kind">
                                                    {KIND_LABEL[t.kind] || t.kind}
                                                    <span className={`task-status ${t.status}`}>
                                                        {t.status}
                                                    </span>
                                                </div>
                                                <div className="meta">{this.progressText(t)}</div>
                                            </div>
                                            {selectedId === t.task_id ? (
                                                <div className="task-item-detail">
                                                    {this.renderDetail()}
                                                </div>
                                            ) : null}
                                        </React.Fragment>
                                    ))
                                )}
                            </div>
                        </div>
                    </div>
                ) : null}
            </React.Fragment>
        );
    }
}

export default TaskPanel;
