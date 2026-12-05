import React from "react";

/** Top-3 candidate questions in one horizontal row. */
export default function CandidateQuestionsPanel({ data }) {
    if (!data || !(data.candidates || []).length) return null;
    const list = data.candidates || [];
    return (
        <div className="explain-card cand-panel">
            <div className="explain-card-title">Candidate Questions Top{list.length}</div>
            <div className="cand-row">
                {list.map((c) => {
                    const qText =
                        c.q_value != null ? `Q-value ${Number(c.q_value).toFixed(3)}` : "Q-value —";
                    const diffText = c.diff_summary
                        ? `Key differences: ${c.diff_summary}`
                        : "Key differences: —";
                    return (
                        <div
                            key={`${c.rank}-${c.label}`}
                            className={`cand-item${c.selected ? " cand-selected" : ""}`}
                        >
                            <div className="cand-main">
                                <strong>#{c.rank}</strong> {c.label}
                                {c.selected ? <span className="sam-badge">Selected</span> : null}
                            </div>
                            <div className="cand-meta-row">
                                <span>{qText}</span>
                                <span className="cand-sep">|</span>
                                <span>{diffText}</span>
                            </div>
                        </div>
                    );
                })}
            </div>
            {data.why_rank1 ? <p className="explain-next">{data.why_rank1}</p> : null}
        </div>
    );
}
