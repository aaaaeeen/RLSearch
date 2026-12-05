import React from "react";

/** Format org-scale attribute values like the Interactive Question table (no scientific notation). */
function formatAttrValue(v) {
    if (typeof v !== "number" || !Number.isFinite(v)) return v;
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    return String(parseFloat(v.toFixed(4)));
}

/** Final-result credibility panel. */
export default function FinalCredibilityPanel({ data, attrLabels }) {
    if (!data) return null;
    const rec = data.recommended || {};
    const comps = data.competitors || [];
    const labels = attrLabels || [];

    const renderCoord = (coord) => {
        if (!coord || !coord.length) return null;
        return (
            <table className="cred-mini-table">
                <thead>
                    <tr>
                        {labels.slice(0, coord.length).map((lab, i) => (
                            <th key={i}>
                                <div className="attr-th-scroll">{lab}</div>
                            </th>
                        ))}
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        {coord.map((v, i) => (
                            <td key={i}>{formatAttrValue(v)}</td>
                        ))}
                    </tr>
                </tbody>
            </table>
        );
    };

    return (
        <div className="final-cred-panel">
            <div className="explain-card cred-card cred-card-1">
                <div className="explain-card-title">1. Stop reason</div>
                <p>{data.stop_reason}</p>
                <p className="cand-meta">ε = {data.epsilon}</p>
            </div>
            <div className="explain-card cred-card cred-card-2">
                <div className="explain-card-title">2. Recommendation vs competitors</div>
                <p>
                    <strong>Recommended:</strong> Entity {rec.id != null ? rec.id : "—"}
                </p>
                {renderCoord(rec.coord)}
                <p style={{ marginTop: 8 }}>
                    <strong>Main competitors:</strong>{" "}
                    {comps.length
                        ? comps.map((c) => `Entity ${c.id}`).join(", ")
                        : "(none)"}
                </p>
                {comps[0] ? renderCoord(comps[0].coord) : null}
                <p className="explain-next" style={{ marginTop: 8 }}>
                    <strong>Why it wins:</strong> {data.win_reason}
                </p>
            </div>
            <div className="explain-card cred-card cred-card-3">
                <div className="explain-card-title">3. Remaining uncertainty</div>
                <p>{data.remaining_uncertainty}</p>
            </div>
            <div className="explain-card cred-card cred-card-4">
                <div className="explain-card-title">4. Interaction summary</div>
                <p>{data.interaction_summary}</p>
            </div>
        </div>
    );
}
