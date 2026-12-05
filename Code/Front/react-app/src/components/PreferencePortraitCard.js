import React from "react";

/** Preference portrait woven into the learned-info block. */
export default function PreferencePortraitCard({ portrait }) {
    if (!portrait) return null;
    const rounds = portrait.num_rounds_hint;
    return (
        <div className="learn-structured">
            <p>
                <strong>
                    After {rounds != null ? rounds : "several"} rounds, the system currently estimates
                </strong>
                {portrait.summary ? `: ${portrait.summary}` : "."}
            </p>
            <div className="explain-tags">
                <span className="tag valued">More valued: {(portrait.valued || []).join(", ") || "—"}</span>
                <span className="tag uncertain">Higher uncertainty: {(portrait.uncertain || []).join(", ") || "—"}</span>
                <span className="tag less">Less influential: {(portrait.less_influential || []).join(", ") || "—"}</span>
            </div>
            {portrait.next_focus ? <p className="explain-next">{portrait.next_focus}</p> : null}
        </div>
    );
}
