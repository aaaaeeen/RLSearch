import React from "react";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { faInfoCircle } from "@fortawesome/free-solid-svg-icons";

/** Tooltips paraphrased from the paper "Interactive Search with Reinforcement Learning" (AA / EA priorities). */
export const ALG_TOOLTIP_AA =
    "AA (Approximate Algorithm): Avoids polyhedron computation; gathers only essential information per round for low computational cost. Designed to scale and to handle datasets with many attributes effectively (paper reports ~4–5× more attributes than SOTA under typical settings).";

export const ALG_TOOLTIP_EA =
    "EA (Exact Algorithm): Returns a tuple strictly close to the user’s favorite; maintains a polyhedron to represent information learned from the interaction and uses comprehensive geometric information each round—accurate but polyhedron maintenance can be costly.";

export default function AlgHelpIcon({ title, ariaLabel }) {
    return (
        <span
            className="alg-help-icon"
            title={title}
            aria-label={ariaLabel || "Information"}
            role="img"
            style={{
                display: "inline-flex",
                alignItems: "center",
                marginLeft: "6px",
                cursor: "help",
                verticalAlign: "middle",
                color: "#2c5282",
                lineHeight: 1
            }}
        >
            <FontAwesomeIcon icon={faInfoCircle} style={{ fontSize: "0.95em" }} />
        </span>
    );
}
