import React from "react";

/** Pair tradeoff woven into Description of Entities. */
export default function PairExplanationCard({ explanation }) {
    if (!explanation) return null;
    const dims = explanation.tradeoff_dims || [];
    const aAdv = explanation.car_a_advantages || explanation.entity_a_advantages || [];
    const bAdv = explanation.car_b_advantages || explanation.entity_b_advantages || [];
    return (
        <div className="desc-structured">
            <div className="pair-head-row">
                <div className="pair-head-left">
                    <p className="pair-head-title">
                        <strong>Main trade-offs this round</strong>
                    </p>
                    <div className="explain-tags pair-dim-tags">
                        {dims.length
                            ? dims.map((d) => (
                                <span key={d} className="tag pair-dim">{d}</span>
                            ))
                            : <span className="tag">—</span>}
                    </div>
                </div>
                {explanation.why_this_pair ? (
                    <p className="pair-why">{explanation.why_this_pair}</p>
                ) : null}
            </div>
            {(aAdv.length > 0 || bAdv.length > 0) && (
                <div className="pair-adv-row">
                    <div className="pair-adv-card car1">
                        <div className="pair-adv-label">Entity 1</div>
                        <div className="explain-tags">
                            {aAdv.length
                                ? aAdv.map((t, i) => (
                                    <span key={`a-${i}`} className="tag pair-adv">{t}</span>
                                ))
                                : <span className="tag less">differences are small</span>}
                        </div>
                    </div>
                    <div className="pair-adv-card car2">
                        <div className="pair-adv-label">Entity 2</div>
                        <div className="explain-tags">
                            {bAdv.length
                                ? bAdv.map((t, i) => (
                                    <span key={`b-${i}`} className="tag pair-adv">{t}</span>
                                ))
                                : <span className="tag less">differences are small</span>}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
