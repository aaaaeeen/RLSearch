function textDisplayWidth(text) {
    const s = String(text == null ? "" : text);
    let w = 0;
    for (let i = 0; i < s.length; i++) {
        w += s.charCodeAt(i) > 255 ? 1.15 : 0.62;
    }
    return Math.max(w, 0.8);
}

/** Percent widths for Interactive Question: total 100%, proportional to header/value width, no wrap. */
export function groupTableColPercents(labels, rows, trailing) {
    const labs = labels || [];
    const specs = [{ header: "Entity", values: ["1", "2"] }];
    labs.forEach((lab, i) => {
        specs.push({
            header: lab,
            values: (rows || []).map((r) => (r && r[i] != null ? r[i] : "")),
        });
    });
    if (trailing) specs.push({ header: "Choose", values: ["Choose"] });
    const n = specs.length;
    const weights = specs.map((col, i) => {
        let w = textDisplayWidth(col.header);
        (col.values || []).forEach((v) => {
            w = Math.max(w, textDisplayWidth(v));
        });
        if (i === 0) w *= 1.2;
        if (trailing && i === n - 1) w *= 1.7;
        return Math.max(w, 1);
    });
    const sum = weights.reduce((a, b) => a + b, 0) || 1;
    let percents = weights.map((w) => (100 * w) / sum);
    const floors = percents.map((_, i) => {
        if (i === 0) return 9;
        if (trailing && i === n - 1) return 12;
        return 6;
    });
    const floorSum = floors.reduce((a, b) => a + b, 0);
    if (floorSum >= 99) {
        return floors.map((f) => (100 * f) / floorSum);
    }
    percents = percents.map((p, i) => Math.max(p, floors[i]));
    const extra = percents.reduce((a, b) => a + b, 0) - 100;
    if (extra > 0.05) {
        const shrinkable = percents.map((p, i) => Math.max(0, p - floors[i]));
        const shrinkSum = shrinkable.reduce((a, b) => a + b, 0) || 1;
        percents = percents.map((p, i) => p - extra * (shrinkable[i] / shrinkSum));
    }
    return percents;
}
