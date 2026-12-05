export function snapshotRounds(trace) {
    const snaps =
        (trace &&
            trace.visualization_snapshots &&
            trace.visualization_snapshots.rounds) ||
        [];
    const byRound = new Map();
    snaps.forEach((snap) => {
        const round = snap.round;
        if (!byRound.has(round)) byRound.set(round, {});
        byRound.get(round)[snap.phase] = snap;
    });
    return [...byRound.keys()]
        .sort((a, b) => a - b)
        .map((round) => ({
            round,
            before: byRound.get(round).before_answer || null,
            after: byRound.get(round).after_update || null,
        }));
}

export function maxRound(trace) {
    const rounds = snapshotRounds(trace);
    if (!rounds.length) return 0;
    return rounds[rounds.length - 1].round;
}

export function frameFor(trace, round, phase) {
    const snaps = (trace && trace.visualization_snapshots) || {};
    if (phase === "final") return snaps.final || null;
    const found = snapshotRounds(trace).find((item) => item.round === round);
    if (!found) return snaps.final || null;
    if (phase === "after") return found.after || found.before;
    return found.before || found.after;
}

export function choiceFor(trace, round) {
    const found = snapshotRounds(trace).find((item) => item.round === round);
    const frame = (found && (found.after || found.before)) || null;
    if (!frame) return null;
    if (frame.automated_choice === 1 || frame.automated_choice === 2) {
        return frame.automated_choice;
    }
    const decision = frame.decision || {};
    return decision.choice === 1 || decision.choice === 2 ? decision.choice : null;
}
