// Ledger rows are already chronologically ordered when captured by the report.
export function alignedFrames(ledger, names) {
  const frames = names.map((name) => ledger.get(name));
  const days = frames[0]?.dates;
  if (
    !days?.length ||
    days.some((day, i) => day == null || (i > 0 && day <= days[i - 1])) ||
    frames.some(
      (frame) =>
        frame?.dates?.length !== days.length ||
        frame.dates.some((day, index) => day !== days[index]) ||
        frame.columns.wealth.length !== days.length,
    )
  ) {
    throw new Error(
      "Every selected sleeve must share the full daily calendar, including gaps.",
    );
  }
  return frames;
}

export function correlationInputs(ledger, names, benchmark) {
  const strategies = [...new Set([...names, benchmark])];
  return {
    strategies,
    frames: alignedFrames(ledger, strategies),
    referenceIndex: strategies.indexOf(benchmark),
  };
}
