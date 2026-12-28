export function isIndex(row) {
  return ["Europe", "S&P 500"].includes(row.source);
}

export function movements(current, prior) {
  const stocks = (basket) =>
    (basket?.positions ?? []).filter((row) => !isIndex(row));
  const before = new Map(stocks(prior).map((row) => [row.ticker, row.weight]));
  const after = new Set(stocks(current).map((row) => row.ticker));
  const added = prior ? [...after].filter((ticker) => !before.has(ticker)) : [];
  const exits = [...before.keys()].filter((ticker) => !after.has(ticker));
  return {
    before,
    added,
    exits,
    retained: prior ? after.size - added.length : 0,
  };
}

export function timeline({ history, signal }) {
  return [...history.months, signal].map((row, i) => ({
    ...row,
    status:
      i === history.months.length
        ? "Anticipation"
        : row.close
          ? "Clôturé"
          : "En cours",
  }));
}

export function compositionRows(months) {
  return months.flatMap(({ month, signal, status, positions }) =>
    positions.map((row) => ({ month, signal, status, ...row })),
  );
}
