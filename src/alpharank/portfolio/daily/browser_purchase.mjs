// Local, buy-only simulation. The sealed signal never depends on account inputs.
import {
  closeMetrics,
  closeRiskMetrics,
  returnsOf,
  sum,
  correlation,
} from "./browser_statistics.mjs";

const positive = (value) => Number.isFinite(value) && value > 0;
const nonnegative = (value) => Number.isFinite(value) && value >= 0;

function describeSeries(row, source, calendar) {
  const { date, windows, spy } = source;
  const prices = row.prices;
  const equity = !row.fund;
  const days = Object.keys(prices).sort();
  if (
    days.at(-1) !== date ||
    windows.some((d) => !positive(prices[d])) ||
    days.some((d) => !positive(prices[d])) ||
    (equity &&
      (days.length !== calendar.length ||
        days.some((d, i) => d !== calendar[i])))
  )
    throw new Error("Cours absents ou dates incohérentes pour " + row.ticker);
  const values = days.map((d) => prices[d]);
  const changes = windows.map((d) => {
    const ends = [prices[d], prices[date]];
    // ETF and US calendars differ. Use endpoint returns only for the funds.
    return closeRiskMetrics(ends, ends, [d, date], "daily").total_return;
  });
  const [month, quarter, year] = changes;
  const start = days.indexOf(windows.at(-1));
  const dates = days.slice(start);
  const series = values.slice(start);
  const metrics = equity
    ? closeMetrics(
        series,
        dates.map((d) => spy[d]),
        dates,
        "daily",
      )
    : null;
  return { ...row, month, quarter, year, metrics, dates, series };
}

export function describeMarkets(source) {
  const calendar = Object.keys(source.spy).sort();
  const benchmark = describeSeries(
    { ticker: "SPY", prices: source.spy },
    source,
    calendar,
  );
  const rows = source.rows.map((row) => describeSeries(row, source, calendar));
  const base = returnsOf(benchmark.series);
  const stocks = rows
    .filter((r) => !r.fund)
    .map((r) => {
      const raw = returnsOf(r.series);
      return { ticker: r.ticker, raw, active: raw.map((v, i) => v - base[i]) };
    });
  const pairs = stocks
    .flatMap((a, i) =>
      stocks.slice(0, i).map((b) => ({
        a: a.ticker,
        b: b.ticker,
        raw: correlation(a.raw, b.raw),
        active: correlation(a.active, b.active),
      })),
    )
    .sort((a, b) => Math.max(b.raw, b.active) - Math.max(a.raw, a.active));
  return { rows, benchmark, pairs, observations: base.length };
}

// Same floor/ceiling search as the frozen worksheet. Branches with a larger
// accumulated squared error or an overdrawn budget cannot improve the answer.
function wholeUnits(buys, amount) {
  const units = buys.map((row) =>
    Math.floor((row.weight * amount) / row.price),
  );
  const floorCost = sum(buys.map((r, i) => r.price * units[i]));
  let best = Infinity,
    answer;
  function search(i, left, score) {
    if (left < -1e-8 || score >= best) return;
    if (i === buys.length) {
      const value = score + left ** 2;
      if (value < best) {
        best = value;
        answer = units.slice();
      }
      return;
    }
    const row = buys[i],
      error = units[i] * row.price - row.weight * amount;
    search(i + 1, left, score + error ** 2);
    units[i]++;
    search(i + 1, left - row.price, score + (error + row.price) ** 2);
    units[i]--;
  }
  search(0, amount - floorCost, 0);
  if (!answer) throw new Error("Aucun arrondi compatible avec ce budget.");
  return answer;
}

function exposures(rows, total, cash) {
  const divisions = new Map();
  const funds = rows.filter((r) => r.fund);
  for (const row of rows) {
    const sectors = row.fund?.sectors ?? { [row.sector]: 1 };
    if (Math.abs(sum(Object.values(sectors)) - 1) > 0.001)
      throw new Error("Ventilation ETF incomplète.");
    for (const [name, fraction] of Object.entries(sectors))
      divisions.set(
        name,
        (divisions.get(name) ?? 0) + (fraction * row.eur) / total,
      );
    row.part = row.eur / total;
    if (!row.fund) {
      row.indirect = sum(funds.map((f) => f.eur * f.fund.overlap[row.ticker]));
      row.exposure = (row.eur + row.indirect) / total;
      row.indirectPart = row.indirect / total;
      if (!nonnegative(row.exposure))
        throw new Error("Détail des ETF incomplet.");
    }
  }
  divisions.set("Liquidités", cash / total);
  return [...divisions].sort((a, b) => b[1] - a[1]);
}

export function projectPurchase(rows, { budget, reserve, fx, locked }) {
  if (
    !positive(budget) ||
    !nonnegative(reserve) ||
    reserve >= budget ||
    !positive(fx)
  )
    throw new Error(
      "Indiquez un budget supérieur à la réserve et un change positif.",
    );
  const kept = rows.filter((r) => r.weight === 0);
  if (
    !locked ||
    Object.keys(locked).length !== kept.length ||
    kept.some((r) => !nonnegative(locked[r.ticker]))
  )
    throw new Error("Vérifiez les quantités à conserver.");
  if (
    new Set(rows.map((r) => r.ticker)).size !== rows.length ||
    rows.some(
      (r) =>
        !positive(r.close) ||
        !nonnegative(r.weight) ||
        !["USD", "EUR"].includes(r.ccy),
    ) ||
    Math.abs(sum(rows.map((r) => r.weight)) - 1) > 1e-9
  )
    throw new Error("Cibles ou cotations invalides.");
  const marked = rows.map((r) => ({
    ...r,
    price: r.close / (r.ccy === "USD" ? fx : 1),
  }));
  const buys = marked.filter((r) => r.weight > 0);
  if (buys.length > 20) throw new Error("Simulation limitée à 20 achats.");
  const units = wholeUnits(buys, budget - reserve);
  let index = 0;
  const positions = marked.map((r) => {
    const count = r.weight ? units[index++] : locked[r.ticker];
    return { ...r, units: count, eur: r.price * count };
  });
  const cost = (rs) => sum(rs.map((r) => r.eur));
  const spent = cost(positions.filter((r) => r.weight > 0));
  const retained = cost(positions.filter((r) => !r.weight));
  const total = budget + retained;
  const cash = budget - spent;
  if (!positive(total) || !nonnegative(spent) || cash + 1e-8 < reserve)
    throw new Error("Montants hors limites.");
  const sectors = exposures(positions, total, cash);
  const directStocks = positions.filter((r) => r.units && r.facts);
  const losses = directStocks.filter((r) => r.facts.epsTtm <= 0);
  const highMultiples = directStocks.filter((r) => r.facts.pe > 100);
  const groups = [
    ["Actions AlphaRank", cost(positions.filter((r) => r.weight && !r.fund))],
    ...positions.filter((r) => r.fund).map((r) => [r.fund.label, r.eur]),
    ["Conservées", retained],
    ["Liquidités", cash],
  ].map(([label, eur]) => ({ label, eur, part: eur / total }));
  return {
    rows: positions,
    groups,
    spent,
    retained,
    total,
    cash,
    sectors,
    losses: losses.map((r) => r.ticker),
    lossWeight: cost(losses) / total,
    highMultiples: highMultiples.map((r) => r.ticker),
    highWeight: cost(highMultiples) / total,
    zero: positions.filter((r) => r.weight && !r.units).map((r) => r.ticker),
    combined: sum(positions.filter((r) => !r.weight).map((r) => r.exposure)),
    direct: retained / total,
  };
}

// Normalize only for plotting. Benchmark overlays are restricted to USD stocks.
export function priceChart(row, benchmark) {
  const lines = (row.fund ? [row] : [row, benchmark]).map((r) =>
    r.series.map((v) => v / r.series[0] - 1),
  );
  return {
    lines,
    low: Math.min(...lines.flat()),
    high: Math.max(...lines.flat()),
  };
}
