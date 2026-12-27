import {
  alignedFrames as sleeveFrames,
  correlationInputs,
} from "./sleeve_calendar.mjs";
// Browser counterpart of daily/combinations.py and daily/frontiers.py.
import {
  closeMetrics,
  closeRiskMetrics,
  correlation,
  finiteMetric,
  numeric,
  returnsOf,
} from "./browser_statistics.mjs";

export const mixLabel = "Portefeuille composé";
const metricFields = [
  "cagr",
  "annualized_volatility",
  "max_drawdown",
  "sharpe",
  "calmar",
];
const operationColumns = ["transaction_cost", "turnover"];
const concentrationColumns = [
  "n_positions",
  "maximum_position_weight",
  "maximum_sector_weight",
];
const anchorColumns = [
  "month_factor",
  "sealed_monthly_return",
  "valuation_monthly_return",
];

function weighted(frames, weights, field, index) {
  return frames.reduce(
    (value, frame, column) =>
      value + numeric(frame.columns[field][index]) * weights[column],
    0,
  );
}

function monthlyPath(frames, weights, start, end) {
  const { columns } = frames[0];
  if (!columns.month_factor || !columns.sealed_monthly_return) {
    throw new Error(
      "Monthly sleeve rebalancing requires sealed monthly anchors.",
    );
  }
  const returnField = columns.valuation_monthly_return
    ? "valuation_monthly_return"
    : "sealed_monthly_return";
  let capital = 1;
  const { holding_month: months } = columns;
  const path = [];
  for (let index = 0; index < end; index++) {
    if (index && months[index] !== months[index - 1]) {
      capital *= 1 + weighted(frames, weights, returnField, index - 1);
    }
    if (index >= start) {
      path.push(capital * weighted(frames, weights, "month_factor", index));
    }
  }
  return path;
}

function sleevePath(frames, weights, policy, start, end) {
  if (policy === "monthly") return monthlyPath(frames, weights, start, end);
  return Array.from({ length: end - start }, (_, offset) =>
    weighted(frames, weights, "wealth", start + offset),
  );
}

export function combineSleeves(ledger, names, policy) {
  const frames = sleeveFrames(ledger, names);
  const weights = names.map(() => 1 / names.length);
  const { dates } = frames[0];
  const columns = { ...frames[0].columns };
  columns.wealth = sleevePath(frames, weights, policy, 0, dates.length).map(
    finiteMetric,
  );
  const fields =
    policy === "monthly"
      ? [...anchorColumns, ...operationColumns]
      : operationColumns;
  for (const field of fields) {
    if (frames.every((frame) => field in frame.columns)) {
      columns[field] = dates.map((_, index) =>
        finiteMetric(weighted(frames, weights, field, index)),
      );
    }
  }
  if (frames.every((frame) => "estimated_close" in frame.columns)) {
    columns.estimated_close = dates.map((_, index) =>
      frames.some((frame) => Boolean(frame.columns.estimated_close[index])),
    );
  }
  for (const field of concentrationColumns) {
    if (field in columns) columns[field] = dates.map(() => null);
  }
  return { dates, columns };
}

export function sleeveCorrelations(ledger, names, benchmark, frequency) {
  const { strategies, frames, referenceIndex } = correlationInputs(
    ledger,
    names,
    benchmark,
  );
  const observed = frames.map((frame) =>
    returnsOf(frame.columns.wealth.map(numeric)),
  );
  const reference = observed[referenceIndex];
  const active = observed.map((values) =>
    values.map((value, index) => value - reference[index]),
  );
  const matrix = (arrays) =>
    arrays.map((first) => arrays.map((second) => correlation(first, second)));
  return {
    strategies,
    returns: matrix(observed),
    active_returns: matrix(active),
    frequency,
  };
}

function simplexWeights(width) {
  if (width < 2)
    throw new Error("Strategy allocations require at least two sleeves.");
  const allocations = [];
  function visit(prefix, remaining) {
    if (prefix.length === width - 1) {
      if (remaining <= 14)
        allocations.push([...prefix, remaining].map((units) => units / 20));
      return;
    }
    for (let units = 0; units <= Math.min(14, remaining); units++) {
      visit([...prefix, units], remaining - units);
    }
  }
  visit([], 20);
  return allocations;
}

function paretoIndices(points, key) {
  const valid = points.flatMap((point, index) =>
    point.cagr === null || point[key] === null
      ? []
      : [{ index, growth: point.cagr, risk: Math.abs(point[key]) }],
  );
  return valid
    .filter(
      (point) =>
        !valid.some(
          (other) =>
            other.risk <= point.risk &&
            other.growth >= point.growth &&
            (other.risk < point.risk || other.growth > point.growth),
        ),
    )
    .sort((left, right) => left.risk - right.risk || left.growth - right.growth)
    .map((point) => point.index);
}

function recommendations(points) {
  const choices = [
    ["minimum_volatility", "annualized_volatility", 1, "cagr", -1],
    ["maximum_sharpe", "sharpe", -1, "annualized_volatility", 1],
    ["maximum_calmar", "calmar", -1, "annualized_volatility", 1],
  ];
  return Object.fromEntries(
    choices.flatMap(([label, first, a, second, b]) => {
      const candidates = points
        .map((point, index) => ({ point, index }))
        .filter(({ point }) => point[first] !== null && point[second] !== null);
      candidates.sort(
        ({ point: left }, { point: right }) =>
          a * (left[first] - right[first]) ||
          b * (left[second] - right[second]),
      );
      return candidates.length ? [[label, candidates[0].index]] : [];
    }),
  );
}

function frontierPoint(ledger, strategyOrder, weights, window, metrics) {
  const names = strategyOrder.filter((_, index) => weights[index] > 0);
  const frames = sleeveFrames(ledger, names);
  const dates = frames[0].dates;
  const first = dates.indexOf(window.anchor);
  const last = dates.findLastIndex((date) => date <= window.end);
  const wealth = sleevePath(
    frames,
    weights.filter((weight) => weight > 0),
    window.policy,
    first,
    last + 1,
  );
  const view = metrics(wealth);
  return {
    weights,
    ...Object.fromEntries(metricFields.map((key) => [key, view[key]])),
  };
}

export function strategyFrontier(ledger, sliced, strategyOrder, window) {
  const reference = sliced.get(window.benchmark);
  const spy = reference.columns.wealth.map(numeric);
  const metrics = (wealth) =>
    closeMetrics(wealth, spy, reference.dates, window.frequency);
  const riskMetrics = (wealth) =>
    closeRiskMetrics(wealth, spy, reference.dates, window.frequency);
  const points = simplexWeights(strategyOrder.length).map((weights) =>
    frontierPoint(ledger, strategyOrder, weights, window, riskMetrics),
  );
  const references = [...strategyOrder, window.benchmark].map((name) => [
    name,
    metrics(sliced.get(name).columns.wealth.map(numeric)),
  ]);
  return {
    strategy_order: strategyOrder,
    frequency: window.frequency,
    points,
    volatility_frontier_indices: paretoIndices(points, "annualized_volatility"),
    drawdown_frontier_indices: paretoIndices(points, "max_drawdown"),
    recommendations: recommendations(points),
    reference_metrics: Object.fromEntries(references),
  };
}
