// Browser counterpart of daily/statistics.py and portfolio/performance.py.
// Arrays contain floating-point values; missing marks stay NaN until the JSON boundary.
const periodsPerYear = { daily: 252, monthly: 12 };
const baseFields = [
  "total_return",
  "cagr",
  "annualized_volatility",
  "sharpe",
  "max_drawdown",
  "positive_month_rate",
];
const advancedFields = [
  "sortino",
  "calmar",
  "annualized_excess_return",
  "tracking_error",
  "information_ratio",
  "beta",
  "alpha",
  "correlation",
  "benchmark_hit_rate",
  "var_95",
  "cvar_95",
  "omega",
  "up_capture",
  "down_capture",
  "skewness",
  "excess_kurtosis",
];
const riskFreeRate = 0.02;
const dayMs = 86_400_000;
const riskFields = [...baseFields, "calmar"];
const allFields = [...baseFields, ...advancedFields];

export const finiteMetric = (value) => (Number.isFinite(value) ? value : null);
export const numeric = (value) => (value === null ? NaN : value);
export const sum = (values) =>
  values.reduce((total, value) => total + value, 0);
const mean = (values) => sum(values) / values.length;
const variance = (centered, ddof) =>
  sum(centered.map((value) => value ** 2)) / (centered.length - ddof);
const center = (values) => {
  const average = mean(values);
  return values.map((value) => value - average);
};
export const yearsBetween = (start, end) =>
  (Date.parse(end) - Date.parse(start)) / (dayMs * 365.25);
export const returnsOf = (wealth) =>
  wealth.slice(1).map((value, index) => value / wealth[index] - 1);
export const observationPeriods = (frequency) => periodsPerYear[frequency];

function baseline(values, years, periods) {
  let ending = 1;
  let peak = 1;
  let drawdown = Infinity;
  for (const value of values) {
    ending *= 1 + value;
    peak = Math.max(peak, ending);
    drawdown = Math.min(drawdown, ending / peak - 1);
  }
  const cagr = ending > 0 ? ending ** (1 / years) - 1 : -1;
  const volatility =
    values.length > 1 ? Math.sqrt(variance(center(values), 1) * periods) : 0;
  return {
    total_return: ending - 1,
    cagr,
    annualized_volatility: volatility,
    sharpe: (cagr - riskFreeRate) / volatility,
    max_drawdown: drawdown,
    positive_month_rate: mean(values.map((value) => Number(value > 0))),
  };
}

function quantile(values, probability) {
  const ordered = [...values].sort((left, right) => left - right);
  const rank = (ordered.length - 1) * probability;
  const lowerIndex = Math.floor(rank);
  const upperIndex = Math.ceil(rank);
  const lower = ordered[lowerIndex];
  const upper = ordered[upperIndex];
  const fraction = rank - lowerIndex;
  return fraction < 0.5
    ? lower + (upper - lower) * fraction
    : upper - (upper - lower) * (1 - fraction);
}

function calmar(base) {
  return base.max_drawdown < 0 ? base.cagr / Math.abs(base.max_drawdown) : NaN;
}

function distribution(values, base, periods) {
  const downside = Math.sqrt(
    mean(values.map((value) => Math.min(value, 0) ** 2)) * periods,
  );
  const threshold = quantile(values, 0.05);
  const centered = center(values);
  const deviation = Math.sqrt(variance(centered, 0));
  const gains = sum(values.filter((value) => value > 0));
  const losses = Math.abs(sum(values.filter((value) => value < 0)));
  return {
    sortino: (base.cagr - riskFreeRate) / downside,
    calmar: calmar(base),
    var_95: threshold,
    cvar_95: mean(values.filter((value) => value <= threshold)),
    omega: gains / losses,
    skewness: mean(centered.map((value) => value ** 3)) / deviation ** 3,
    excess_kurtosis:
      mean(centered.map((value) => value ** 4)) / deviation ** 4 - 3,
  };
}

function covariance(centered, reference) {
  return (
    sum(centered.map((value, index) => value * reference[index])) /
    (centered.length - 1)
  );
}

export function correlation(first, second) {
  if (
    first.length < 2 ||
    !first.every(Number.isFinite) ||
    !second.every(Number.isFinite)
  ) {
    return null;
  }
  const centered = center(first);
  const reference = center(second);
  const value =
    covariance(centered, reference) /
    Math.sqrt(variance(centered, 1) * variance(reference, 1));
  return finiteMetric(Math.max(-1, Math.min(1, value)));
}

function capture(values, benchmark, direction) {
  const within = benchmark.map((value) => direction * value > 0);
  return (
    mean(values.filter((_, index) => within[index])) /
    mean(benchmark.filter((_, index) => within[index]))
  );
}

function relativeStatistics(values, benchmark, base, years, periods) {
  const active = values.map((value, index) => value - benchmark[index]);
  const trackingError = Math.sqrt(variance(center(active), 1) * periods);
  const reference = center(benchmark);
  const beta = covariance(center(values), reference) / variance(reference, 1);
  const periodicRiskFree = (1 + riskFreeRate) ** (1 / periods) - 1;
  return {
    annualized_excess_return:
      base.cagr - baseline(benchmark, years, periods).cagr,
    tracking_error: trackingError,
    information_ratio: (periods * mean(active)) / trackingError,
    beta,
    alpha:
      periods *
      (mean(values) -
        periodicRiskFree -
        beta * (mean(benchmark) - periodicRiskFree)),
    correlation: correlation(values, benchmark),
    benchmark_hit_rate: mean(
      values.map((value, index) => Number(value > benchmark[index])),
    ),
    up_capture: capture(values, benchmark, 1),
    down_capture: capture(values, benchmark, -1),
  };
}

function pairedStatistics(values, benchmark, years, periods, advanced) {
  const valid = values.map(
    (value, index) =>
      Number.isFinite(value) && Number.isFinite(benchmark[index]),
  );
  const observed = values.filter((_, index) => valid[index]);
  const reference = benchmark.filter((_, index) => valid[index]);
  if (observed.length === 0) return missingMetrics(advanced);
  const base = baseline(observed, years, periods);
  if (!advanced) return { ...base, calmar: calmar(base) };
  return {
    ...missingMetrics(true),
    ...base,
    ...distribution(observed, base, periods),
    ...(observed.length > 1
      ? relativeStatistics(observed, reference, base, years, periods)
      : {}),
  };
}

function missingMetrics(advanced) {
  return Object.fromEntries(
    (advanced ? allFields : riskFields).map((key) => [key, NaN]),
  );
}

function serializeMetrics(metrics, frequency) {
  if (frequency === "daily") {
    metrics.positive_day_rate = metrics.positive_month_rate;
    delete metrics.positive_month_rate;
  }
  return Object.fromEntries(
    Object.entries(metrics).map(([key, value]) => [key, finiteMetric(value)]),
  );
}

function windowMetrics(wealth, reference, days, frequency, advanced) {
  const years = yearsBetween(days[0], days.at(-1));
  const periods = observationPeriods(frequency);
  if (wealth.every(Number.isFinite) && reference.every(Number.isFinite)) {
    const metrics = pairedStatistics(
      returnsOf(wealth),
      returnsOf(reference),
      years,
      periods,
      advanced,
    );
    if (wealth.length < 3) metrics.annualized_volatility = NaN;
    return serializeMetrics(metrics, frequency);
  }
  const metrics = missingMetrics(advanced);
  if (Number.isFinite(wealth[0]) && Number.isFinite(wealth.at(-1))) {
    const growth = baseline([wealth.at(-1) / wealth[0] - 1], years, periods);
    metrics.total_return = growth.total_return;
    metrics.cagr = growth.cagr;
  }
  return serializeMetrics(metrics, frequency);
}

export function closeMetrics(wealth, reference, days, frequency) {
  return windowMetrics(wealth, reference, days, frequency, true);
}

export function closeRiskMetrics(wealth, reference, days, frequency) {
  return windowMetrics(wealth, reference, days, frequency, false);
}

function observedSummary(series) {
  if (!series?.length || series.includes(null)) return [null, null, null];
  return [mean(series), Math.min(...series), Math.max(...series)].map(
    finiteMetric,
  );
}

export function operationMetrics(frame, years) {
  const metrics = {};
  for (const name of ["turnover", "transaction_cost"]) {
    if (name in frame) {
      metrics["total_" + name] = sum(frame[name]);
      metrics["annualized_" + name] = metrics["total_" + name] / years;
    }
  }
  const months = new Set(frame.holding_month).size;
  const [positions, minimum, maximum] = observedSummary(frame.n_positions);
  const [positionAverage, , positionMaximum] = observedSummary(
    frame.maximum_position_weight,
  );
  const [sectorAverage, , sectorMaximum] = observedSummary(
    frame.maximum_sector_weight,
  );
  return {
    ...metrics,
    average_monthly_turnover:
      months && "total_turnover" in metrics
        ? metrics.total_turnover / months
        : null,
    average_positions: positions,
    minimum_positions: minimum,
    maximum_positions: maximum,
    average_maximum_position_weight: positionAverage,
    maximum_single_name_weight: positionMaximum,
    average_maximum_sector_weight: sectorAverage,
    maximum_sector_weight: sectorMaximum,
  };
}

function riskCards(metrics) {
  const { cagr, annualized_volatility, max_drawdown } = metrics;
  return { cagr, annualized_volatility, max_drawdown };
}

export function yearViews(wealth, benchmark, days, { start, end, frequency }) {
  const annual = [];
  const cumulative = [];
  for (
    let year = Number(start.slice(0, 4));
    year <= Number(end.slice(0, 4));
    year++
  ) {
    const first = days.findIndex(
      (date, index) =>
        index > 0 && date >= start && date.startsWith(String(year)),
    );
    if (first === -1) continue;
    const last = days.findLastIndex((date) => date.startsWith(String(year)));
    const dates = days.slice(first - 1, last + 1);
    const spy = benchmark.slice(first - 1, last + 1);
    const metrics = closeRiskMetrics(
      wealth.slice(first - 1, last + 1),
      spy,
      dates,
      frequency,
    );
    const reference = closeRiskMetrics(spy, spy, dates, frequency).total_return;
    const total = metrics.total_return;
    annual.push({
      year,
      return: total,
      benchmark_return: reference,
      excess_return:
        total === null || reference === null ? null : total - reference,
      partial: start > year + "-01-01" || end < year + "-12-31",
      ...riskCards(metrics),
    });
    const following = closeRiskMetrics(
      wealth.slice(first - 1),
      benchmark.slice(first - 1),
      days.slice(first - 1),
      frequency,
    );
    cumulative.push({ year, ...riskCards(following) });
  }
  return { annual, cumulative };
}

export function yearSummary(annual) {
  const complete = annual.filter((row) => !row.partial);
  const available = complete.filter((row) => row.excess_return !== null);
  const exhaustive =
    available.length > 0 && available.length === complete.length;
  return {
    complete_years: complete.length,
    unavailable_years: complete.length - available.length,
    years_beating_benchmark: exhaustive
      ? complete.filter((row) => row.excess_return > 0).length
      : null,
    worst_year_return: exhaustive
      ? Math.min(...complete.map((row) => row.return))
      : null,
    worst_year_excess: exhaustive
      ? Math.min(...complete.map((row) => row.excess_return))
      : null,
  };
}
