// Browser counterpart of daily/loss_risk.py. Only requested series use this projection.
import { finiteMetric, sum } from "./browser_statistics.mjs";

const dayMs = 86_400_000;
const tolerance = 1e-12;
const elapsed = (start, end) => (Date.parse(end) - Date.parse(start)) / dayMs;
const monthIndex = (day) =>
  Number(day.slice(0, 4)) * 12 + Number(day.slice(5, 7)) - 1;
const monthStart = (index) =>
  String(Math.floor(index / 12)).padStart(4, "0") +
  "-" +
  String((index % 12) + 1).padStart(2, "0") +
  "-01";
const calendarMonthEnd = (index) =>
  new Date(Date.parse(monthStart(index + 1)) - dayMs)
    .toISOString()
    .slice(0, 10);

function matchedMonthEnd({ dates, columns }, month) {
  const sealed = columns.sealed_monthly_return?.at(-1);
  const factor = columns.month_factor?.at(-1);
  const anchor = dates.findLastIndex((date) => monthIndex(date) < month);
  if (
    columns.holding_month?.at(-1) !== monthStart(month) ||
    !Number.isFinite(sealed) ||
    !Number.isFinite(factor) ||
    anchor < 0 ||
    monthIndex(dates[anchor]) !== month - 1
  )
    return false;
  const observed = columns.wealth.at(-1) / columns.wealth[anchor];
  return (
    Math.abs(factor - 1 - sealed) <= tolerance &&
    Math.abs(observed - factor) <= tolerance
  );
}

export function coveredEnd(reference, end, monthly, monthlyCloses) {
  const last = reference.dates.at(-1);
  const month = monthIndex(last);
  const civilEnd = calendarMonthEnd(month);
  if (last === civilEnd || end < civilEnd) return last;
  let weekdays = 0;
  for (
    let day = Date.parse(last) + dayMs;
    day <= Date.parse(civilEnd);
    day += dayMs
  ) {
    const weekday = new Date(day).getUTCDay();
    if (weekday !== 0 && weekday !== 6) weekdays++;
  }
  if (
    weekdays > 1 ||
    (weekdays && !monthly && !monthlyCloses?.includes(last, 1))
  )
    return last;
  return matchedMonthEnd(reference, month) ? civilEnd : last;
}

function drawdowns(values) {
  let peak = values[0];
  return values.map((value) => {
    peak = Math.max(peak, value); // NaN propagates from the first unknown peak.
    return value / peak - 1;
  });
}

function episodes(depths, dates) {
  const result = { deepest: null, longest: null };
  if (!depths.every(Number.isFinite)) return result;
  let peak = 0;
  let trough = 0;
  for (let i = 1; i < depths.length; i++) {
    const recovered = depths[i] >= -tolerance;
    if (
      !recovered &&
      (trough === peak || depths[i] < depths[trough] - tolerance)
    )
      trough = i;
    if (!recovered && i < depths.length - 1) continue;
    if (trough !== peak) {
      const episode = {
        depth: depths[trough],
        peak_date: dates[peak],
        trough_date: dates[trough],
        recovery_date: recovered ? dates[i] : null,
        duration_days: elapsed(dates[peak], dates[i]),
        recovery_days: recovered ? elapsed(dates[trough], dates[i]) : null,
      };
      if (!result.deepest || episode.depth < result.deepest.depth - tolerance)
        result.deepest = episode;
      if (
        !result.longest ||
        episode.duration_days > result.longest.duration_days
      )
        result.longest = episode;
    }
    peak = trough = i;
  }
  return result;
}

function extrema(rows) {
  const valid = rows.filter((row) => row !== null);
  const missing = rows.length - valid.length;
  const minimum = (key) =>
    missing || !valid.length
      ? null
      : valid.reduce((worst, row) =>
          row[key] < worst[key] - tolerance ? row : worst,
        );
  return {
    count: rows.length,
    missing,
    absolute: minimum("return"),
    active: minimum("excess_return"),
  };
}

function downMonths(months) {
  const available = months.length > 0 && !months.includes(null);
  const down = available
    ? months.filter((row) => row.benchmark_return < -tolerance)
    : [];
  const average = (key) =>
    down.length ? sum(down.map((row) => row[key])) / down.length : null;
  return {
    count: available ? down.length : null,
    mean_return: average("return"),
    mean_benchmark_return: average("benchmark_return"),
    mean_excess_return: average("excess_return"),
  };
}

function calendarLosses(wealth, benchmark, dates, { start, end }) {
  const closes = new Map(dates.map((day, i) => [monthIndex(day), i]));
  const first = monthIndex(start) + Number(!start.endsWith("-01"));
  const last =
    monthIndex(end) - Number(end !== calendarMonthEnd(monthIndex(end)));
  const period = (from, to) => {
    const anchor = closes.get(from - 1);
    const finish = closes.get(to);
    const total = wealth[finish] / wealth[anchor] - 1;
    const spy = benchmark[finish] / benchmark[anchor] - 1;
    if (!Number.isFinite(total) || !Number.isFinite(spy)) return null;
    return {
      start_date: monthStart(from),
      end_date: calendarMonthEnd(to),
      return: total,
      benchmark_return: spy,
      excess_return: total - spy,
    };
  };
  const months = [];
  const years = [];
  const rolling = [];
  for (let i = first; i <= last; i++) {
    months.push(period(i, i));
    if (i - first < 11) continue;
    const row = period(i - 11, i);
    rolling.push(row);
    if (i % 12 === 11) years.push(row);
  }
  const month = extrema(months);
  const year = extrema(years);
  const yearRolling = extrema(rolling);
  return {
    complete_months: month.count,
    unavailable_months: month.missing,
    complete_12m: yearRolling.count,
    unavailable_12m: yearRolling.missing,
    worst_month: month.absolute,
    worst_month_excess: month.active,
    worst_year: year.absolute,
    worst_year_excess: year.active,
    worst_12m: yearRolling.absolute,
    worst_12m_excess: yearRolling.active,
    down_months: downMonths(months),
  };
}

export function lossProjection(wealth, benchmark, dates, window) {
  const capital = wealth.map((value) => value / wealth[0]);
  const spy = benchmark.map((value) => value / benchmark[0]);
  const relative = capital.map((value, i) => value / spy[i]);
  const absoluteDepths = drawdowns(capital);
  const relativeDepths = drawdowns(relative);
  const absolute = episodes(absoluteDepths, dates);
  const active = episodes(relativeDepths, dates);
  return {
    points: dates.map((date, i) => ({
      date,
      wealth: finiteMetric(capital[i]),
      drawdown: finiteMetric(absoluteDepths[i]),
      relative_wealth: finiteMetric(relative[i]),
      relative_drawdown: finiteMetric(relativeDepths[i]),
    })),
    loss_risk: {
      max_relative_drawdown: finiteMetric(Math.min(...relativeDepths)),
      max_drawdown_gap: finiteMetric(
        Math.min(...absoluteDepths) - Math.min(...drawdowns(spy)),
      ),
      drawdown: absolute.deepest,
      longest_drawdown: absolute.longest,
      relative_drawdown: active.deepest,
      longest_relative_drawdown: active.longest,
      ...calendarLosses(wealth, benchmark, dates, window),
    },
  };
}
