// Browser counterpart of daily/analysis.py and reporting/strategy_analysis/service.py.
import {
  closeMetrics,
  numeric,
  observationPeriods,
  operationMetrics,
  sum,
  yearSummary,
  yearViews,
  yearsBetween,
} from "./browser_statistics.mjs";
import { coveredEnd, lossProjection } from "./browser_loss_risk.mjs";
import {
  combineSleeves,
  mixLabel,
  sleeveCorrelations,
  strategyFrontier,
} from "./browser_sleeves.mjs";

const monthlySource = "monthly_reference";
const dayMs = 86_400_000;

function isIsoDate(value) {
  return (
    typeof value === "string" &&
    /^\d{4}-\d{2}-\d{2}$/.test(value) &&
    Number.isFinite(Date.parse(value)) &&
    new Date(value).toISOString().slice(0, 10) === value &&
    !value.startsWith("0000")
  );
}

function addDays(date, days) {
  return new Date(Date.parse(date) + days * dayMs).toISOString().slice(0, 10);
}

function monthStart(date) {
  return date.slice(0, 7) + "-01";
}

function monthEnd(date) {
  return addDays(monthStart(addDays(monthStart(date), 32)), -1);
}

function monthlyFallback({ start, end }, enabled) {
  const first =
    start === monthStart(start)
      ? start
      : monthStart(addDays(monthStart(start), 32));
  const last = end === monthEnd(end) ? end : addDays(monthStart(end), -1);
  const available = enabled && first <= last;
  return {
    available,
    source: monthlySource,
    start: available ? first : null,
    end: available ? last : null,
    period_changed: available && (first !== start || last !== end),
    reason: available
      ? "Référence mensuelle distincte, sans cours quotidien imputé."
      : "Aucun mois complet inclus dans cette fenêtre, ou source mensuelle non disponible.",
  };
}

function requestWindow(payload, query) {
  const {
    start,
    end,
    source = "history",
    sleeves = [],
    frontier = false,
  } = query;
  const { offline, sources } = payload.analysis ?? {};
  if (offline?.schema_version !== 1) {
    throw new Error(
      "Cette version n’archive pas de registre de calcul hors ligne compatible.",
    );
  }
  if (
    !Object.hasOwn(offline.ledgers, source) ||
    !Object.hasOwn(sources, source)
  ) {
    throw new Error("Unknown daily data source: " + source);
  }
  if (!isIsoDate(start) || !isIsoDate(end) || end < start) {
    throw new Error(
      "Les dates de début et de fin doivent former une fenêtre valide.",
    );
  }
  const bounds = sources[source];
  if (start < bounds.min_date || end > bounds.max_date) {
    throw new Error(
      `La fenêtre dépasse la couverture de cette source : ${bounds.min_date} au ${bounds.max_date}.`,
    );
  }
  if (
    source === monthlySource &&
    (start !== monthStart(start) || end !== monthEnd(end))
  ) {
    throw new Error(
      "La référence mensuelle exige des mois complets : début le 1er, fin le dernier " +
        "jour du mois. Choisissez explicitement ces bornes ; aucun arrondi n'est appliqué.",
    );
  }
  const allowed = payload.portfolio_composer?.strategy_order ?? [];
  if (
    new Set(sleeves).size !== sleeves.length ||
    sleeves.some((name) => !allowed.includes(name))
  ) {
    throw new Error("Unknown or duplicate portfolio sleeve.");
  }
  return { start, end, source, sleeves, frontier, bounds, offline };
}

function decodeLedger({ dates, series }) {
  return new Map(
    Object.entries(series).map(
      ([name, { date_indices: indices, ...columns }]) => [
        name,
        { dates: indices?.map((index) => dates[index]) ?? dates, columns },
      ],
    ),
  );
}

function windowDays(dates, start, end) {
  if (!dates.length || end < dates[0] || start > dates.at(-1)) {
    throw new Error(
      "The requested dates lie outside the daily source coverage.",
    );
  }
  const first = Math.max(
    0,
    dates.findLastIndex((date) => date < start),
  );
  const last = dates.findLastIndex((date) => date <= end);
  if (last <= first) {
    throw new Error(
      "The selected interval contains no realized trading-session return.",
    );
  }
  return dates.slice(first, last + 1);
}

function sliceFrame(frame, start, end) {
  const dates = frame.dates.slice(start, end);
  const columns = Object.fromEntries(
    Object.entries(frame.columns).map(([key, values]) => [
      key,
      values.slice(start, end),
    ]),
  );
  return { dates, columns };
}

function sliceLedger(ledger, days, benchmark) {
  const sliced = new Map();
  for (const [name, frame] of ledger) {
    const first = frame.dates.findIndex((date) => date >= days[0]);
    const last = frame.dates.findLastIndex((date) => date <= days.at(-1));
    if (first === -1 || last < first) continue;
    sliced.set(name, sliceFrame(frame, first, last + 1));
  }
  const reference = sliced.get(benchmark);
  if (
    reference?.dates.length !== days.length ||
    reference.columns.wealth.some(
      (value) => !Number.isFinite(value) || value <= 0,
    )
  ) {
    throw new Error("The benchmark lacks a required observed daily close.");
  }
  for (const { dates } of sliced.values()) {
    if (
      dates.length !== days.length ||
      dates.some((date, index) => date !== days[index])
    ) {
      throw new Error(
        "Every daily strategy must retain the complete benchmark calendar, including gaps.",
      );
    }
  }
  return sliced;
}

function seriesView(frame, benchmark, window) {
  const { dates, columns } = frame;
  const { frequency } = window;
  const wealth = columns.wealth.map(numeric);
  const years = yearsBetween(dates[0], dates.at(-1));
  const yearly = yearViews(wealth, benchmark, dates, window);
  return {
    ...lossProjection(wealth, benchmark, dates, window),
    metrics: {
      ...closeMetrics(wealth, benchmark, dates, frequency),
      ...operationMetrics(sliceFrame(frame, 1).columns, years),
      ...yearSummary(yearly.annual),
    },
    ...yearly,
    coverage: {
      observations: dates.length - 1,
      missing_closes: wealth.filter((value) => !Number.isFinite(value)).length,
      estimated_closes: sum((columns.estimated_close ?? []).map(Number)),
    },
  };
}

function priceGapGroups(gaps, start, end) {
  const groups = new Map();
  for (const gap of gaps) {
    if (gap.valuation_date >= start && gap.valuation_date <= end) {
      const key = JSON.stringify([gap.ticker, gap.holding_month]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(gap);
    }
  }
  for (const group of groups.values()) {
    group.sort((left, right) =>
      compareValues(left.valuation_date, right.valuation_date),
    );
  }
  return groups;
}

function compareValues(left, right) {
  return left > right ? 1 : Number(left !== right) * -1;
}

function priceGaps(payload, source, start, end) {
  const captured = payload.analysis.price_gaps;
  if (source === "recent" || captured == null) return [false, []];
  const grouped = priceGapGroups(captured, start, end);
  if (!grouped.size) return [true, []];
  const seen = new Set();
  const audit = [];
  for (const {
    strategy,
    ticker,
    holding_month,
    target_weight,
  } of payload.holdings) {
    const identity = JSON.stringify([strategy, ticker, holding_month]);
    if (seen.has(identity)) {
      throw new Error(
        "Coverage audit requires unique sealed strategy/ticker/month holdings.",
      );
    }
    seen.add(identity);
    const matches = grouped.get(JSON.stringify([ticker, holding_month]));
    if (!matches) continue;
    const dates = matches.map((gap) => gap.valuation_date);
    audit.push({
      strategy,
      ticker,
      holding_month,
      target_weight,
      first_missing_session: dates[0],
      last_missing_session: dates.at(-1),
      missing_sessions: dates.length,
      dates,
      marks: matches
        .filter((mark) => mark.mark_date != null)
        .map((mark) => ({
          date: mark.valuation_date,
          mark_date: mark.mark_date,
          mark_value: mark.mark_value,
        })),
    });
  }
  audit.sort(
    (left, right) =>
      compareValues(left.strategy, right.strategy) ||
      compareValues(left.holding_month, right.holding_month) ||
      compareValues(left.ticker, right.ticker),
  );
  return [true, audit];
}

function buildView(payload, request, ledger, sliced, days, window) {
  const { start, end, source, sleeves, frontier, bounds, offline } = request;
  const { frequency, benchmark } = window;
  const spy = sliced.get(benchmark).columns.wealth.map(numeric);
  const [available, gaps] = priceGaps(payload, source, days[0], days.at(-1));
  return {
    requested_start: start,
    requested_end: end,
    start_date: frequency === "monthly" ? start : days[1],
    end_date: days.at(-1),
    anchor_date: days[0],
    frequency,
    periods_per_year: observationPeriods(frequency),
    series: Object.fromEntries(
      [...sliced].map(([name, frame]) => [
        name,
        seriesView(frame, spy, window),
      ]),
    ),
    ...(sleeves.length
      ? {
          correlations: sleeveCorrelations(
            sliced,
            sleeves,
            benchmark,
            frequency,
          ),
        }
      : {}),
    ...(frontier
      ? {
          frontier: strategyFrontier(
            ledger,
            sliced,
            payload.strategy_frontiers.strategy_order,
            window,
          ),
        }
      : {}),
    price_gap_audit_available: available,
    price_gaps: gaps,
    monthly_fallback: monthlyFallback(
      request,
      source !== "recent" && Object.hasOwn(offline.ledgers, monthlySource),
    ),
    source,
    valuation_policy: bounds.valuation_policy ?? "observed_only",
    valuation_reconciliation:
      source === "history"
        ? offline.valuation_reconciliation.filter(
            (row) => row.endpoint >= days[0] && row.endpoint <= end,
          )
        : [],
    ...(payload.analysis.versions?.current_version_id
      ? { version_id: payload.analysis.versions.current_version_id }
      : {}),
  };
}

/** Recalculate a bounded query using only the captured, versioned report payload. */
export function analyzeOffline(payload, query) {
  const request = requestWindow(payload, query);
  const { source, start, end, sleeves, frontier, offline } = request;
  const captured = offline.ledgers[source];
  const ledger = decodeLedger(captured);
  const days = windowDays(captured.dates, start, end);
  const window = {
    start: start > captured.dates[0] ? start : addDays(captured.dates[0], 1),
    end,
    anchor: days[0],
    frequency: source === monthlySource ? "monthly" : "daily",
    benchmark: offline.benchmark_strategy,
    policy: source === "recent" ? "entry" : "monthly",
  };
  if (sleeves.length)
    ledger.set(mixLabel, combineSleeves(ledger, sleeves, window.policy));
  const sliced = sliceLedger(ledger, days, window.benchmark);
  const monthly =
    source === "history" ? offline.ledgers.monthly_reference : null;
  const monthlySpy = monthly?.series[window.benchmark];
  const closes = monthlySpy
    ? (monthlySpy.date_indices?.map((index) => monthly.dates[index]) ??
      monthly.dates)
    : null;
  window.end = coveredEnd(
    sliced.get(window.benchmark),
    end,
    source === monthlySource,
    closes,
  );
  if (frontier && !payload.strategy_frontiers?.strategy_order) {
    throw new Error(
      "Cette version n'archive pas de politique de frontière ; aucune n'est inventée.",
    );
  }
  return buildView(payload, request, ledger, sliced, days, window);
}
