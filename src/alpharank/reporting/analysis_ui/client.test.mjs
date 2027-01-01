import assert from "node:assert/strict";
import test from "node:test";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";
import {
  sourcePolicy,
  BENCHMARK,
  colorFor,
  contiguousSegments,
  format,
  metricDefinition,
  sampledPoints,
  timeKey,
} from "./format.js";

const rendered = buildSync({
  stdin: {
    contents: `import React from 'react';
      import {renderToStaticMarkup} from 'react-dom/server';
      import {FinancialCharts, Frontiers} from './charts.jsx';
      import {LossReview} from './losses.jsx';
      import {CoverageNotice} from './coverage.jsx';
      import {PeriodControls} from './controls.jsx';
      import {VersionBar, VersionFacts, VersionMetrics, versionHref, comparisonMatches} from './versions.jsx';
      import {Correlations, KpiTable} from './tables.jsx';
      export const frontier = data => renderToStaticMarkup(React.createElement(Frontiers, {data, dark:false}));
      export const charts = props => renderToStaticMarkup(React.createElement(FinancialCharts, props));
      export const losses = props => renderToStaticMarkup(React.createElement(LossReview, props));
      export const coverage = props => renderToStaticMarkup(React.createElement(CoverageNotice, props));
      export const controls = props => renderToStaticMarkup(React.createElement(PeriodControls, props));
      export const versions = props => renderToStaticMarkup(React.createElement(VersionBar, props));
      export const versionFacts = version => renderToStaticMarkup(React.createElement(VersionFacts, {version}));
      export const versionMetrics = props => renderToStaticMarkup(React.createElement(VersionMetrics, props));
      export {versionHref, comparisonMatches};
      export const correlations = props => renderToStaticMarkup(React.createElement(Correlations, props));
      export const kpis = props => renderToStaticMarkup(React.createElement(KpiTable, props));`,
    resolveDir: fileURLToPath(new URL(".", import.meta.url)),
  },
  bundle: true,
  platform: "node",
  format: "cjs",
  write: false,
  define: { "process.env.NODE_ENV": '"production"' },
});
const renderedModule = { exports: {} };
new Function("module", "exports", "require", rendered.outputFiles[0].text)(
  renderedModule,
  renderedModule.exports,
  createRequire(import.meta.url),
);

test("frontier keeps complete references when no mix has observable risk", () => {
  const html = renderedModule.exports.frontier({
    source: "history",
    frontier: {
      points: [
        {
          weights: [0.5, 0.5],
          cagr: 0.2,
          annualized_volatility: null,
          max_drawdown: null,
        },
      ],
      strategy_order: ["Legacy · Frequency", "Boosting · Top 5"],
      recommendations: {},
      reference_metrics: {
        [BENCHMARK]: {
          cagr: 0.1,
          annualized_volatility: 0.15,
          max_drawdown: -0.2,
        },
        "Boosting · Top 5": {
          cagr: 0.2,
          annualized_volatility: 0.3,
          max_drawdown: -0.35,
        },
      },
    },
  });
  assert.equal((html.match(/<svg/g) || []).length, 2);
  assert.equal((html.match(/<rect/g) || []).length, 4);
  assert.match(html, /Aucun mélange admissible/);
  assert.ok(
    html.indexOf("Rendement / drawdown") <
      html.indexOf("Rendement / volatilité"),
  );
});

test("the net CAGR gap leads and a relative chart always labels the relative drawdown", () => {
  const data = {
    frequency: "monthly",
    series: {
      Alpha: {
        metrics: { annualized_excess_return: 0.031, cagr: 0.151 },
        points: [
          {
            date: "2025-11-28",
            wealth: 1.1,
            relative_wealth: 0.9,
            drawdown: 0,
            relative_drawdown: -0.1,
          },
        ],
      },
      [BENCHMARK]: {
        metrics: { annualized_excess_return: 0, cagr: 0.12 },
        points: [],
      },
    },
  };
  const props = { data, names: ["Alpha", BENCHMARK] };
  const table = renderedModule.exports.kpis(props);
  assert.match(table, /\+3,10\spt/);
  assert.ok(table.indexOf("Écart de CAGR") < table.indexOf("Volatilité"));
  const chart = renderedModule.exports.charts({ ...props, relative: true });
  assert.match(chart, /Drawdown relatif au SPY/);
  assert.match(chart, /-10,00\s%/);
  assert.doesNotMatch(
    renderedModule.exports.charts(props),
    /Drawdown relatif au SPY/,
  );
});

test("losses keep independent lows, paired returns and unfinished relative recovery distinct", () => {
  const episode = {
    depth: -0.16,
    peak_date: "2024-01-03",
    trough_date: "2024-02-01",
    recovery_date: "2024-03-01",
    recovery_days: 29,
    duration_days: 58,
  };
  const loss_risk = {
    drawdown: episode,
    max_drawdown_gap: -0.04,
    relative_drawdown: {
      ...episode,
      depth: -0.18,
      recovery_date: null,
      recovery_days: null,
      duration_days: 364,
    },
    worst_month: {
      start_date: "2024-02-01",
      end_date: "2024-02-29",
      return: -0.16,
      benchmark_return: -0.12,
      excess_return: -0.04,
    },
    worst_month_excess: {
      start_date: "2024-04-01",
      end_date: "2024-04-30",
      return: 0.02,
      benchmark_return: 0.09,
      excess_return: -0.07,
    },
    down_months: {
      count: 3,
      mean_return: -0.02,
      mean_benchmark_return: -0.01,
      mean_excess_return: -0.01,
    },
  };
  const data = {
    frequency: "daily",
    series: {
      Alpha: {
        metrics: { annualized_excess_return: 0.054, correlation: 0.67 },
        loss_risk,
      },
      [BENCHMARK]: {
        metrics: { max_drawdown: -0.12 },
        loss_risk: { drawdown: { ...episode, depth: -0.12 } },
      },
    },
  };
  const html = renderedModule.exports.losses({
    data,
    names: ["Alpha", BENCHMARK],
  });
  assert.match(html, /29 j/);
  assert.match(html, /En cours/);
  assert.match(html, /févr\. 2024/);
  assert.match(html, /avr\. 2024.*2,00\s%.*9,00\s%.*-7,00\spt/);
  assert.match(html, /-4,00\spt/);
  assert.match(html, /0,67/);
  assert.match(html, /-1,00\spt/);
});

test("the composer distinguishes missing coverage, no declines and a gross follow-up", () => {
  const data = {
    source: "recent",
    frequency: "daily",
    series: {
      "Portefeuille composé": {
        metrics: { max_drawdown: null, unavailable_years: 1 },
        loss_risk: { unavailable_months: 2, down_months: { count: null } },
      },
      [BENCHMARK]: {
        metrics: { max_drawdown: 0 },
        loss_risk: { drawdown: null },
      },
    },
  };
  const html = renderedModule.exports.losses({
    data,
    names: ["Portefeuille composé", BENCHMARK],
  });
  assert.match(html, /Mon portefeuille/);
  assert.match(html, /brut de frais/);
  assert.match(html, /Indisponible/);
  assert.match(html, /Aucune baisse/);
  assert.match(html, /2 mois/);
  assert.doesNotMatch(html, /0,00\s%|Aucun mois de baisse/);
});

test("source policy never labels the frozen gross cohort as monthly net rebalancing", () => {
  const recent = sourcePolicy("recent");
  assert.match(recent.composer, /à l’entrée/);
  assert.match(recent.composer, /brut de frais/);
  assert.match(recent.frontier, /sans rééquilibrage/);
  assert.match(recent.sidebar, /sans rééquilibrage/);
  assert.doesNotMatch(
    Object.values(recent).join(" "),
    /chaque mois|mensuel|Frais propres inclus/,
  );
  assert.match(sourcePolicy("history").composer, /chaque mois/);
  assert.match(sourcePolicy("history").composer, /Frais propres inclus/);
  assert.deepEqual(sourcePolicy("monthly_reference"), sourcePolicy("history"));
});

test("daily mark fallback is labelled estimated and exposes dated marks without claiming cash", () => {
  const html = renderedModule.exports.coverage({
    data: {
      frequency: "daily",
      valuation_policy: "last_observed_mark_v1",
      series: {
        Visible: { coverage: { estimated_closes: 13, missing_closes: 0 } },
      },
      price_gaps: [
        {
          strategy: "Visible",
          ticker: "NLSN",
          holding_month: "2022-10-01",
          missing_sessions: 13,
          target_weight: 0.2,
          dates: ["2022-10-13"],
          marks: [
            { date: "2022-10-13", mark_date: "2022-10-12", mark_value: 27.98 },
          ],
        },
      ],
      valuation_reconciliation: [],
    },
    names: ["Visible"],
  });
  assert.match(html, /estimés/);
  assert.match(html, /27,98/);
  assert.match(html, /12 oct\. 2022/);
  assert.match(html, /ni une vente/);
  assert.doesNotMatch(html, /Utiliser la référence mensuelle/);
});

test("estimated and strict valuation versions have visibly different labels", () => {
  const entries = [
    "observed_only",
    "last_observed_mark_v1",
    "frozen_orders_cash_and_documented_exit_scenario",
  ].map((policy, i) => ({
    id: `bt-${i}`,
    replay_at_utc: "2026-10-31",
    strategies: ["A"],
    valuation_policy: policy,
  }));
  const html = renderedModule.exports.versions({
    payload: {
      analysis: {
        versions: {
          entries,
          current_version_id: "bt-1",
          default_version_id: "bt-1",
        },
      },
    },
  });
  assert.match(html, /Repli quotidien/);
  assert.match(html, /Strict/);
  assert.match(html, /Scénario mensuel estimé/);
});

test("KPI rows keep a visible estimated-valuation label on affected series only", () => {
  const html = renderedModule.exports.kpis({
    data: {
      frequency: "daily",
      series: {
        Alpha: {
          metrics: { annualized_volatility: 0.2 },
          coverage: { estimated_closes: 4 },
        },
        [BENCHMARK]: {
          metrics: { annualized_volatility: 0.1 },
          coverage: { estimated_closes: 0 },
        },
      },
    },
    names: ["Alpha", BENCHMARK],
  });
  assert.equal((html.match(/avec repli/g) || []).length, 1);
});

test("monthly risk labels never claim daily observations", () => {
  for (const field of [
    "annualized_volatility",
    "max_drawdown",
    "tracking_error",
    "correlation",
    "var_95",
    "cvar_95",
    "benchmark_hit_rate",
    "omega",
  ]) {
    const definition = metricDefinition(field, "monthly");
    assert.doesNotMatch(definition.join(" "), /quotidien|journali|252/);
    assert.match(definition.join(" "), /mois|mensuel/);
  }
  assert.match(metricDefinition("annualized_volatility", "daily")[2], /252/);
  const html = renderedModule.exports.correlations({
    correlations: {
      frequency: "monthly",
      strategies: [BENCHMARK],
      returns: [[1]],
      active_returns: [[null]],
    },
  });
  assert.match(html, /rendements mensuels/);
  assert.doesNotMatch(html, /quotidien|journalier/);
});

test("monthly KPI table preserves monthly tails and does not expose positive-day rates", () => {
  const html = renderedModule.exports.kpis({
    data: {
      frequency: "monthly",
      series: {
        [BENCHMARK]: {
          metrics: {
            positive_day_rate: 0.5,
            positive_month_rate: 0.6,
            var_95: -0.1,
            cvar_95: -0.2,
          },
        },
      },
    },
    names: [BENCHMARK],
    full: true,
  });
  assert.match(html, /Mois positifs/);
  assert.match(html, /VaR 95 % mensuelle/);
  assert.doesNotMatch(html, /Séances positives|VaR 95 % quotidienne/);
});

test("coverage audit is restricted to displayed sleeves and fallback names exact changed bounds", () => {
  const data = {
    frequency: "daily",
    series: { Visible: { coverage: { missing_closes: 13 } } },
    price_gap_audit_available: true,
    price_gaps: [
      {
        strategy: "Visible",
        ticker: "NLSN",
        holding_month: "2022-10-01",
        first_missing_session: "2022-10-13",
        last_missing_session: "2022-10-31",
        missing_sessions: 13,
        target_weight: 0.2,
        dates: ["2022-10-13"],
      },
      { strategy: "Hidden", ticker: "ABMD" },
    ],
    monthly_fallback: {
      available: true,
      source: "monthly_reference",
      start: "2020-02-01",
      end: "2026-07-31",
      period_changed: true,
    },
  };
  const html = renderedModule.exports.coverage({
    data,
    names: ["Visible"],
    onMonthlyFallback: () => {},
  });
  assert.match(html, /NLSN/);
  assert.doesNotMatch(html, /ABMD/);
  assert.match(html, /apply-monthly-fallback/);
  assert.match(html, /1 févr\. 2020/);
  assert.match(html, /31 juil\. 2026/);
  assert.match(html, /bornes modifiées/);
  const monthly = renderedModule.exports.coverage({
    data: { ...data, frequency: "monthly" },
    names: ["Visible"],
  });
  assert.match(monthly, /12 observations\/an/);
  assert.match(monthly, /ne corrige pas les anciennes hypothèses/);
  assert.match(monthly, /NLSN/);
  assert.doesNotMatch(monthly, /apply-monthly-fallback/);
});

test("date drafts are explicitly unapplied and monthly view offers no daily resolution", () => {
  const props = {
    settings: {
      sources: {
        history: { label: "Backtest" },
        monthly_reference: { label: "Référence mensuelle" },
      },
    },
    source: "history",
    draft: { start: "2020-01-01", end: "2026-02-28" },
    period: { start: "2020-01-01", end: "2026-08-31" },
    onSource: () => {},
    setDraft: () => {},
    onApply: () => {},
    resolution: "D1",
    setResolution: () => {},
  };
  const html = renderedModule.exports.controls(props);
  assert.match(html, /Dates modifiées, non appliquées/);
  assert.match(html, /31 août 2026/);
  const applied = renderedModule.exports.controls({
    ...props,
    draft: props.period,
  });
  assert.doesNotMatch(applied, /unapplied-dates/);
  const monthly = renderedModule.exports.controls({
    ...props,
    source: "monthly_reference",
  });
  assert.match(monthly, /12 observations\/an/);
  assert.match(monthly, /Mois calendaires complets uniquement/);
  assert.doesNotMatch(monthly, /Résolution visuelle|Chaque séance/);
  assert.doesNotMatch(html, /analysis-source|Backtest historique|Données/);
});

test("daily presentation preserves every supplied observation and its anchor", () => {
  const points = [
    { date: "2025-12-31", wealth: 1 },
    { date: "2026-01-02", wealth: 1.03 },
    { date: "2026-01-05", wealth: 1.01 },
  ];
  assert.equal(sampledPoints(points, "D1", "wealth"), points);
  assert.equal(points[0].wealth, 1);
});

test("coarser presentation retains gaps instead of hiding them between weekly points", () => {
  const points = [
    { date: "2025-12-31", wealth: 1 },
    { date: "2026-01-02", wealth: 1.03 },
    { date: "2026-01-05", wealth: null },
    { date: "2026-01-06", wealth: 1.01 },
    { date: "2026-01-09", wealth: 1.02 },
  ];
  for (const resolution of ["W1", "M1"]) {
    const sampled = sampledPoints(points, resolution, "wealth");
    assert.equal(sampled[0], points[0]);
    assert(sampled.includes(points[2]));
    assert.equal(sampled.at(-1), points.at(-1));
  }
});

test("separate line segments cannot bridge unavailable observations", () => {
  const segments = contiguousSegments(
    [
      { date: "2026-01-01", drawdown: 0 },
      { date: "2026-01-02", drawdown: -0.1 },
      { date: "2026-01-03", drawdown: null },
      { date: "2026-01-04", drawdown: -0.05 },
    ],
    "drawdown",
  );
  assert.deepEqual(
    segments.map((segment) => segment.length),
    [2, 1],
  );
  assert.equal(segments[0][0].value, 0);
  assert(!segments.flat().some((point) => point.value === null));
});

test("missing or undefined KPI are not displayed as zero", () => {
  for (const value of [null, undefined, NaN, Infinity])
    assert.equal(format(value, "pct"), "—");
  assert.notEqual(format(0, "pct"), "—");
});

test("native chart dates stay zero padded and benchmark color is stable", () => {
  assert.equal(timeKey({ year: 2026, month: 1, day: 5 }), "2026-01-05");
  assert.equal(timeKey("2026-01-05"), "2026-01-05");
  assert.equal(colorFor(BENCHMARK), "#8a97ab");
});

const versionFixture = {
  id: "bt-current",
  replay_at_utc: "2026-10-31T17:17:51Z",
  snapshot_at_utc: "2026-10-31T16:11:44Z",
  price_as_of_date: "2026-10-30",
  start_date: "2011-08-01",
  end_date: "2026-09-30",
  last_close: "2026-09-30",
  strategies: ["Boosting · Top 5", BENCHMARK],
  cost_policy: { bps_times_turnover: 10 },
  zero_cost_strategies: [],
  composition_id: "c".repeat(64),
  replay_git_commit: "a".repeat(40),
};

test("version controls expose economic dates, not the HTML date or technical cohorts", () => {
  const html = renderedModule.exports.versions({
    payload: {
      generated_at_utc: "2026-11-22T00:00:00Z",
      analysis: {
        versions: {
          current_version_id: versionFixture.id,
          default_version_id: versionFixture.id,
          entries: [versionFixture],
        },
      },
      current_portfolio: {
        decision_month: "2026-09-01",
        holding_month: "2026-10-01",
      },
      recent_valuation: { latest_close: "2026-11-20" },
    },
  });
  assert.match(html, /Version du backtest/);
  assert.match(html, /Replay du 31 oct\. 2026/);
  assert.match(html, /Historique calculé jusqu’au 30 sept\. 2026/);
  assert.match(html, /Backtest de recherche/);
  assert.match(html, /cccccccccccc/);
  assert.match(html, /cours du snapshot au 30 oct\. 2026/);
  assert.match(html, /décision en septembre 2026/);
  assert.match(html, /valorisé au 20 nov\. 2026/);
  assert.match(html, /Aucun rééquilibrage après ce mois/);
  assert.match(html, /hors backtest/);
  assert.doesNotMatch(html, /22 nov|analysis-source|monthly_reference/);
});

test("version navigation preserves the audit tab and never accepts an unregistered target", () => {
  const versionHref = renderedModule.exports.versionHref;
  const context = {
    current_version_id: "bt-current",
    default_version_id: "bt-current",
    entries: [{ id: "bt-current" }, { id: "bt-old" }],
  };
  assert.equal(
    versionHref(context, "bt-old", "http://127.0.0.1:8765/?report=ui#sources"),
    "http://127.0.0.1:8765/backtest_performance_report.html?version=bt-old#sources",
  );
  assert.equal(
    versionHref(
      context,
      "bt-old",
      "file:///reports/run/backtest_performance_report.html#methodes",
    ),
    "file:///reports/run/versions/bt-old/backtest_performance_report.html#methodes",
  );
  assert.equal(
    versionHref(
      { ...context, current_version_id: "bt-old" },
      "bt-current",
      "file:///reports/run/versions/bt-old/backtest_performance_report.html#sources",
    ),
    "file:///reports/run/backtest_performance_report.html#sources",
  );
  assert.throws(
    () => versionHref(context, "../../secret", "http://127.0.0.1:8765/"),
    /absente du catalogue/,
  );
});

test("a prior comparison cannot be shown under newly applied versions or dates", () => {
  const query = {
    left: "bt-current",
    right: "bt-old",
    start: "2026-01-01",
    end: "2026-09-30",
    frequency: "daily",
  };
  const result = {
    left_version_id: query.left,
    right_version_id: query.right,
    requested_start: query.start,
    requested_end: query.end,
    frequency: query.frequency,
  };
  const matches = renderedModule.exports.comparisonMatches;
  assert.equal(matches(result, query), true);
  for (const [key, value] of [
    ["left", "another"],
    ["right", "another"],
    ["start", "2026-02-01"],
    ["end", "2026-08-31"],
    ["frequency", "monthly"],
  ])
    assert.equal(matches(result, { ...query, [key]: value }), false);
  assert.equal(matches(null, query), false);
});

test("version facts retain cost exceptions and comparator preserves undefined monthly risk", () => {
  const facts = renderedModule.exports.versionFacts({
    ...versionFixture,
    zero_cost_strategies: ["Legacy · Equal"],
  });
  assert.match(facts, /Frais archivés nuls/);
  assert.match(facts, /Legacy équipondéré/);
  const html = renderedModule.exports.versionMetrics({
    left: versionFixture,
    right: { ...versionFixture, id: "bt-old" },
    field: "annualized_volatility",
    result: {
      frequency: "monthly",
      start_date: "2020-01-31",
      end_date: "2026-09-30",
      metrics: [
        {
          strategy: BENCHMARK,
          left: { annualized_volatility: null },
          right: { annualized_volatility: 0.15 },
        },
      ],
      left_only_strategies: ["Sectorielle"],
      right_only_strategies: [],
      holdings: {
        changed_positions: 2,
        changed_baskets: 1,
        by_month: [
          {
            holding_month: "2026-01-01",
            strategy: BENCHMARK,
            changed_positions: 2,
          },
        ],
      },
    },
  });
  assert.match(html, /12 observations\/an/);
  assert.match(html, /<td>—<\/td>/);
  assert.match(html, /Sectorielle/);
  assert.match(html, /Un changement de titre compte une sortie et une entrée/);
  assert.doesNotMatch(html, /252|quotidien/);
});
