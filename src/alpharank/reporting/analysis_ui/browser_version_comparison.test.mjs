import assert from "node:assert/strict";
import test from "node:test";
import { compareOfflineVersions } from "../../portfolio/daily/browser_version_comparison.mjs";

const query = { start: "2026-02-03", end: "2026-03-28", source: "history" };
const holding = (strategy, holding_month, ticker, target_weight) => ({
  strategy,
  holding_month,
  ticker,
  target_weight,
});
const portfolio = (side, strategy_order, holdings, contracts) => ({
  strategy_order,
  holdings,
  contracts,
  lineage: { composition_id: side, replay_git_commit: "code" },
  view: {
    anchor_date: "2026-02-02",
    start_date: "2026-02-03",
    end_date: "2026-03-27",
    frequency: "daily",
    series: Object.fromEntries(
      strategy_order.map((name) => [
        name,
        { metrics: { total_return: side === "left" ? 0.1 : 0.2 } },
      ]),
    ),
  },
});
const left = portfolio(
  "left",
  ["Zeta", "Alpha", "Only A", "SPY"],
  [
    holding("Zeta", "2026-02-01", "OLD", 1),
    holding("Alpha", "2026-02-01", "SAME", 0.02),
    holding("Alpha", "2026-02-01", "REWEIGHTED", 0.98),
    holding("Alpha", "2026-03-01", "MISSING_WEIGHT", null),
    holding("Alpha", "2026-01-01", "BEFORE_WINDOW", 1),
    holding("Only A", "2026-02-01", "EXCLUDED", 1),
  ],
  {
    timing: { facts: [{ a: 10, b: null }], holding: "monthly" },
    transaction_cost: { bps_times_turnover: 10 },
    sector_release: null,
    report_task: "A",
  },
);
const right = portfolio(
  "right",
  ["SPY", "Alpha", "Zeta", "Only B"],
  [
    holding("Zeta", "2026-02-01", "NEW", 1),
    holding("Alpha", "2026-02-01", "SAME", 0.02 + 1e-13),
    holding("Alpha", "2026-02-01", "REWEIGHTED", 0.97),
    holding("Alpha", "2026-03-01", "MISSING_WEIGHT", null),
    holding("Alpha", "2026-04-01", "AFTER_WINDOW", 1),
    holding("Only B", "2026-02-01", "EXCLUDED", 1),
  ],
  {
    transaction_cost: { bps_times_turnover: 1 },
    timing: { holding: "monthly", facts: [{ b: null, a: 10 }] },
    benchmark: "SPY",
    report_task: "B",
  },
);
const analyze = (payload) => payload.view;

test("archived comparisons retain common KPI order and audit weights and contracts", () => {
  const seenQueries = [];
  const result = compareOfflineVersions(
    left,
    right,
    query,
    (payload, input) => {
      seenQueries.push(input);
      return payload.view;
    },
  );
  assert.deepEqual(seenQueries, [query, query]);
  assert.equal(result.requested_start, "2026-02-03");
  assert.equal(result.requested_end, "2026-03-28");
  assert.equal(result.anchor_date, "2026-02-02");
  assert.equal(result.start_date, "2026-02-03");
  assert.equal(result.end_date, "2026-03-27");
  assert.equal(result.frequency, "daily");
  assert.deepEqual(
    result.metrics,
    ["Zeta", "Alpha", "SPY"].map((strategy) => ({
      strategy,
      left: { total_return: 0.1 },
      right: { total_return: 0.2 },
    })),
  );
  assert.deepEqual(result.left_only_strategies, ["Only A"]);
  assert.deepEqual(result.right_only_strategies, ["Only B"]);
  assert.deepEqual(result.changed_contract_fields, [
    "benchmark",
    "transaction_cost",
  ]);
  assert.equal(result.snapshot_changed, true);
  assert.equal(result.code_changed, false);
  assert.equal(result.holdings.compared_positions, 5);
  assert.equal(result.holdings.changed_positions, 4);
  assert.equal(result.holdings.changed_baskets, 3);
  assert.deepEqual(result.holdings.by_month, [
    { strategy: "Alpha", holding_month: "2026-02-01", changed_positions: 1 },
    { strategy: "Zeta", holding_month: "2026-02-01", changed_positions: 2 },
    { strategy: "Alpha", holding_month: "2026-03-01", changed_positions: 1 },
  ]);
});

test("comparisons reject calendar differences and propagate source coverage failures", () => {
  assert.throws(
    () =>
      compareOfflineVersions(
        left,
        { ...right, view: { ...right.view, end_date: "2026-03-26" } },
        query,
        analyze,
      ),
    /same effective calendar: end_date/,
  );
  const outsideCoverage = new Error("La fenêtre dépasse la couverture.");
  assert.throws(
    () =>
      compareOfflineVersions(left, right, query, (payload) => {
        if (payload === right) throw outsideCoverage;
        return payload.view;
      }),
    outsideCoverage,
  );
  for (const patch of [
    { source: "recent" },
    { sleeves: ["Alpha"] },
    { frontier: true },
  ]) {
    assert.throws(
      () =>
        compareOfflineVersions(left, right, { ...query, ...patch }, analyze),
      /only accepts the historical daily\/monthly observations/,
    );
  }
});

test("monthly reference preserves its frequency and duplicate holding keys fail", () => {
  const monthly = {
    ...query,
    start: "2026-02-01",
    end: "2026-03-31",
    source: "monthly_reference",
  };
  assert.equal(
    compareOfflineVersions(left, right, monthly, (payload) => ({
      ...payload.view,
      frequency: "monthly",
    })).frequency,
    "monthly",
  );
  assert.throws(
    () =>
      compareOfflineVersions(
        { ...left, holdings: [...left.holdings, left.holdings[0]] },
        right,
        query,
        analyze,
      ),
    /unique strategy\/month\/ticker holdings/,
  );
});
