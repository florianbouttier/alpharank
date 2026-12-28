import test from "node:test";
import assert from "node:assert/strict";
import {
  projectPurchase,
  describeMarkets,
} from "../../portfolio/daily/browser_purchase.mjs";

const rows = [
  { ticker: "A", weight: 0.6, close: 30, ccy: "USD", sector: "Santé" },
  {
    ticker: "B",
    weight: 0.4,
    close: 10,
    ccy: "EUR",
    fund: { sectors: { Santé: 0.75, Tech: 0.25 }, overlap: { A: 0, C: 0.1 } },
  },
  { ticker: "C", weight: 0, close: 60, ccy: "USD", sector: "Tech" },
];
const inputs = { budget: 105, reserve: 5, fx: 1.5, locked: { C: 2 } };

test("Only new money is sized, protected quantities do not change", () => {
  const s = projectPurchase(rows, inputs);
  assert.deepEqual(
    s.rows.map((r) => r.units),
    [3, 4, 2],
  );
  assert.equal(s.cash, 5);
  assert.equal(s.total, 185);
  assert.equal(s.rows[2].indirect, 4);
  assert.equal(s.rows[2].exposure, 84 / 185);
  assert.ok(
    Math.abs(s.sectors.find(([name]) => name === "Tech")[1] - 90 / 185) < 1e-10,
  );
  assert.deepEqual(
    projectPurchase(rows, { ...inputs, budget: 75 }).rows.map((r) => r.units),
    [2, 3, 2],
  );
});
test("Reject leverage, duplicate symbols, stale or absent inputs", () => {
  for (const extra of [
    { fx: 0 },
    { reserve: 106 },
    { locked: {} },
    { locked: { C: -1 } },
    { locked: { C: 2, A: 1 } },
    { budget: NaN },
  ]) {
    assert.throws(() => projectPurchase(rows, { ...inputs, ...extra }));
  }
  assert.throws(() => projectPurchase([...rows, rows[2]], inputs));
  assert.throws(() =>
    projectPurchase(
      rows.map((r) => ({ ...r, weight: r.weight / 2 })),
      inputs,
    ),
  );
});
test("Use the issuer calendar for ETF returns and require complete SPY alignment for US stocks", () => {
  const prices = {
    "2025-01-02": 100,
    "2025-10-02": 100,
    "2025-12-02": 120,
    "2026-01-02": 144,
  };
  const source = {
    date: "2026-01-02",
    windows: ["2025-12-02", "2025-10-02", "2025-01-02"],
    spy: prices,
    rows: rows.map((r) => ({ ...r, prices: { ...prices } })),
  };
  const a = describeMarkets(source);
  assert.ok(Math.abs(a.rows[0].month - 0.2) < 1e-12);
  assert.ok(Math.abs(a.rows[0].year - 0.44) < 1e-12);
  delete source.rows[0].prices["2025-10-02"];
  assert.throws(() => describeMarkets(source));
});
