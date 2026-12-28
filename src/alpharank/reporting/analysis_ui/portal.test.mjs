import test from "node:test";
import assert from "node:assert/strict";
import { movements, timeline, compositionRows } from "./portal.js";
const stock = (ticker) => ({ ticker, source: "Legacy", weight: 0.2 });
const past = {
  month: "2026-11",
  signal: "2026-10-30",
  close: "2026-11-30",
  return: 0,
  positions: [
    stock("A"),
    stock("B"),
    { ticker: "SPY", source: "S&P 500", weight: 0.4 },
  ],
};
const pending = {
  ...past,
  month: "2026-12",
  signal: "2026-11-30",
  return: null,
  close: null,
};
const signal = {
  ...pending,
  month: "2027-01",
  signal: "2026-12-24",
  positions: [
    stock("B"),
    stock("C"),
    { ticker: "CSPX.AS", source: "S&P 500", weight: 0.4 },
  ],
};

test("Index wrappers are excluded from stock movements", () => {
  const change = movements(signal, pending);
  assert.deepEqual(change.added, ["C"]);
  assert.deepEqual(change.exits, ["A"]);
  assert.equal(change.retained, 1);
  assert.deepEqual(movements(past).added, []);
});
test("A zero return, a pending portfolio and an anticipation stay distinct in exports", () => {
  const data = timeline({ history: { months: [past, pending] }, signal });
  assert.deepEqual(
    data.map((x) => x.status),
    ["Clôturé", "En cours", "Anticipation"],
  );
  assert.deepEqual(
    data.map((x) => x.return),
    [0, null, null],
  );
  const rows = compositionRows(data);
  assert.equal(rows.length, 9);
  assert.equal(rows.at(-1).signal, "2026-12-24");
  assert.equal(rows.at(-1).status, "Anticipation");
});
