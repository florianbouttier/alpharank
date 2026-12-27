import test from "node:test";
import assert from "node:assert/strict";
import { correlationInputs } from "../../portfolio/daily/sleeve_calendar.mjs";

function data(days, other) {
  const frame = (dates) => ({ dates, columns: { wealth: [1, 1.1, 1.08] } });
  return new Map([
    ["SPY", frame(days)],
    ["A", frame(other)],
  ]);
}

test("reference selection is independent of column order", () => {
  const ledger = data([1, 2, 3], [1, 2, 3]);
  const first = correlationInputs(ledger, ["SPY", "A"], "SPY");
  assert.deepEqual(first.strategies, ["SPY", "A"]);
  assert.equal(first.referenceIndex, 0);
  assert.equal(correlationInputs(ledger, ["A"], "SPY").referenceIndex, 1);
});

test("unequal or repeated intervals cannot define correlation inputs", () => {
  for (const days of [
    [1, 1, 2],
    [1, 3, 2],
    [1, 2, null],
    [1, 2],
  ]) {
    assert.throws(
      () => correlationInputs(data(days, days), ["A"], "SPY"),
      /calendar/,
    );
  }
  const shifted = data([1, 2, 3], [2, 3, 4]);
  assert.throws(() => correlationInputs(shifted, ["A"], "SPY"), /calendar/);
});
