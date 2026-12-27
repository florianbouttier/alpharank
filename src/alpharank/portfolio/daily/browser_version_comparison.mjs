function equalContractValue(left, right) {
  if (left === right) return true;
  if (left == null || right == null) return left == null && right == null;
  if (
    typeof left !== "object" ||
    typeof right !== "object" ||
    Array.isArray(left) !== Array.isArray(right)
  )
    return false;
  const keys = Object.keys(left);
  return (
    keys.length === Object.keys(right).length &&
    keys.every(
      (key) =>
        Object.hasOwn(right, key) && equalContractValue(left[key], right[key]),
    )
  );
}

function holdingCounts(left, right, start, end) {
  const rightStrategies = new Set(right.strategy_order);
  const common = new Set(
    left.strategy_order.filter((name) => rightStrategies.has(name)),
  );
  const firstMonth = start.slice(0, 7) + "-01";
  const lastMonth = end.slice(0, 7) + "-01";
  const positions = new Map();
  for (const [payload, side] of [
    [left, "left"],
    [right, "right"],
  ]) {
    for (const row of payload.holdings) {
      const { strategy, holding_month, ticker, target_weight } = row;
      if (
        !common.has(strategy) ||
        holding_month < firstMonth ||
        holding_month > lastMonth
      )
        continue;
      const key = JSON.stringify([strategy, holding_month, ticker]);
      const pair = positions.get(key) || { strategy, holding_month };
      if (Object.hasOwn(pair, side))
        throw new Error(
          "Version comparison requires unique strategy/month/ticker holdings.",
        );
      pair[side] = target_weight;
      positions.set(key, pair);
    }
  }
  const changedBaskets = new Map();
  let changedPositions = 0;
  for (const { strategy, holding_month, left, right } of positions.values()) {
    if (left != null && right != null && Math.abs(left - right) <= 1e-12)
      continue;
    changedPositions++;
    const key = JSON.stringify([holding_month, strategy]);
    const basket = changedBaskets.get(key) || {
      strategy,
      holding_month,
      changed_positions: 0,
    };
    basket.changed_positions++;
    changedBaskets.set(key, basket);
  }
  const byMonth = [...changedBaskets.values()].sort((left, right) => {
    if (left.holding_month !== right.holding_month)
      return left.holding_month < right.holding_month ? -1 : 1;
    return left.strategy < right.strategy ? -1 : 1;
  });
  return {
    compared_positions: positions.size,
    changed_positions: changedPositions,
    changed_baskets: byMonth.length,
    by_month: byMonth,
    scope:
      "Common strategies; selected months; titles and target weights only. Not a model replay or leakage test.",
  };
}

/** Match the archived version endpoint around the browser's common KPI engine. */
export function compareOfflineVersions(left, right, query, analyze) {
  const { start, end, source = "history", sleeves, frontier } = query;
  if (
    !["history", "monthly_reference"].includes(source) ||
    sleeves?.length ||
    frontier
  )
    throw new Error(
      "Version comparison only accepts the historical daily/monthly observations.",
    );
  const leftView = analyze(left, query);
  const rightView = analyze(right, query);
  for (const key of ["anchor_date", "start_date", "end_date", "frequency"]) {
    if (leftView[key] !== rightView[key])
      throw new Error(
        "Versions do not share the same effective calendar: " + key,
      );
  }
  const common = new Set(
    left.strategy_order.filter((name) => Object.hasOwn(rightView.series, name)),
  );
  const leftContracts = left.contracts || {};
  const rightContracts = right.contracts || {};
  const contractKeys = new Set([
    ...Object.keys(leftContracts),
    ...Object.keys(rightContracts),
  ]);
  return {
    requested_start: start,
    requested_end: end,
    anchor_date: leftView.anchor_date,
    start_date: leftView.start_date,
    end_date: leftView.end_date,
    frequency: leftView.frequency,
    metrics: [...common].map((strategy) => ({
      strategy,
      left: leftView.series[strategy].metrics,
      right: rightView.series[strategy].metrics,
    })),
    left_only_strategies: left.strategy_order.filter(
      (name) => !common.has(name),
    ),
    right_only_strategies: right.strategy_order.filter(
      (name) => !common.has(name),
    ),
    changed_contract_fields: [...contractKeys]
      .filter(
        (key) =>
          key !== "report_task" &&
          !equalContractValue(leftContracts[key], rightContracts[key]),
      )
      .sort(),
    snapshot_changed:
      left.lineage.composition_id !== right.lineage.composition_id,
    code_changed:
      (left.lineage.replay_git_commit ?? null) !==
      (right.lineage.replay_git_commit ?? null),
    holdings: holdingCounts(left, right, start, end),
    warning:
      "Comparaison descriptive de runs archivés, pas un nouveau replay ni une preuve " +
      "d'absence de fuite. Les données, le code et les politiques peuvent différer ; aucun écart " +
      "n'est attribué automatiquement aux seules données.",
  };
}
