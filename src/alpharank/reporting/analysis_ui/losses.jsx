import React, { useState } from "react";
import { BENCHMARK, colorFor, dateLabel, format, shortName } from "./format.js";
import { EstimateTag } from "./tables.jsx";

const horizons = [
  ["Mois civil", "worst_month"],
  ["Année civile", "worst_year"],
  ["12 mois glissants", "worst_12m"],
];

function periodLabel(period, field) {
  if (!period) return "—";
  if (field === "worst_year") return period.start_date.slice(0, 4);
  const month = (day) => dateLabel(day, { day: undefined });
  return field === "worst_month"
    ? month(period.start_date)
    : `${month(period.start_date)} – ${month(period.end_date)}`;
}

function Episode({ title, episode, maximum }) {
  return (
    <tr>
      <th scope="row">{title}</th>
      {episode ? (
        <>
          <td>
            <strong>{format(episode.depth, "pct")}</strong>
          </td>
          <td>{dateLabel(episode.peak_date)}</td>
          <td>{dateLabel(episode.trough_date)}</td>
          <td>
            {episode.recovery_date
              ? dateLabel(episode.recovery_date)
              : "En cours"}
            {episode.recovery_days != null && (
              <small>
                {format(episode.recovery_days, "int")} j après le creux
              </small>
            )}
          </td>
          <td>{format(episode.duration_days, "int")} j</td>
        </>
      ) : (
        <td colSpan="5">{maximum === 0 ? "Aucune baisse" : "Indisponible"}</td>
      )}
    </tr>
  );
}

function Drawdowns({ series, benchmark, isBenchmark, monthly }) {
  const [longest, setLongest] = useState(false);
  const prefix = longest ? "longest_" : "";
  const risk = series.loss_risk;
  return (
    <>
      <div className="loss-heading">
        <h3>Du sommet à la récupération</h3>
        <div
          className="inline-tabs"
          role="group"
          aria-label="Épisodes de baisse"
        >
          {[false, true].map((value) => (
            <button
              type="button"
              className={longest === value ? "active" : ""}
              aria-pressed={longest === value}
              onClick={() => setLongest(value)}
              key={String(value)}
            >
              {value ? "Plus longue durée" : "Plus forte baisse"}
            </button>
          ))}
        </div>
      </div>
      <div className="table-scroll">
        <table id="loss-drawdowns" aria-label="Épisodes de drawdown">
          <thead>
            <tr>
              <th>Mesure</th>
              <th>Baisse</th>
              <th>Sommet</th>
              <th>Creux</th>
              <th>Retour au sommet</th>
              <th>Durée totale</th>
            </tr>
          </thead>
          <tbody>
            {!isBenchmark && (
              <Episode
                title="Capital"
                episode={risk[prefix + "drawdown"]}
                maximum={series.metrics.max_drawdown}
              />
            )}
            <Episode
              title="SPY"
              episode={benchmark.loss_risk?.[prefix + "drawdown"]}
              maximum={benchmark.metrics.max_drawdown}
            />
            {!isBenchmark && (
              <Episode
                title="Capital / SPY"
                episode={risk[prefix + "relative_drawdown"]}
                maximum={risk.max_relative_drawdown}
              />
            )}
          </tbody>
        </table>
      </div>
      <p className="fine-print">
        La durée court du sommet à sa récupération ou à la fin de la fenêtre, en
        jours calendaires.
        {!isBenchmark &&
          " Le ratio capital / SPY baisse quand le portefeuille perd du terrain face au SPY."}
        {monthly &&
          " Les clôtures mensuelles peuvent masquer un creux en cours de mois."}
      </p>
    </>
  );
}

function LossPeriods({ series, isBenchmark }) {
  const risk = series.loss_risk;
  const gaps = [
    [risk.unavailable_months, "mois"],
    [series.metrics.unavailable_years, "année", "années"],
    [risk.unavailable_12m, "fenêtre de 12 mois", "fenêtres de 12 mois"],
  ].filter(([count]) => count > 0);
  return (
    <>
      <h3>Les pires périodes complètes</h3>
      <p className="fine-print">
        {isBenchmark
          ? "Rendements du SPY."
          : "Le pire rendement et le pire écart peuvent tomber à des dates différentes. Chaque ligne compare les mêmes dates."}{" "}
        Les périodes partielles sont exclues.
      </p>
      <div className="table-scroll">
        <table id="loss-periods" aria-label="Minima calendaires et glissants">
          <thead>
            <tr>
              <th>Horizon</th>
              {!isBenchmark && <th>Minimum</th>}
              <th>Période</th>
              {!isBenchmark && <th>Portefeuille</th>}
              <th>SPY</th>
              {!isBenchmark && <th>Écart</th>}
            </tr>
          </thead>
          <tbody>
            {horizons.map(([label, field]) =>
              (isBenchmark ? [false] : [false, true]).map((relative) => {
                const key = relative ? field + "_excess" : field;
                const period = risk[key];
                return (
                  <tr key={key}>
                    {!relative && (
                      <th scope="row" rowSpan={isBenchmark ? 1 : 2}>
                        {label}
                      </th>
                    )}
                    {!isBenchmark && (
                      <td>{relative ? "Écart" : "Rendement"}</td>
                    )}
                    <td>{periodLabel(period, field)}</td>
                    {!isBenchmark && (
                      <td className={!relative ? "loss-min" : ""}>
                        {format(period?.return, "pct")}
                      </td>
                    )}
                    <td>{format(period?.benchmark_return, "pct")}</td>
                    {!isBenchmark && (
                      <td className={relative ? "loss-min" : ""}>
                        {format(period?.excess_return, "points")}
                      </td>
                    )}
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
      {gaps.length > 0 && (
        <p className="fine-print" role="status">
          Données insuffisantes pour{" "}
          {gaps
            .map(
              ([count, label, plural]) =>
                `${format(count, "int")} ${count > 1 && plural ? plural : label}`,
            )
            .join(", ")}
          . Les minima concernés restent indisponibles.
        </p>
      )}
      <p className="fine-print">
        Un tiret indique une mesure indisponible ou une fenêtre trop courte.
      </p>
    </>
  );
}

function DownMonths({ down, isBenchmark }) {
  return (
    <section className="loss-down">
      <h3>Quand le SPY baisse</h3>
      {down?.count > 0 ? (
        <p>
          Sur {format(down.count, "int")} mois de baisse, le SPY a perdu en
          moyenne <strong>{format(down.mean_benchmark_return, "pct")}</strong>{" "}
          par mois.
          {!isBenchmark && (
            <>
              {" "}
              Le portefeuille a réalisé{" "}
              <strong>{format(down.mean_return, "pct")}</strong>, soit un écart
              moyen de{" "}
              <strong>{format(down.mean_excess_return, "points")}</strong>.
            </>
          )}
        </p>
      ) : (
        <p>
          {down?.count === 0
            ? "Aucun mois de baisse parmi les mois complets."
            : "Indisponible sur cette fenêtre."}
        </p>
      )}
    </section>
  );
}

export function LossReview({ data, names }) {
  const [choice, setChoice] = useState(null);
  const available = names.filter((name) => data.series[name]);
  const name = available.includes(choice) ? choice : available[0];
  const series = data.series[name];
  const benchmark = data.series[BENCHMARK];
  if (!series?.loss_risk || !benchmark) return null;
  const risk = series.loss_risk;
  const isBenchmark = name === BENCHMARK;
  const monthly = data.frequency === "monthly";
  return (
    <section className="loss-risk" id="loss-risk" aria-labelledby="loss-title">
      <div className="loss-heading">
        <h2 id="loss-title">Bilan des pertes face au SPY</h2>
        <div className="loss-select">
          <i className="series-dot" style={{ background: colorFor(name) }} />
          <select
            id="loss-strategy"
            aria-label="Série du bilan des pertes"
            value={name}
            onChange={(event) => setChoice(event.target.value)}
          >
            {available.map((key) => (
              <option key={key} value={key}>
                {shortName(key)}
              </option>
            ))}
          </select>
          <EstimateTag data={data} name={name} />
        </div>
      </div>
      {!isBenchmark && (
        <dl className="loss-summary">
          <div>
            <dt>Écart de CAGR au SPY</dt>
            <dd>{format(series.metrics.annualized_excess_return, "points")}</dd>
            <dd>
              Par an,{" "}
              {data.source === "recent"
                ? "brut de frais"
                : "net des frais simulés"}
            </dd>
          </div>
          <div>
            <dt>Écart des drawdowns maximaux</dt>
            <dd>{format(risk.max_drawdown_gap, "points")}</dd>
            <dd>Un écart négatif indique une baisse plus forte.</dd>
          </div>
          <div>
            <dt>Corrélation au SPY</dt>
            <dd>{format(series.metrics.correlation)}</dd>
            <dd>
              Rendements {monthly ? "mensuels" : "journaliers"} synchronisés
            </dd>
          </div>
        </dl>
      )}
      <Drawdowns
        series={series}
        benchmark={benchmark}
        isBenchmark={isBenchmark}
        monthly={monthly}
      />
      <LossPeriods series={series} isBenchmark={isBenchmark} />
      <DownMonths down={risk.down_months} isBenchmark={isBenchmark} />
    </section>
  );
}
