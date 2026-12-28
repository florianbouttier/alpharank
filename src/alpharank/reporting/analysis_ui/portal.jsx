import React, { useEffect, useMemo, useState } from "react";
import { format, dateLabel, downloadCsv, METRICS } from "./format.js";
import { PurchaseReview } from "./purchase.jsx";
import { movements, timeline, compositionRows, isIndex } from "./portal.js";

const tabs = {
  alpharank: "Portefeuille",
  evolution: "Évolution",
  backtest: "Backtest",
  "avant-achat": "Avant achat",
  documents: "Documents",
};
const pct = (v) => format(v, "pct");
const monthLabel = (month) =>
  dateLabel(month + "-01", { day: undefined, month: "long" });
function Csv({ rows, name, children = "Exporter en CSV" }) {
  return (
    <button
      className="pt-link"
      onClick={() => downloadCsv(rows, `alpharank-${name}.csv`)}
    >
      {children} ↓
    </button>
  );
}
function External({ to, children, primary = false }) {
  return (
    <a
      className={primary ? "pt-action" : "pt-link"}
      target="_blank"
      rel="noreferrer"
      href={to}
    >
      {children} ↗
    </a>
  );
}

function Curve({ history: { curve }, compact = false }) {
  const [hover, setHover] = useState(null);
  const step = hover ?? curve.length - 1,
    point = curve[step];
  const { lines, ceiling } = useMemo(() => {
    const ceiling =
      Math.ceil(Math.max(...curve.map((p) => Math.max(p.wealth, p.spy))) / 4) *
      4;
    const series = (key) =>
      curve
        .map(
          (p, i) =>
            `${((i / (curve.length - 1)) * 800).toFixed(2)},${(220 - (215 * p[key]) / ceiling).toFixed(2)}`,
        )
        .join(" ");
    return { ceiling, lines: { wealth: series("wealth"), spy: series("spy") } };
  }, [curve]);
  const x = (step / (curve.length - 1)) * 800;
  return (
    <section className={"pt-box pt-curve" + (compact ? " pt-small" : "")}>
      <div className="pt-line">
        <h2>Valeur de 1 € investi</h2>
        {compact ? (
          <a href="#backtest">Backtest ↗</a>
        ) : (
          <span>EUR · Dividendes réinvestis</span>
        )}
      </div>
      <div className="pt-legend">
        <span>
          Portefeuille <b>{format(point.wealth)} €</b>
        </span>
        <span>
          SPY <b>{format(point.spy)} €</b>
        </span>
        <small>
          {dateLabel(point.date)}
          {point.estimated ? " · estimé" : ""}
        </small>
      </div>
      <div className="pt-plot">
        {[4, 3, 2, 1, 0].map((i) => (
          <span style={{ top: (220 - (215 * i) / 4) / 2.2 + "%" }} key={i}>
            {(ceiling * i) / 4}
          </span>
        ))}
        <svg
          viewBox="0 0 800 220"
          preserveAspectRatio="none"
          role="img"
          aria-label="Évolution du portefeuille en euros et de SPY, base un"
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            setHover(
              Math.round(
                Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) *
                  (curve.length - 1),
              ),
            );
          }}
          onPointerLeave={() => setHover(null)}
        >
          <polygon
            points={`0,220 ${lines.wealth} 800,220`}
            fill="var(--pt-teal)"
            opacity=".07"
          />
          {["spy", "wealth"].map((k) => (
            <polyline
              key={k}
              vectorEffect="non-scaling-stroke"
              strokeWidth={compact ? 1.5 : 2}
              stroke={k === "spy" ? "var(--pt-gold)" : "var(--pt-teal)"}
              fill="none"
              points={lines[k]}
            />
          ))}
          {hover !== null && (
            <line
              x1={x}
              x2={x}
              y1="0"
              y2="220"
              stroke="var(--muted)"
              strokeDasharray="4 4"
            />
          )}
        </svg>
      </div>
      <div className="pt-axis">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <span key={f}>
            {curve[Math.round(f * (curve.length - 1))].date.slice(0, 4)}
          </span>
        ))}
      </div>
      <p>
        Simulation du {dateLabel(curve[0].date)} au{" "}
        {dateLabel(curve.at(-1).date)} · {curve.length.toLocaleString("fr-FR")}{" "}
        clôtures.
      </p>
    </section>
  );
}

function Allocation({ current, prior, compare }) {
  const { added, retained, exits } = movements(current, prior);
  const funds = current.positions.filter(isIndex);
  return (
    <section className="pt-box pt-allocation">
      <div className="pt-line">
        <h2>Répartition cible</h2>
        <span>
          {current.positions.length - funds.length} actions · {funds.length} ETF
        </span>
      </div>
      <div className="pt-stack" aria-hidden="true">
        <i />
        <i />
        <i />
        <i />
      </div>
      <div className="pt-sleeves">
        {[
          ["S&P 500", "40 %"],
          ["Europe", "20 %"],
          ["Legacy Frequency", "20 %"],
          ["Boosting H6 · Top 10", "20 %"],
        ].map(([label, weight], i) => (
          <div key={label}>
            <i />
            {label}
            <b>{weight}</b>
          </div>
        ))}
      </div>
      <div className="pt-changes">
        <strong>{added.length}</strong> entrées <strong>{retained}</strong>{" "}
        maintiens <strong>{exits.length}</strong> sorties
      </div>
      <a href="#evolution" onClick={compare}>
        Comparer les actions à {monthLabel(prior.month)} →
      </a>
    </section>
  );
}

function Positions({ current, prior, review, compare = false }) {
  const { before, added, exits } = movements(current, prior);
  const facts = new Map(review?.rows.map((r) => [r.ticker, r]));
  return (
    <section className="pt-box pt-table">
      <div className="pt-line">
        <h2>
          {compare ? "Composition" : "Titres proposés"} ·{" "}
          {monthLabel(current.month)}
        </h2>
        <Csv rows={compositionRows([current])} name={current.month} />
      </div>
      <div className="pt-scroll">
        <table>
          <thead>
            <tr>
              <th>Titre</th>
              {review && <th>Secteur</th>}
              <th>Sélection</th>
              {compare && <th>Poids précédent</th>}
              <th>Poids cible</th>
            </tr>
          </thead>
          <tbody>
            {current.positions.map((r) => {
              const f = facts.get(r.ticker);
              const previous = isIndex(r)
                ? prior?.positions.find((item) => item.source === r.source)
                    ?.weight
                : before.get(r.ticker);
              return (
                <tr key={r.ticker}>
                  <td>
                    <b>{r.ticker}</b>
                    {added.includes(r.ticker) && <small>Entrée</small>}
                    {f && <span>{f.title}</span>}
                  </td>
                  {review && <td>{f?.sector}</td>}
                  <td>
                    {r.source}
                    {f && !!f.rank && <span>Rang {f.rank}</span>}
                    {f && !!f.votes && (
                      <span>
                        {f.votes} vote{f.votes > 1 ? "s" : ""}
                      </span>
                    )}
                  </td>
                  {compare && <td>{pct(previous)}</td>}
                  <td>
                    <div className="pt-weight">
                      <i style={{ width: `${r.weight * 200}px` }} />
                      {pct(r.weight)}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {compare && prior && (
        <p>
          <b>Sorties depuis {monthLabel(prior.month)} · </b>
          {exits.map((key) => `${key} (${pct(before.get(key))})`).join(" · ") ||
            "Aucune"}
        </p>
      )}
      <p>
        {review
          ? "Poids théoriques avant arrondis. Les ETF proposés sont CSPX et IMEU. Le backtest utilise SPY et VGK."
          : "Poids au début du mois de détention, avant variation des cours."}{" "}
        Les mouvements concernent uniquement les actions.
      </p>
    </section>
  );
}

function Overview({ portal, months, compare, seeOpen }) {
  const current = months.at(-1),
    prior = months.at(-2);
  return (
    <>
      <div className="pt-heading">
        <div>
          <div className="pt-eyebrow">
            Recherche · Fin de mois simulée au {dateLabel(current.signal)}
          </div>
          <h1>Dernier portefeuille</h1>
          <p>
            Cible de {monthLabel(current.month)} · Simulation anticipée, sans
            rendement réalisé.
          </p>
        </div>
        <a className="pt-action" href="#avant-achat">
          Simuler mes achats →
        </a>
      </div>
      <div className="pt-pair">
        <Allocation current={current} prior={prior} compare={compare} />
        <Curve history={portal.history} compact />
      </div>
      {portal.provisional && (
        <div className="pt-line pt-open">
          <span>
            <b>Panier de {monthLabel(prior.month)}</b> · Provisoire au{" "}
            {dateLabel(portal.provisional.as_of)} en EUR · Portefeuille{" "}
            <b>{pct(portal.provisional.portfolio)}</b> · SPY{" "}
            <b>{pct(portal.provisional.spy)}</b>
          </span>
          <a href="#evolution" onClick={seeOpen}>
            Voir le mois en cours →
          </a>
        </div>
      )}
      <Positions current={current} prior={prior} review={portal.review} />
      <div className="pt-line">
        <a href="#avant-achat">
          Consulter les PER, les chiffres d’affaires et les performances
          récentes →
        </a>
        <a href="#documents">Tous les documents →</a>
      </div>
    </>
  );
}

function Evolution({ months, review, index, setIndex, provisional }) {
  const current = months[index],
    prior = months[index - 1],
    latest = index === months.length - 1,
    mark = current.month === provisional?.month ? provisional : null;
  return (
    <>
      <div className="pt-heading">
        <div>
          <div className="pt-eyebrow">Portefeuille théorique · EUR</div>
          <h1>Évolution mensuelle</h1>
          <p>
            Choisissez un mois de détention pour retrouver la sélection et les
            mouvements.
          </p>
        </div>
        <div className="pt-picker">
          <button
            aria-label="Mois précédent"
            disabled={!index}
            onClick={() => setIndex(index - 1)}
          >
            ←
          </button>
          <select
            aria-label="Mois de détention"
            value={index}
            onChange={(e) => setIndex(Number(e.target.value))}
          >
            {months
              .map((m, i) => (
                <option value={i} key={m.month}>
                  {monthLabel(m.month)}
                  {m.close ? "" : " · " + m.status}
                </option>
              ))
              .reverse()}
          </select>
          <button
            aria-label="Mois suivant"
            disabled={latest}
            onClick={() => setIndex(index + 1)}
          >
            →
          </button>
        </div>
      </div>
      <div className="pt-box pt-strip">
        <div>
          {mark ? "Provisoire" : current.status}
          <b>{monthLabel(current.month)}</b>
        </div>
        <div>
          Décision<b>{dateLabel(current.signal)}</b>
        </div>
        <div>
          {mark ? "Point au" : "Clôture"}
          {current.estimated ? " estimée" : ""}
          <b>
            {mark
              ? dateLabel(mark.as_of)
              : current.close
                ? dateLabel(current.close)
                : "En attente"}
          </b>
        </div>
        <div>
          Portefeuille<b>{pct(mark ? mark.portfolio : current.return)}</b>
        </div>
        <div>
          SPY<b>{pct(mark ? mark.spy : current.spy_return)}</b>
        </div>
      </div>
      {!current.close && (
        <p>
          {latest
            ? "Fin de mois anticipée. La sélection officielle peut encore évoluer."
            : mark
              ? "Rendements provisoires depuis la décision, avant la fin du mois."
              : "Le dernier mois formé ne dispose pas encore d’une performance complète dans ce replay."}{" "}
          Ce panier est exclu des résultats du backtest.{" "}
          <button
            className="pt-link"
            onClick={() => setIndex(months.findLastIndex((m) => m.close))}
          >
            Dernier mois clôturé →
          </button>
        </p>
      )}
      <Positions
        current={current}
        prior={prior}
        review={latest ? review : null}
        compare
      />
    </>
  );
}

function Backtest({ portal: { history, report } }) {
  const { metrics, curve, annual, months } = history;
  const keys = [
    "total_return",
    "cagr",
    "annualized_volatility",
    "max_drawdown",
    "sharpe",
    "worst_year_return",
    "annualized_turnover",
  ];
  return (
    <>
      <div className="pt-heading">
        <div>
          <div className="pt-eyebrow">
            Recherche · {months.filter((m) => m.close).length} mois clôturés
          </div>
          <h1>Backtest du 40/40/20</h1>
          <p>
            Portefeuille d’origine et S&P 500 dividendes réinvestis (SPY), en
            euros.
          </p>
        </div>
        <External primary to={report.file}>
          Rapport complet · HTML
        </External>
      </div>
      <Curve history={history} />
      <div className="pt-pair pt-equal">
        <section className="pt-box pt-table">
          <div className="pt-line">
            <h2>Rendement et risque</h2>
          </div>
          <div className="pt-scroll">
            <table>
              <thead>
                <tr>
                  <th>Indicateur</th>
                  <th>Portefeuille</th>
                  <th>SPY</th>
                </tr>
              </thead>
              <tbody>
                {keys.map((key) => (
                  <tr key={key}>
                    <td title={METRICS[key]?.[2]}>
                      {METRICS[key]?.[0] ?? key}
                    </td>
                    {["portfolio", "spy"].map((k) => (
                      <td key={k}>
                        {format(
                          metrics[k][key],
                          key === "sharpe" ? "num" : "pct",
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            La perte maximale mesure le recul depuis le précédent sommet du
            capital. Le Sharpe du moteur rapporte le rendement annualisé au-delà
            de 2 % à la volatilité. La performance passée ne garantit aucun
            rendement futur.
          </p>
        </section>
        <section className="pt-box pt-notes">
          <h2>Comment lire ce test</h2>
          <p>
            <b>Décision mensuelle.</b> 20 % Legacy Frequency, pondéré par les
            votes, et 20 % Boosting H6, les dix premiers à parts égales. Les
            poids des actions communes s’additionnent.
          </p>
          <p>
            <b>Indices.</b> 40 % SPY et 20 % VGK complètent le portefeuille. Les
            ETF européens proposés pour l’achat ont des frais et des indices qui
            peuvent différer.
          </p>
          <p>
            <b>Valorisation.</b> Les frais simulés sont de {history.cost_bps}{" "}
            points de base par unité de rotation des deux stratégies, après
            dérive des poids. Les transferts entre poches, ordres sur ETF, frais
            de change et impôts sont exclus. Les conversions utilisent les taux
            de la BCE disponibles à la date du calcul. {history.estimated_count}{" "}
            clôtures utilisent au moins un dernier cours connu. Les années de
            début et de fin sont partielles.
          </p>
          <p>
            <b>Limites.</b> Replay de recherche au calendrier Legacy, non validé
            pour la production. Le rapport complet détaille les stratégies
            sources et leurs versions. Cette page présente le mix simulé
            séparément.
          </p>
          <External to={report.file + "#methodes"}>
            Méthodes des stratégies
          </External>
        </section>
      </div>
      <section className="pt-box pt-table">
        <div className="pt-line">
          <h2>Performances par année</h2>
          <Csv rows={annual} name="annees" />
        </div>
        <table>
          <thead>
            <tr>
              <th>Année</th>
              <th>Portefeuille</th>
              <th>SPY</th>
            </tr>
          </thead>
          <tbody>
            {annual
              .slice()
              .reverse()
              .map((r) => (
                <tr key={r.year}>
                  <td>{r.year}</td>
                  <td>{pct(r.portfolio)}</td>
                  <td>{pct(r.spy)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </section>
    </>
  );
}

const archiveLinks = [
  ["Centre de recherche", "alpharank_research_center.html"],
  ["Étude méthodologique", "methodology_v2_study.html"],
  ["Comparaison des stratégies", "strategy_comparison.html"],
  ["Attribution Legacy", "legacy-attribution/index.html"],
  ["Ancien rapport de performance", "backtest_performance_report.html"],
];

function Documents({ portal, months }) {
  const { report, history, signal, proofs } = portal;
  const sections = [
    ["analyse", "Analyse interactive"],
    ["portefeuilles", "Portefeuilles des stratégies"],
    ["methodes", "Méthodes et définitions"],
    ["sources", "Données et couverture"],
    ["versions", "Comparer les versions"],
  ];
  return (
    <>
      <div className="pt-heading">
        <div>
          <div className="pt-eyebrow">
            Bibliothèque · {dateLabel(signal.signal)}
          </div>
          <h1>Documents et données</h1>
          <p>
            Les fichiers du portefeuille, les preuves du calcul et les rapports
            archivés.
          </p>
        </div>
        <External primary to={report.file}>
          Ouvrir le rapport complet
        </External>
      </div>
      <div className="pt-pair pt-equal">
        <section className="pt-box pt-files">
          <h2>Portefeuille 40/40/20</h2>
          <Csv rows={compositionRows(months.slice(-1))} name={signal.month}>
            Cible de {monthLabel(signal.month)} · CSV
          </Csv>
          <Csv rows={compositionRows(months)} name="positions">
            Toutes les compositions · CSV
          </Csv>
          <Csv
            rows={months.map(({ positions, task, ...row }) => row)}
            name="mois"
          >
            Rendements mensuels et statuts · CSV
          </Csv>
          <Csv rows={history.curve} name="capital">
            Capital journalier et estimations · CSV
          </Csv>
          <Csv rows={history.annual} name="annees">
            Performances annuelles · CSV
          </Csv>
          <Csv
            rows={Object.entries(history.metrics).map(([series, metrics]) => ({
              series,
              ...metrics,
            }))}
            name="indicateurs"
          >
            Indicateurs du moteur · CSV
          </Csv>
          {portal.provisional && (
            <Csv rows={[portal.provisional]} name="provisoire">
              Suivi provisoire du mois en cours · CSV
            </Csv>
          )}
        </section>
        <section className="pt-box pt-files">
          <h2>Rapport complet des stratégies</h2>
          {sections.map(([key, label]) => (
            <External key={key} to={report.file + "#" + key}>
              {label}
            </External>
          ))}
          <a download href={report.file}>
            Télécharger le rapport hors ligne · HTML ↓
          </a>
        </section>
      </div>
      <section className="pt-box pt-table">
        <div className="pt-line">
          <h2>Données de calcul</h2>
          <a download href={portal.data.file}>
            Télécharger les {portal.data.entries.length} CSV et leurs empreintes
            · ZIP ↓
          </a>
        </div>
        <p>
          La sélection anticipée, les poids et les variantes testées, les
          risques mensuels, l’attribution en dollars, les cours estimés et les
          contrôles de rapprochement sont classés dans quatre dossiers. Les
          fichiers de sélection portent sur la poche active avant ajout des ETF.
        </p>
      </section>
      <section className="pt-box pt-table">
        <div className="pt-line">
          <h2>{report.versions.length} versions du backtest</h2>
          <Csv
            rows={report.versions.map(
              ({
                id,
                replay_at_utc,
                price_as_of_date,
                composition_id,
                economic_sha256,
              }) => ({
                id,
                replay_at_utc,
                price_as_of_date,
                composition_id,
                economic_sha256,
              }),
            )}
            name="versions"
          />
        </div>
        <div className="pt-scroll">
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Calcul</th>
                <th>Derniers prix</th>
                <th>Séries</th>
                <th>Période</th>
              </tr>
            </thead>
            <tbody>
              {report.versions.map((v) => (
                <tr key={v.id}>
                  <td>
                    <code title={v.id}>{v.id.slice(3, 11)}</code>
                    {v.id === report.default && <small>Référence</small>}
                  </td>
                  <td>{dateLabel(v.replay_at_utc)}</td>
                  <td>{dateLabel(v.price_as_of_date)}</td>
                  <td>{v.strategies.length}</td>
                  <td>
                    {dateLabel(v.start_date)} – {dateLabel(v.end_date)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Ouvrez « Comparer les versions » pour retrouver ces calculs dans le
          rapport autonome.
        </p>
      </section>
      <div className="pt-pair pt-equal">
        <section className="pt-box pt-files">
          <h2>Archives du site</h2>
          {archiveLinks.map(([label, path]) => (
            <External
              key={path}
              to={
                location.protocol === "file:"
                  ? "https://alpharank.net/research/" + path
                  : path
              }
            >
              {label}
            </External>
          ))}
        </section>
        <section className="pt-box pt-notes">
          <h2>Traçabilité</h2>
          <p>
            {history.task} · Historique en euros
            <br />
            {signal.task} · Décision anticipée
          </p>
          {Object.entries({
            Composition: history.composition_id,
            "Rapport original": report.source_sha256,
            "Rapport public": report.sha256,
            "Données de calcul": portal.data.sha256,
            ...(portal.provisional
              ? { "Suivi provisoire": portal.provisional.sha256 }
              : {}),
            ...proofs,
          }).map(([label, text]) => (
            <details key={label}>
              <summary>{label} · SHA-256</summary>
              <code>{text}</code>
            </details>
          ))}
        </section>
      </div>
    </>
  );
}

function currentTab() {
  const key = location.hash.slice(1);
  return Object.hasOwn(tabs, key) ? key : "alpharank";
}
export function PortfolioHome({ portal }) {
  const [active, setActive] = useState(currentTab);
  const months = useMemo(() => timeline(portal), [portal]);
  const [index, setIndex] = useState(months.length - 1);
  const [loaded, setLoaded] = useState(active === "avant-achat");
  useEffect(() => {
    function navigate() {
      const key = currentTab();
      setActive(key);
      if (key === "avant-achat") setLoaded(true);
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);
  useEffect(() => {
    document.title = `AlphaRank · ${tabs[active]}`;
  }, [active]);
  return (
    <div className="portal">
      <header className="pt-head">
        <div className="pt-bar">
          <a className="pt-brand" href="#alpharank">
            <svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">
              <rect width="30" height="30" rx="7" fill="#10374b" />
              <path d="M6 22L14 7H17L24 22H20L15.5 13L11 22Z" fill="white" />
              <path d="M13 22L15.5 17L18 22Z" fill="#52daba" />
            </svg>
            AlphaRank
          </a>
          <nav aria-label="Recherche">
            {Object.entries(tabs).map(([key, title]) => (
              <a
                aria-current={active === key ? "page" : undefined}
                href={"#" + key}
                key={key}
              >
                {title}
              </a>
            ))}
          </nav>
          {location.protocol !== "file:" && (
            <a className="pt-account" href="/#portfolio" target="_top">
              Suivi du compte ↗
            </a>
          )}
        </div>
      </header>
      {active !== "avant-achat" && (
        <main className="pt-main">
          {active === "alpharank" && (
            <Overview
              portal={portal}
              months={months}
              compare={() => setIndex(months.length - 1)}
              seeOpen={() => setIndex(months.length - 2)}
            />
          )}
          {active === "evolution" && (
            <Evolution
              months={months}
              review={portal.review}
              provisional={portal.provisional}
              index={index}
              setIndex={setIndex}
            />
          )}
          {active === "backtest" && <Backtest portal={portal} />}
          {active === "documents" && (
            <Documents portal={portal} months={months} />
          )}
          <footer>
            AlphaRank · Recherche quantitative · Aucun ordre transmis
          </footer>
        </main>
      )}
      {loaded && (
        <div hidden={active !== "avant-achat"}>
          <PurchaseReview review={portal.review} />
        </div>
      )}
    </div>
  );
}
