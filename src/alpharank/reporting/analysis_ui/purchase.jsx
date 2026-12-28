import React, { useState, useMemo, Fragment } from "react";
import {
  projectPurchase,
  describeMarkets,
  priceChart,
} from "../../portfolio/daily/browser_purchase.mjs";
import { format, downloadCsv } from "./format.js";

const pct = (v) => format(v, "pct");
const n = (v, d = 1) =>
  Number.isFinite(v)
    ? v.toLocaleString("fr-FR", { maximumFractionDigits: d })
    : "—";
const euros = (v) => format(v) + " €";
const ratio = (v) => (v == null ? "n.s." : n(v) + "×");
const day = (d) => d.split("-").reverse().join("/");
const sign = (v) => (v > 0 ? "gain" : v < 0 ? "loss" : "");
const price = (r) => n(r.close, 3) + (r.ccy === "USD" ? " $" : " €");
const million = (v) => n(v / 1e6, 2) + " M$";
function source(r) {
  if (!r.weight) return "Conserver";
  if (r.fund) return r.fund.label;
  if (r.votes && r.rank) return "Les deux";
  return r.votes ? "Legacy" : "Boosting";
}
function exportRows(rows) {
  downloadCsv(
    rows.map((r) => ({
      Titre: r.ticker,
      ISIN: r.isin,
      Source: source(r),
      Devise: r.ccy,
      Clôture: r.close,
      Quantité_conservée: r.weight ? 0 : r.units,
      Quantité_simulée_à_acheter: r.weight ? r.units : 0,
      Montant_EUR: r.eur.toFixed(2),
      Poids_direct: pct(r.part),
      Poids_avec_ETF: pct(r.exposure),
      Secteur: r.sector,
      PER: ratio(r.pe),
      Croissance_CA: pct(r.growth),
      "1_mois": pct(r.month),
      "3_mois": pct(r.quarter),
      "1_an": pct(r.year),
    })),
    "simulation_avant_achat.csv",
  );
}

function Amount({ label, value, onInput }) {
  return (
    <label>
      {label}
      <input
        type="number"
        step="any"
        min="0"
        value={Number.isFinite(value) ? value : ""}
        onChange={(e) => onInput(e.target.valueAsNumber)}
      />
    </label>
  );
}

function Settings({ market, setup, update, reset, scenario }) {
  const [error, setError] = useState("");
  const file = React.useRef(null);
  async function load(e) {
    const selected = e.target.files[0];
    if (!selected) return;
    e.target.value = "";
    try {
      if (selected.size > 4096) throw Error();
      const { budget, reserve, fx, locked, asOf } = JSON.parse(
        await selected.text(),
      );
      if (!/^\d{4}-\d{2}-\d{2}$/.test(asOf)) throw Error();
      projectPurchase(market.rows, { budget, reserve, fx, locked });
      update({ budget, reserve, fx, locked, asOf }, true);
      setError("");
    } catch {
      setError("Fichier incompatible. Le scénario affiché reste inchangé.");
    }
  }
  return (
    <div className="buy-settings">
      <div className="buy-form">
        <Amount
          label="Cash à répartir (€)"
          value={setup.budget}
          onInput={(budget) => update({ ...setup, budget })}
        />
        <Amount
          label="Réserve (€)"
          value={setup.reserve}
          onInput={(reserve) => update({ ...setup, reserve })}
        />
        <Amount
          label="USD pour 1 €"
          value={setup.fx}
          onInput={(fx) => update({ ...setup, fx })}
        />
        {market.rows
          .filter((r) => !r.weight)
          .map((r) => (
            <Amount
              key={r.ticker}
              label={r.ticker + " à garder"}
              value={setup.locked[r.ticker]}
              onInput={(v) =>
                update({ ...setup, locked: { ...setup.locked, [r.ticker]: v } })
              }
            />
          ))}
        <input
          type="file"
          ref={file}
          hidden
          accept=".json"
          onChange={load}
          aria-label="Scénario privé"
        />
        <button
          className="secondary-button"
          onClick={() => file.current.click()}
        >
          Charger mes positions
        </button>
        <button
          className="text-action"
          onClick={() => {
            reset();
            setError("");
          }}
        >
          Réinitialiser
        </button>
      </div>
      <p className="buy-note">
        {scenario} · Les quantités à garder sont exclues des achats. Le fichier
        reste dans cet onglet.
      </p>
      {error && (
        <p role="alert" className="loss">
          {error}
        </p>
      )}
    </div>
  );
}

function Composition({ result }) {
  const [all, setAll] = useState(false);
  const locked = result.rows.filter((r) => !r.weight);
  const positions = locked.map((r) => r.title.split(" ·")[0]).join(" et ");
  return (
    <>
      <div className="buy-totals">
        {[
          ["Valeur après achat", euros(result.total)],
          ["Achats simulés", euros(result.spent)],
          ["Titres conservés", euros(result.retained)],
          ["Solde avant frais", euros(result.cash)],
        ].map(([label, value]) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      {result.zero.length > 0 && (
        <p className="loss">
          Budget insuffisant pour toutes les lignes. Quantité nulle pour{" "}
          {result.zero.join(", ")}.
        </p>
      )}
      <div className="buy-distribution">
        <div className="buy-stack" aria-hidden="true">
          {result.groups.map((g, i) => (
            <span
              key={g.label}
              style={{ width: pctWidth(g.part), background: color(i) }}
            />
          ))}
        </div>
        <div className="buy-legend">
          {result.groups.map((g, i) => (
            <span key={g.label}>
              <i style={{ background: color(i) }} />
              {g.label} <b>{pct(g.part)}</b>
            </span>
          ))}
        </div>
      </div>
      <div className="buy-duo">
        <section className="buy-panel">
          <div className="buy-heading">
            <h2>Secteurs</h2>
            <button
              className="text-action"
              onClick={() => setAll(!all)}
              aria-expanded={all}
            >
              {all ? "Réduire" : "Tout afficher"}
            </button>
          </div>
          <p className="buy-note">Poids dans le portefeuille, ETF décomposés</p>
          <div className="buy-sectors">
            {result.sectors
              .slice(0, all ? undefined : 5)
              .map(([label, part]) => (
                <div key={label}>
                  <span>{label}</span>
                  <div>
                    <i style={{ width: pctWidth(part) }} />
                  </div>
                  <b>{pct(part)}</b>
                </div>
              ))}
          </div>
        </section>
        <section className="buy-panel">
          <h2>{positions}</h2>
          <p className="buy-note">
            Exposition directe et indirecte, toutes classes d’actions réunies
          </p>
          <div className="buy-overlap">
            {locked.map((r) => (
              <div key={r.ticker}>
                <span>
                  <b>{r.ticker}</b> · {n(r.units, 4)} titres
                </span>
                <strong>{pct(r.exposure)}</strong>
                <small>
                  {pct(r.part)} en direct + {pct(r.indirectPart)} via ETF
                </small>
              </div>
            ))}
          </div>
          <div className="buy-warning">
            <b>{pct(result.combined)} du total</b> en cumul. Les lignes directes
            représentent {pct(result.direct)}. L’ETF S&P 500 augmente cette
            exposition sans achat direct supplémentaire.
          </div>
        </section>
      </div>
      {(result.losses.length > 0 || result.highMultiples.length > 0) && (
        <div className="buy-duo buy-signals">
          {result.losses.length > 0 && (
            <div>
              <b>{pct(result.lossWeight)} du total</b> en actions directes avec
              un bénéfice par action négatif sur douze mois (
              {result.losses.join(", ")}).
            </div>
          )}
          {result.highMultiples.length > 0 && (
            <div>
              <b>{pct(result.highWeight)} du total</b> en actions directes avec
              un PER estimé supérieur à 100 ({result.highMultiples.join(", ")}).
            </div>
          )}
        </div>
      )}
    </>
  );
}
const color = (i) => "var(--buy-" + i + ")";
const pctWidth = (v) => 100 * v + "%";

function History({ row, benchmark }) {
  const [point, setPoint] = useState(null);
  const { lines, low, high } = priceChart(row, benchmark);
  const end = lines[0].length - 1;
  const x = (i) => (i / end) * 500,
    y = (v) => 8 + (108 * (high - v)) / (high - low || 1);
  const idx = point ?? end;
  return (
    <div className="buy-history">
      <div>
        <b>{day(row.dates[idx])}</b> · {row.ticker} <b>{pct(lines[0][idx])}</b>
        {lines.length > 1 && (
          <>
            {" "}
            · <span>SPY {pct(lines[1][idx])}</span>
          </>
        )}
      </div>
      <svg
        viewBox="0 0 500 124"
        role="img"
        aria-label="Rendement cumulé sur un an en devise de cotation"
        onPointerLeave={() => setPoint(null)}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setPoint(
            Math.max(
              0,
              Math.min(
                end,
                Math.round(((e.clientX - box.x) * end) / box.width),
              ),
            ),
          );
        }}
      >
        <path d={"M0 " + y(0) + "H500"} stroke="var(--line)" strokeWidth="2" />
        {lines.map((l, i) => (
          <polyline
            key={i}
            points={l.map((v, j) => x(j) + "," + y(v)).join(" ")}
            fill="none"
            stroke={i ? "var(--buy-3)" : "var(--buy-0)"}
            strokeWidth={i ? 1.5 : 2}
          />
        ))}
        <path
          d={"M" + x(idx) + " 0V124"}
          stroke="var(--muted)"
          strokeDasharray="3 4"
        />
        <circle cx={x(idx)} cy={y(lines[0][idx])} r="3" fill="var(--buy-0)" />
      </svg>
      <div className="buy-heading">
        <span>{day(row.dates[0])}</span>
        <span>{row.ccy} · cours ajustés</span>
        <span>{day(row.dates.at(-1))}</span>
      </div>
    </div>
  );
}

function Link({ href, children }) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children} ↗
    </a>
  );
}
function Details({ row: r, benchmark }) {
  const f = r.facts,
    fund = r.fund;
  const items = f
    ? [
        ["PER estimé", ratio(f.pe)],
        ["BPA dilué estimé", n(f.epsTtm, 4) + " $"],
        ["Marge nette", pct(f.netMargin)],
        ["CA sur 12 mois", million(f.revenueTtm)],
        ["CA du trimestre", million(f.revenueQuarter)],
        ["Trimestre sur un an", pct(f.revenueQuarterGrowth)],
        ["Volatilité annualisée", pct(r.metrics.annualized_volatility)],
        ["Baisse maximale", pct(r.metrics.max_drawdown)],
        ["Bêta vs SPY", format(r.metrics.beta)],
      ]
    : fund.top.slice(0, 6).map((t) => [t.name, pct(t.weight)]);
  return (
    <div className="buy-detail">
      <div>
        <h3>{r.title}</h3>
        <p>
          {r.activity} · {r.isin} · {price(r)}
        </p>
        <p>
          {!r.weight ? (
            "Quantité conservée intégralement."
          ) : (
            <>
              Cible de {pct(r.weight)} du cash hors réserve.{" "}
              {r.votes > 0 && <>Legacy · {r.votes} votes sur 24. </>}
              {r.rank > 0 && <>Boosting H6 · rang {r.rank} sur 10. </>}
            </>
          )}
        </p>
        {f && (
          <p>
            Avec les ETF, l’exposition à cet émetteur atteint{" "}
            <b>{pct(r.exposure)}</b>, dont {euros(r.indirect)} en indirect.
          </p>
        )}
        {r.note && (
          <p className="buy-warning">
            {r.note} <Link href={r.noteUrl}>Source</Link>
          </p>
        )}
        {f && f.pe == null && (
          <p className="loss">
            BPA négatif sur douze mois. Le PER n’est pas significatif.
          </p>
        )}
        {fund && <p>Principales positions · PER du fonds {ratio(fund.pe)}</p>}
        <dl>
          {items.map(([name, value]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
        {f ? (
          <p>
            Comptes au {day(f.periodEnd)} ·{" "}
            <Link href={f.url}>Dépôt SEC du {day(f.filed)}</Link> ·{" "}
            <Link href={f.annualUrl}>Rapport annuel</Link>
            {f.comparisonUrl && (
              <>
                {" "}
                · <Link href={f.comparisonUrl}>Comparatif</Link>
              </>
            )}
          </p>
        ) : (
          <p>
            <Link href={fund.url}>Composition iShares</Link> ·{" "}
            <Link href={fund.euronext_url}>Euronext Amsterdam</Link>
          </p>
        )}
      </div>
      <History row={r} benchmark={benchmark} />
    </div>
  );
}

const columns = [
  ["ticker", "Titre"],
  ["origin", "Origine"],
  ["units", "Qté"],
  ["eur", "Valeur €"],
  ["part", "Poids"],
  ["exposure", "Avec ETF"],
  ["sector", "Secteur"],
  ["pe", "PER"],
  ["growth", "CA sur 1 an"],
  ["month", "1 mois"],
  ["quarter", "3 mois"],
  ["year", "1 an"],
];
function Positions({ rows, benchmark }) {
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState("Tout"),
    [sort, setSort] = useState(["part", -1]),
    [open, setOpen] = useState(null);
  const eligible = rows.filter(
    (r) =>
      filter === "Tout" ||
      (filter === "Achats"
        ? r.weight
        : filter === "Conservées"
          ? !r.weight
          : filter === "ETF"
            ? r.fund
            : !r.fund && r.weight),
  );
  const [key, direction] = sort;
  const list = eligible
    .filter((r) =>
      [r.ticker, r.title, r.activity, r.sector, r.origin]
        .join(" ")
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
    )
    .sort((a, b) => {
      if (a[key] == null || b[key] == null)
        return Number(a[key] == null) - Number(b[key] == null);
      return (
        direction *
        (typeof a[key] === "string"
          ? a[key].localeCompare(b[key])
          : a[key] - b[key])
      );
    });
  return (
    <section className="buy-panel buy-table">
      <div className="buy-heading">
        <h2>Les lignes du portefeuille</h2>
        <button
          className="secondary-button"
          onClick={() => exportRows(list)}
          disabled={!list.length}
        >
          Exporter la sélection CSV
        </button>
      </div>
      <div className="buy-tools">
        {["Tout", "Achats", "Actions AlphaRank", "ETF", "Conservées"].map(
          (name) => (
            <button
              key={name}
              onClick={() => setFilter(name)}
              aria-pressed={name === filter}
            >
              {name}
            </button>
          ),
        )}
        <input
          type="search"
          placeholder="Titre, secteur, activité…"
          aria-label="Rechercher une ligne"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>
      <p className="buy-note">
        Ouvrez un titre pour voir sa sélection, ses comptes et son graphique. Le
        poids direct inclut les liquidités au dénominateur. « Avec ETF »
        regroupe l’exposition à chaque société.
      </p>
      <div
        className="buy-scroll"
        tabIndex={0}
        role="region"
        aria-label="Positions simulées"
      >
        <table>
          <thead>
            <tr>
              {columns.map(([field, label]) => (
                <th
                  key={field}
                  aria-sort={
                    key === field
                      ? direction === 1
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    onClick={() =>
                      setSort([
                        field,
                        key === field
                          ? -direction
                          : typeof list[0]?.[field] === "string"
                            ? 1
                            : -1,
                      ])
                    }
                  >
                    {label}
                    {key === field ? (direction === 1 ? " ↑" : " ↓") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {list.map((r) => (
              <Fragment key={r.ticker}>
                <tr
                  className={open === r.ticker ? "is-open" : ""}
                  onClick={() => setOpen(open === r.ticker ? null : r.ticker)}
                >
                  <th>
                    <button aria-expanded={open === r.ticker}>
                      {open === r.ticker ? "−" : "+"} {r.ticker}
                      <small>{r.title}</small>
                    </button>
                  </th>
                  <td>
                    {r.origin}
                    <small>{price(r)}</small>
                  </td>
                  <td>{n(r.units, 4)}</td>
                  <td>{format(r.eur)}</td>
                  <td>
                    <b>{pct(r.part)}</b>
                  </td>
                  <td>{pct(r.exposure)}</td>
                  <td>{r.sector}</td>
                  <td>{ratio(r.pe)}</td>
                  {["growth", "month", "quarter", "year"].map((f) => (
                    <td className={sign(r[f])} key={f}>
                      {pct(r[f])}
                    </td>
                  ))}
                </tr>
                {open === r.ticker && (
                  <tr>
                    <td colSpan={columns.length} className="buy-cell">
                      <Details row={r} benchmark={benchmark} />
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
        {!list.length && (
          <p className="buy-warning">Aucune ligne pour ces filtres.</p>
        )}
      </div>
      <p className="buy-note">
        CA sur 1 an = évolution des ventes des douze derniers mois par rapport
        aux douze mois précédents. PER non significatif (n.s.) si le bénéfice
        est nul ou négatif. Performances ajustées en USD pour les actions et en
        EUR pour les ETF.
      </p>
    </section>
  );
}

function Risks({ market, result }) {
  const [all, setAll] = useState(false);
  const stock = new Set(
    result.rows.filter((r) => r.units > 0 && !r.fund).map((r) => r.ticker),
  );
  const pairs = market.pairs.filter((p) => stock.has(p.a) && stock.has(p.b));
  return (
    <div className="buy-duo">
      <section className="buy-panel">
        <div className="buy-heading">
          <h2>Actions qui évoluent ensemble</h2>
          <button
            className="text-action"
            aria-expanded={all}
            onClick={() => setAll(!all)}
          >
            {all ? "Réduire" : "Toutes les paires"}
          </button>
        </div>
        <p className="buy-note">
          Corrélations sur {market.observations} séances. La dernière colonne
          retire le rendement de SPY de chaque action avant le calcul.
        </p>
        <table>
          <thead>
            <tr>
              <th>Paire</th>
              <th>Brute</th>
              <th>Hors SPY</th>
            </tr>
          </thead>
          <tbody>
            {pairs.slice(0, all ? undefined : 4).map((p) => (
              <tr key={p.a + p.b}>
                <th>
                  {p.a} · {p.b}
                </th>
                <td>{format(p.raw)}</td>
                <td>{format(p.active)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!pairs.length && <p>Moins de deux actions détenues.</p>}
      </section>
      <section className="buy-panel buy-guide">
        <h2>Repères de lecture</h2>
        <p>
          <b>Marché américain.</b> SPY en dollars a évolué de{" "}
          {pct(market.benchmark.month)} sur un mois, de{" "}
          {pct(market.benchmark.quarter)} sur trois mois et de{" "}
          {pct(market.benchmark.year)} sur un an.
        </p>
        <p>
          <b>Pourquoi ces actions ?</b> Legacy répartit son enveloppe au prorata
          des votes. Boosting H6 retient dix titres à parts égales. Les deux
          poids s’additionnent. Les comptes publiés servent ici à comprendre les
          entreprises après sélection.
        </p>
        <p>
          <b>Risque.</b> Les graphiques retracent les titres pris séparément. La
          performance future de cette allocation reste inconnue. Une baisse
          supérieure à 30 % reste possible.
        </p>
      </section>
    </div>
  );
}

export function PurchaseReview({ review }) {
  const market = useMemo(() => describeMarkets(review), [review]);
  const initial = review.scenario ?? {
    budget: 50000,
    reserve: 100,
    fx: review.fx,
    locked: Object.fromEntries(
      market.rows.filter((r) => !r.weight).map((r) => [r.ticker, 0]),
    ),
  };
  const [setup, setSetup] = useState(initial),
    [edited, setEdited] = useState(false);
  const [dark, setDark] = useState(false);
  const status = edited
    ? "Simulation personnalisée"
    : setup.asOf
      ? "Relevé privé du " + day(setup.asOf)
      : "Exemple modifiable · aucun compte chargé";
  let result, error;
  try {
    result = projectPurchase(market.rows, setup);
    result.rows = result.rows.map((r) => ({
      ...r,
      origin: source(r),
      growth: r.facts?.revenueGrowth,
      pe: (r.facts ?? r.fund).pe,
    }));
  } catch (e) {
    error = e.message;
  }
  return (
    <div className="ar-app buy" data-theme={dark ? "dark" : "light"}>
      <header className="buy-heading">
        <div>
          <div className="buy-stamp">
            ALPHARANK &nbsp; / &nbsp; AVANT ACHAT &nbsp; · &nbsp; CLÔTURES DU{" "}
            {day(review.date)}
          </div>
          <h1>Portefeuille simulé</h1>
          <p>{review.policy}</p>
        </div>
        <button
          className="secondary-button"
          onClick={() => {
            document.documentElement.dataset.theme = dark ? "light" : "dark";
            setDark(!dark);
          }}
        >
          {dark ? "Clair" : "Sombre"}
        </button>
      </header>
      <Settings
        market={market}
        setup={setup}
        scenario={status}
        update={(s, loaded) => {
          setSetup(s);
          setEdited(!loaded);
        }}
        reset={() => {
          setSetup(initial);
          setEdited(false);
        }}
      />
      {error ? (
        <p role="alert" className="buy-warning">
          {error}
        </p>
      ) : (
        <>
          <Composition result={result} />
          <Positions rows={result.rows} benchmark={market.benchmark} />
          <Risks market={market} result={result} />
        </>
      )}
      <details className="buy-panel buy-guide">
        <summary>Méthode, dates et sources</summary>
        <p>
          Fin de mois simulée au {day(review.date)}. Sélection de recherche
          anticipée, sans ordre. Quantités entières indicatives calculées sur le
          cash hors réserve. L’arrondi minimise les écarts en euros et le solde
          inutilisé. Les frais réels, la conversion et les variations de prix
          peuvent dépasser cette réserve.
        </p>
        <p>
          Change de référence de la <Link href={review.fxUrl}>BCE</Link> · 1 € ={" "}
          {n(review.fx, 4)} USD. Les titres conservés sont valorisés aux mêmes
          clôtures. Le total peut différer de la valorisation du courtier. Le
          change saisi ne modifie ni les rendements historiques ni les PER.
        </p>
        <p>
          Prix ajustés AlphaRank et Yahoo Finance. Départs à un mois, trois mois
          et un an le {review.windows.map(day).join(", ")}. Cinq observations
          ETF manquantes complétées avec Euronext après la dernière
          distribution. Pour chaque ETF, treize cours bruts divergent entre les
          deux sources, hors des quatre bornes. Les prix ajustés de Yahoo sont
          conservés sur ces dates. Les calendriers boursiers américain et
          néerlandais sont distincts.
        </p>
        <p>
          Ventilation sectorielle et participations des fonds selon iShares au{" "}
          {day(review.date)}. Pour Alphabet, les deux classes GOOG et GOOGL sont
          réunies. Les positions des fonds ne sont pas additionnées une deuxième
          fois au total.
        </p>
        <p>
          Les comptes{" "}
          <Link href="https://www.sec.gov/search-filings/edgar-application-programming-interfaces">
            SEC
          </Link>{" "}
          sont les derniers déposés avant la clôture. Le PER des actions divise
          le cours par le BPA dilué glissant estimé, calculé sur le dernier
          exercice majoré du cumul courant et diminué du cumul comparable, après
          division d’actions. Les variations du nombre d’actions et les arrondis
          affectent ce ratio. Le PER iShares des ETF suit une autre méthode,
          avec exclusion des bénéfices négatifs et exceptionnels et plafonnement
          à 60.
        </p>
      </details>
    </div>
  );
}
