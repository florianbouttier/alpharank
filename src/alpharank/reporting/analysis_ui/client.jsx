import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { PortfolioHome } from "./portal.jsx";
import { PurchaseReview } from "./purchase.jsx";
import { analyzeOffline } from "../../portfolio/daily/browser_analysis.mjs";
import { FinancialCharts, Frontiers } from "./charts.jsx";
import { AnnualTable, Correlations, KpiTable, ModelCards } from "./tables.jsx";
import { LossReview } from "./losses.jsx";
import { Holdings, Methods, Sources } from "./audit.jsx";
import { PeriodControls } from "./controls.jsx";
import { CoverageNotice } from "./coverage.jsx";
import { VersionBar, VersionComparison, versionHref } from "./versions.jsx";
import {
  decodeReportPayload,
  resolveReportVersion,
} from "./offline_versions.js";
import {
  BENCHMARK,
  COMPOSED,
  colorFor,
  dateLabel,
  format,
  groupFor,
  shortName,
  sourcePolicy,
} from "./format.js";

function initialTheme() {
  try {
    return localStorage.getItem("alpharank-report-theme") === "dark";
  } catch {
    return false;
  }
}

function useAnalysis(payload, query) {
  const settings = payload.analysis;
  const [data, setData] = useState(settings?.initial_view || null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(null);
  const signature = JSON.stringify(query);
  useEffect(() => {
    if (!settings) return;
    const initial = settings.initial_view;
    const matches =
      initial &&
      (!settings.offline || initial.series?.[BENCHMARK]?.loss_risk) &&
      query.start === (initial.requested_start || settings.default_start) &&
      query.end === (initial.requested_end || settings.default_end) &&
      query.source === (settings.default_source || "history") &&
      !query.sleeves.length &&
      !query.frontier &&
      !query.retry;
    if (matches) {
      setData(initial);
      setError(null);
      setBusy(false);
      return;
    }
    if (settings.offline) {
      setBusy(true);
      setError(null);
      const handle = setTimeout(() => {
        try {
          setData(analyzeOffline(payload, query));
        } catch (reason) {
          setError(reason.message);
        } finally {
          setBusy(false);
        }
      }, 0);
      return () => clearTimeout(handle);
    }
    if (location.protocol === "file:") {
      setError(
        "Les dates libres utilisent le moteur Python local. Ouvrez ce rapport depuis le serveur AlphaRank pour calculer cette fenêtre ; aucun ancien KPI n’est affiché à sa place.",
      );
      setBusy(false);
      return;
    }
    const abort = new AbortController();
    const url = new URL(settings.endpoint || "/api/analysis", location.href);
    if (url.origin !== location.origin) {
      setError(
        "Le moteur d’analyse doit être servi par la même origine locale que le rapport.",
      );
      return;
    }
    url.searchParams.set("start", query.start);
    url.searchParams.set("end", query.end);
    url.searchParams.set("source", query.source);
    if (settings.versions?.current_version_id)
      url.searchParams.set("version", settings.versions.current_version_id);
    query.sleeves.forEach((name) => url.searchParams.append("sleeve", name));
    if (query.frontier) url.searchParams.set("frontier", "1");
    setBusy(true);
    setError(null);
    fetch(url, {
      signal: abort.signal,
      credentials: "same-origin",
      cache: "no-store",
      headers: { Accept: "application/json" },
    })
      .then(async (response) => {
        if (!response.headers.get("content-type")?.includes("application/json"))
          throw new Error(
            "Ce serveur ne fournit pas le moteur d’analyse. Ouvrez le rapport avec le serveur local AlphaRank pour utiliser les dates libres.",
          );
        const result = await response.json();
        if (!response.ok || result.error)
          throw new Error(
            result.error || `Échec du calcul (${response.status}).`,
          );
        if (
          settings.versions?.current_version_id &&
          (result.version_id !== settings.versions.current_version_id ||
            result.source !== query.source ||
            result.requested_start !== query.start ||
            result.requested_end !== query.end)
        )
          throw new Error(
            "Le moteur a répondu pour une autre version ou fenêtre ; aucun résultat n’est substitué.",
          );
        return result;
      })
      .then((result) => {
        if (!abort.signal.aborted) setData(result);
      })
      .catch((reason) => {
        if (!abort.signal.aborted)
          setError(
            reason.message ||
              "Le moteur local ne répond pas. Vérifiez que le serveur AlphaRank est démarré.",
          );
      })
      .finally(() => {
        if (!abort.signal.aborted) setBusy(false);
      });
    return () => abort.abort();
  }, [signature, settings]);
  return { data, busy, error };
}

function StrategySelector({
  payload,
  selected,
  onChange,
  mode,
  sleeves,
  setSleeves,
  source,
}) {
  const [search, setSearch] = useState("");
  const available = payload.strategy_order.filter((name) => name !== BENCHMARK);
  const toggle = (name) =>
    onChange(
      selected.includes(name)
        ? selected.filter((item) => item !== name)
        : [...selected, name],
    );
  const composerOrder = payload.portfolio_composer?.strategy_order || available;
  const selectSleeve = (name) => {
    const next = sleeves.includes(name)
      ? sleeves.filter((item) => item !== name)
      : [...sleeves, name];
    if (next.length) setSleeves(next);
  };
  return (
    <aside className="series-sidebar">
      <details id="series-selector" open={window.innerWidth >= 760}>
        <summary>
          {mode === "composer" ? "Mon portefeuille" : "Stratégies"}
          <span>
            {mode === "composer"
              ? `${sleeves.length} poches`
              : `${selected.length} sélectionnées`}
          </span>
        </summary>
        {mode === "composer" ? (
          <div className="sidebar-content">
            <p className="sidebar-help">{sourcePolicy(source).sidebar}</p>
            <button
              className="pair-button"
              id="composer-boosting-pair"
              onClick={() =>
                setSleeves(
                  ["Boosting · Top 5", "Boosting tendance · Top 5"].filter(
                    (name) => composerOrder.includes(name),
                  ),
                )
              }
            >
              50/50 des deux Boosting
            </button>
            <div className="strategy-options" id="composer-options">
              {composerOrder.map((name) => (
                <label
                  className={`strategy-choice ${sleeves.includes(name) ? "checked" : ""}`}
                  key={name}
                >
                  <input
                    type="checkbox"
                    checked={sleeves.includes(name)}
                    onChange={() => selectSleeve(name)}
                  />
                  <i style={{ background: colorFor(name) }} />
                  <span>{shortName(name)}</span>
                  {sleeves.includes(name) && (
                    <strong>{format(1 / sleeves.length, "pct")}</strong>
                  )}
                </label>
              ))}
            </div>
            <p className="sidebar-help">
              Total : 100 %. Au moins une poche. SPY reste la référence.
            </p>
          </div>
        ) : (
          <div className="sidebar-content">
            <input
              id="strategy-search"
              type="search"
              placeholder="Rechercher une stratégie"
              aria-label="Rechercher une stratégie"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
            <div className="selection-actions">
              <button
                id="select-all-curves"
                onClick={() => onChange(available)}
              >
                Tout cocher
              </button>
              <button id="select-reference-curves" onClick={() => onChange([])}>
                Tout retirer
              </button>
            </div>
            {["Legacy", "Boosting", "Boosting tendance", "Sectorielles"].map(
              (group) => {
                const choices = available.filter(
                  (name) =>
                    groupFor(name) === group &&
                    name.toLowerCase().includes(search.toLowerCase()),
                );
                return (
                  choices.length > 0 && (
                    <fieldset className="strategy-group" key={group}>
                      <legend>{group}</legend>
                      {choices.map((name) => (
                        <label
                          key={name}
                          className={`strategy-choice ${selected.includes(name) ? "checked" : ""}`}
                          title={name}
                        >
                          <input
                            type="checkbox"
                            checked={selected.includes(name)}
                            onChange={() => toggle(name)}
                            data-strategy={name}
                          />
                          <i style={{ background: colorFor(name) }} />
                          <span>
                            {group === "Legacy"
                              ? name
                                  .replace("Legacy · Frequency", "Fréquence")
                                  .replace("Legacy · Equal", "Équipondéré")
                              : group === "Sectorielles"
                                ? name.includes("tendance")
                                  ? "Tendance · Top 5"
                                  : "Natif · Top 5"
                                : name.split(" · ")[1]}
                          </span>
                        </label>
                      ))}
                    </fieldset>
                  )
                );
              },
            )}
            <div className="fixed-benchmark">
              <i />
              SPY total return
            </div>
          </div>
        )}
      </details>
    </aside>
  );
}

function Analysis({ payload, dark, followup = false }) {
  const settings = payload.analysis;
  const sourceDefault = followup
    ? "recent"
    : settings?.default_source || "history";
  const [source, setSource] = useState(sourceDefault),
    [mode, setMode] = useState("compare"),
    [relative, setRelative] = useState(false),
    [resolution, setResolution] = useState("D1");
  const [period, setPeriod] = useState({
    start: followup
      ? settings.sources.recent.min_date
      : settings?.default_start || payload.calendar.start,
    end: followup
      ? settings.sources.recent.max_date
      : settings?.default_end || payload.calendar.end,
  });
  const [draft, setDraft] = useState(period),
    [formError, setFormError] = useState(null),
    [retry, setRetry] = useState(0);
  const [selected, setSelected] = useState(() =>
    payload.strategy_order.filter((name) => name !== BENCHMARK),
  );
  const [sleeves, setSleeves] = useState(
    ["Boosting · Top 5", "Boosting tendance · Top 5"].filter((name) =>
      payload.portfolio_composer?.strategy_order.includes(name),
    ),
  );
  const query = useMemo(
    () => ({
      ...period,
      source,
      sleeves: mode === "composer" ? sleeves : [],
      frontier: mode === "frontier",
      retry,
    }),
    [period, source, sleeves, mode, retry],
  );
  const { data, busy, error } = useAnalysis(payload, query);
  const names = useMemo(
    () =>
      mode === "composer"
        ? [COMPOSED, BENCHMARK]
        : [
            ...payload.strategy_order.filter((name) => selected.includes(name)),
            BENCHMARK,
          ],
    [mode, selected, payload.strategy_order],
  );
  const apply = (next) => {
    if (!next.start || !next.end || next.start > next.end) {
      setFormError("Choisissez un début antérieur ou égal à la fin.");
      return;
    }
    setFormError(null);
    setPeriod(next);
  };
  const changeSource = (value) => {
    setSource(value);
    setFormError(null);
  };
  const analyzeZoom = (range) => {
    const next = { start: range.from, end: range.to };
    setDraft(next);
    apply(next);
  };
  const applyMonthlyFallback = (fallback) => {
    if (!fallback.available || !fallback.start || !fallback.end) return;
    const next = { start: fallback.start, end: fallback.end };
    setSource(fallback.source);
    setDraft(next);
    apply(next);
  };
  const auditNames =
    mode === "frontier"
      ? data?.frontier?.strategy_order || []
      : mode === "composer"
        ? sleeves
        : names;
  const missing = !settings;
  const ready = data && names.some((name) => data.series?.[name]);
  return (
    <section className="analysis-view">
      <div className="analysis-heading">
        <div>
          <h1>
            {followup
              ? "Suivi du panier archivé · hors backtest"
              : "Analyse des performances"}
          </h1>
          <p>
            Choisissez les stratégies et les dates. Comparez leur parcours au
            SPY sur la fenêtre choisie.
          </p>
        </div>
        <span className="data-status">
          {!settings
            ? "Archive mensuelle"
            : source === "monthly_reference"
              ? "Référence mensuelle scellée"
              : "Valorisations journalières"}
        </span>
      </div>
      <PeriodControls
        settings={settings}
        source={source}
        onSource={changeSource}
        draft={draft}
        setDraft={setDraft}
        period={period}
        onApply={apply}
        resolution={resolution}
        setResolution={setResolution}
        busy={busy}
      />
      <div className="analysis-tabs" role="tablist" aria-label="Mode d’analyse">
        {[
          ["compare", "Comparer"],
          ["composer", "Composer un portefeuille"],
          ["frontier", "Frontières efficientes"],
        ]
          .filter(
            ([value]) => value !== "frontier" || payload.strategy_frontiers,
          )
          .map(([value, label]) => (
            <button
              role="tab"
              key={value}
              aria-selected={mode === value}
              className={mode === value ? "active" : ""}
              data-analysis-mode={value}
              onClick={() => setMode(value)}
            >
              {label}
            </button>
          ))}
      </div>
      {settings?.sources?.[source]?.warning && (
        <div className="source-notice recent-notice">
          {settings.sources[source].warning}
        </div>
      )}
      {mode === "composer" && (
        <div className="composer-notice">
          {sourcePolicy(source).composer} Aucun coût supplémentaire entre
          poches. Un titre commun à deux poches reste exposé dans chacune.
        </div>
      )}
      <div
        className={`analysis-layout ${mode === "frontier" ? "frontier-layout" : ""}`}
      >
        {mode !== "frontier" && (
          <StrategySelector
            payload={payload}
            source={source}
            selected={selected}
            onChange={setSelected}
            mode={mode}
            sleeves={sleeves}
            setSleeves={setSleeves}
          />
        )}
        <div className="analysis-workspace" aria-busy={busy}>
          {missing ? (
            <div className="empty-state">
              <h2>Le journalier n’est pas préparé dans cette archive</h2>
              <p>
                Aucune courbe quotidienne n’est inventée à partir des rendements
                mensuels. Les portefeuilles, les méthodes et les KPI mensuels
                scellés restent disponibles dans les autres vues.
              </p>
            </div>
          ) : formError || error ? (
            <div className="analysis-error" role="alert">
              <h2>Cette fenêtre n’est pas calculée</h2>
              <p>{formError || error}</p>
              {!formError && (
                <button
                  className="secondary-button"
                  onClick={() => setRetry(retry + 1)}
                >
                  Réessayer le calcul
                </button>
              )}
            </div>
          ) : (
            <>
              <div className="window-context">
                <span id="window-label">
                  {data
                    ? `${dateLabel(data.start_date)} – ${dateLabel(data.end_date)}`
                    : "Préparation de la fenêtre…"}
                </span>
                <span>
                  {busy
                    ? "Calcul de la fenêtre…"
                    : data
                      ? `Base 1 à la clôture du ${dateLabel(data.anchor_date)}`
                      : ""}
                </span>
              </div>
              {busy && (
                <div className="calculation-indicator" role="status">
                  Calcul des mesures sur les dates choisies…
                </div>
              )}
              <CoverageNotice
                data={data}
                names={auditNames}
                onMonthlyFallback={applyMonthlyFallback}
                busy={busy}
              />
              {mode === "frontier" ? (
                <Frontiers data={data} dark={dark} />
              ) : ready ? (
                <div className={busy ? "results calculating" : "results"}>
                  <div className="chart-surface">
                    <div
                      className="chart-view-tabs"
                      role="group"
                      aria-label="Valeur du graphique"
                    >
                      <button
                        id="view-wealth"
                        className={!relative ? "active" : ""}
                        aria-pressed={!relative}
                        onClick={() => setRelative(false)}
                      >
                        Capital
                      </button>
                      <button
                        id="view-relative"
                        className={relative ? "active" : ""}
                        aria-pressed={relative}
                        onClick={() => setRelative(true)}
                      >
                        Vs SPY
                      </button>
                    </div>
                    <FinancialCharts
                      data={data}
                      names={names}
                      relative={relative}
                      resolution={resolution}
                      dark={dark}
                      onAnalyzeZoom={analyzeZoom}
                    />
                    <div className="kpi-heading">
                      <h2>
                        {data.source === "recent"
                          ? "Rendements bruts et risques"
                          : "Rendements nets et risques"}{" "}
                        face au SPY
                      </h2>
                      <span>
                        {data.frequency === "monthly"
                          ? "12 mois/an · risques de fin de mois"
                          : "252 séances/an"}{" "}
                        · CAGR en durée réelle
                      </span>
                    </div>
                    <KpiTable data={data} names={names} />
                  </div>
                  <LossReview data={data} names={names} />
                  <div className="analysis-details">
                    <details className="disclosure" id="full-kpis-drawer">
                      <summary>
                        Tous les indicateurs{" "}
                        <span>
                          Performance, risques, coûts et concentration
                        </span>
                      </summary>
                      <div className="disclosure-body">
                        <KpiTable data={data} names={names} full />
                      </div>
                    </details>
                    <details className="disclosure" id="model-cards-drawer">
                      <summary>
                        Model cards par année{" "}
                        <span>Depuis chaque année et années isolées</span>
                      </summary>
                      <div className="disclosure-body">
                        <ModelCards data={data} names={names} />
                      </div>
                    </details>
                    <details className="disclosure">
                      <summary>
                        Rendements annuels{" "}
                        <span>Écarts au SPY et années partielles</span>
                      </summary>
                      <div className="disclosure-body">
                        <AnnualTable data={data} names={names} />
                      </div>
                    </details>
                    {mode === "composer" && (
                      <details className="disclosure" id="composer-correlation">
                        <summary>Corrélations entre les poches</summary>
                        <div className="disclosure-body">
                          <Correlations correlations={data.correlations} />
                        </div>
                      </details>
                    )}
                  </div>
                </div>
              ) : (
                <div className="empty-state">
                  Préparation des séries sélectionnées…
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </section>
  );
}

function App({ payload: catalogPayload }) {
  const [payload, setPayload] = useState(catalogPayload);
  const [versionError, setVersionError] = useState(null);
  const [switchingVersion, setSwitchingVersion] = useState(false);
  const versionRequest = useRef(0);
  const [page, setPage] = useState(() => {
      const selected = location.hash.slice(1);
      return [
        "analyse",
        "portefeuilles",
        "methodes",
        "sources",
        "versions",
      ].includes(selected)
        ? selected
        : "analyse";
    }),
    [dark, setDark] = useState(initialTheme);
  const [followup, setFollowup] = useState(false);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    try {
      localStorage.setItem("alpharank-report-theme", dark ? "dark" : "light");
    } catch {
      /* Storage is optional for offline reports. */
    }
  }, [dark]);
  const historyClose = payload.analysis?.sources?.history?.last_close;
  const versionId = payload.analysis?.versions?.current_version_id;
  const openVersion = async (identity) => {
    if (!Array.isArray(catalogPayload.analysis?.offline_versions)) {
      const url = new URL(
        versionHref(payload.analysis.versions, identity, location.href),
      );
      url.hash = page;
      location.assign(url.href);
      return;
    }
    const request = ++versionRequest.current;
    setVersionError(null);
    setSwitchingVersion(true);
    try {
      const next = await resolveReportVersion(catalogPayload, identity);
      if (request === versionRequest.current) {
        setPayload(next);
        setFollowup(false);
      }
    } catch (error) {
      if (request === versionRequest.current) setVersionError(error.message);
    } finally {
      if (request === versionRequest.current) setSwitchingVersion(false);
    }
  };
  return (
    <div className="ar-app" data-theme={dark ? "dark" : "light"}>
      <a className="skip-link" href="#analysis-main">
        Aller à l’analyse
      </a>
      <header className="app-header">
        <div className="brand">
          <span className="brand-symbol">AR</span>
          <div>
            <strong>AlphaRank</strong>
            <span>Performance</span>
          </div>
        </div>
        <nav aria-label="Navigation du rapport">
          {[
            ["analyse", "Analyse"],
            ["portefeuilles", "Portefeuilles"],
            ["methodes", "Méthodes"],
            ["sources", "Sources"],
            ["versions", "Versions"],
          ].map(([value, label]) => (
            <button
              key={value}
              className={page === value ? "active" : ""}
              aria-current={page === value ? "page" : undefined}
              onClick={() => setPage(value)}
            >
              {label}
            </button>
          ))}
        </nav>
        <div className="header-actions">
          <span className="header-freshness">
            {historyClose
              ? `Backtest au ${dateLabel(historyClose)}`
              : `Historique ${dateLabel(payload.calendar?.end, { day: undefined })}`}
          </span>
          <button
            className="theme-button"
            id="theme-toggle"
            aria-label={
              dark ? "Activer le thème clair" : "Activer le thème sombre"
            }
            aria-pressed={dark}
            onClick={() => setDark(!dark)}
          >
            {dark ? "Clair" : "Sombre"}
            <span aria-hidden="true">{dark ? "☀" : "◐"}</span>
          </button>
        </div>
      </header>
      <main id="analysis-main">
        <VersionBar
          payload={payload}
          followup={followup}
          onVersion={openVersion}
          onCompare={() => setPage("versions")}
          onFollowup={() => {
            setFollowup(!followup);
            setPage("analyse");
          }}
        />
        {switchingVersion && <p role="status">Chargement de la version…</p>}
        {versionError && (
          <p className="analysis-error" role="alert">
            {versionError}
          </p>
        )}
        <div hidden={page !== "analyse"}>
          <Analysis
            key={`${versionId}:${followup ? "followup" : "history"}`}
            payload={payload}
            dark={dark}
            followup={followup}
          />
        </div>
        <div hidden={page !== "portefeuilles"}>
          <Holdings key={versionId} payload={payload} />
        </div>
        <div hidden={page !== "methodes"}>
          <Methods payload={payload} />
        </div>
        <div hidden={page !== "sources"}>
          <Sources payload={payload} />
        </div>
        {page === "versions" && (
          <VersionComparison
            key={versionId}
            payload={payload}
            catalogPayload={catalogPayload}
          />
        )}
      </main>
      <footer className="app-footer">
        <span>
          {payload.strategy_order.length} séries ·{" "}
          {format(payload.holdings.length, "int")} positions historiques
        </span>
        <span>
          Recherche sur des paniers archivés, sans ordre ni nouveau signal
        </span>
      </footer>
    </div>
  );
}

globalThis.AlphaRankAnalysis = Object.freeze({
  decodeReportPayload,
  mount(element, payload) {
    const root = createRoot(element);
    root.render(
      payload.portfolioPortal ? (
        <PortfolioHome portal={payload.portfolioPortal} />
      ) : payload.purchase_review ? (
        <PurchaseReview review={payload.purchase_review} />
      ) : (
        <App payload={payload} />
      ),
    );
    return root;
  },
  version: "react-19.3.1-lightweight-charts-5.3.0",
});
