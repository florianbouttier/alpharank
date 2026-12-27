"""Publish an offline weighting comparison alongside its verified source report."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from html import escape
from inspect import signature
from pathlib import Path
from typing import Any
from urllib.parse import quote

from alpharank.governance_contracts.common import sha256_path
from alpharank.reporting._performance_report_html import render_performance_report_html
from alpharank.reporting.strategy_analysis import dataset as dataset_reader
from alpharank.reporting.strategy_analysis.dataset import AnalysisDataset
from alpharank.reporting.strategy_analysis.index import publish_report_index
from alpharank.reporting.strategy_analysis.report import _write_manifests
from alpharank.reporting.strategy_analysis.version_catalog import load_analysis_collection

_REPORT = "backtest_performance_report.html"
_CATALOG = "versions_catalog.json"
_STRATEGIES = ("Origine", "Origine consolidée", "Équipondéré", "Sharpe", "SPY")
_WEIGHTS = {"sharpe": "Règle Sharpe", "equal": "Poids égaux", "original": "Origine"}
_PENALTIES = {
    "cap": "Plafond",
    "concentration": "Concentration",
    "raw": "Corrélation brute",
    "active": "Corrélation active",
    "diversified": "Diversifié",
}
# Show the new rule alongside its starting weights even on narrow screens.
_LEADING = {"diversified": _PENALTIES["diversified"], "original": _WEIGHTS["original"]}
_DIVERSIFIED_WEIGHTS = _LEADING | _PENALTIES | _WEIGHTS
_SCOPES = ("40/40/20", "AlphaRank")
_CURRENCIES = ("EUR", "USD")
_PERIODS = ("Complet", "Avant 2026", "2026")
_STATUS = {
    "max_sharpe": "Sharpe maximal",
    "minimum_variance": "Variance minimale",
    "equal_short_history": "Poids égaux pour historique court",
}
_DIVERSIFICATION_STATUS = {
    "diversified": "Diversification avec les trois pénalités",
    "equal_short_history": _STATUS["equal_short_history"],
}
_MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)
_METRICS = (
    ("total_return", "Gain cumulé", True),
    ("cagr", "Rendement annualisé", True),
    ("annualized_volatility", "Volatilité", True),
    ("max_drawdown", "Baisse maximale", True),
    ("sharpe", "Sharpe", False),
    ("sortino", "Sortino", False),
    ("annualized_turnover", "Rotation annuelle", True),
    ("total_transaction_cost", "Frais cumulés", True),
    ("beta", "Bêta", False),
    ("tracking_error", "Écart de suivi", True),
)
_STYLE = """
#selection-comparison,#selection-source{box-sizing:border-box;max-width:1340px;margin:0 auto 20px;
padding:clamp(15px,3vw,38px);background:#fff;color:#122c41;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
#selection-comparison h1{font-size:clamp(26px,3.2vw,40px);line-height:1.13;
letter-spacing:-.03em;margin:15px 0}
#selection-comparison h2{font-size:21px;line-height:1.3;margin:24px 0 8px}
#selection-comparison p{margin:8px 0 12px;max-width:106ch}
#selection-comparison .stamp{color:#006658;font-size:12px;letter-spacing:1.5px;font-weight:700}
#selection-comparison .filters{display:flex;gap:12px;flex-wrap:wrap;
padding:14px;background:#eff5f8;border-radius:10px;margin:16px 0}
#selection-comparison label{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-weight:600}
#selection-comparison select{font:inherit;font-weight:400;background:#fff;color:#123;
border:1px solid #97aeb9;border-radius:6px;padding:8px}
#selection-comparison .box{overflow:auto;border:1px solid #ccdce5;border-radius:8px;margin:12px 0}
#selection-comparison table{border-spacing:0;width:100%;font-size:14px;white-space:nowrap}
#selection-comparison :is(td,th){background:white;text-align:right;padding:10px 12px;
border-bottom:1px solid #e6edf2}
#selection-comparison :is(td,th):first-child{position:sticky;left:0;text-align:left}
#selection-comparison thead th{background:#eef4f8;color:#354d62;font-weight:600}
#selection-comparison tbody th{font-weight:550}
#selection-comparison tr.focus :is(td,th){background:#e5f5ee;color:#005542;font-weight:650}
#selection-comparison tr:hover :is(td,th){background:#f2f6f7}
#selection-comparison .note{color:#506478;font-size:14px}
#selection-comparison .warn{background:#fff5da;border-left:3px solid #bf8128;
color:#624514;padding:11px 14px}
#selection-comparison details{border-top:1px solid #c9dbe6;padding:13px 0}
#selection-comparison summary,#selection-source>summary{cursor:pointer;font-weight:650}
#selection-comparison a{color:#005877;font-weight:650}
#selection-source{padding:10px 0}#selection-source>summary{padding:12px 20px}
@media(max-width:640px){#selection-comparison .filters label{justify-content:space-between;width:100%}
#selection-comparison :is(td,th):first-child{white-space:normal;min-width:100px}}
"""
_SCRIPT = """
(() => {
  const panel = document.getElementById("selection-comparison");
  const field = name => panel.querySelector("#selection-" + name);
  function show(name, key) {
    const source = field(name + "-" + key);
    field(name).replaceChildren(source.content.cloneNode(true));
  }
  function update() {
    const view = field("scope").value + "-" + field("currency").value;
    show("metrics", view + "-" + field("period").value);
    show("annual", view);
    show("basket", field("month").value);
  }
  panel.addEventListener("change", update);
  update();
})();
"""


def _number(value: float | None, fraction: bool = True) -> str:
    if value is None:
        return "—"
    result = f"{value:,.2%}" if fraction else f"{value:,.2f}"
    return result.replace(",", " ").replace(".", ",").replace("-", "−").replace("%", " %")


def _month(value: str) -> str:
    day = date.fromisoformat(value)
    return f"{_MONTHS[day.month - 1]} {day.year}"


def _selector(name: str, label: str, options: Sequence[str]) -> str:
    rows = "".join(
        f'<option value="{index}">{escape(option)}</option>' for index, option in enumerate(options)
    )
    return f'<label>{label}<select id="selection-{name}">{rows}</select></label>'


def _table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], label: str, *, focus: str = ""
) -> str:
    heading = "".join(f'<th scope="col">{escape(item)}</th>' for item in headers)
    body = []
    for first, *values in rows:
        marker = ' class="focus"' if first == focus else ""
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        body.append(f'<tr{marker}><th scope="row">{escape(first)}</th>{cells}</tr>')
    return (
        f'<div class="box" tabindex="0" role="region" aria-label="{escape(label)}">'
        f"<table><thead><tr>{heading}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _metric_table(records: Sequence[Mapping[str, Any]], strategies: Sequence[str]) -> str:
    keyed = {row["strategy"]: row for row in records}
    if set(keyed) != set(strategies) or len(keyed) != len(records):
        raise ValueError("Expected one metric row per weighting and SPY in each comparison.")
    rows = []
    for name in strategies:
        record = keyed[name]
        cells = [_number(record[key], percent) for key, _, percent in _METRICS]
        rows.append([name, *cells, str(record["estimated_closes"])])
    headers = ["Pondération", *(label for _, label, _ in _METRICS), "Séances estimées"]
    focus = "Diversifié" if "Diversifié" in strategies else "Sharpe"
    return _table(headers, rows, "Indicateurs de performance et de risque", focus=focus)


def _annual_table(
    records: Sequence[Mapping[str, Any]], partial: set[int], strategies: Sequence[str]
) -> str:
    years: dict[int, dict[str, str]] = defaultdict(dict)
    for row in records:
        year = row["year"]
        if row["strategy"] in years[year]:
            raise ValueError(f"Duplicate annual result for {year} and {row['strategy']}.")
        years[year][row["strategy"]] = _number(row["total_return"])
    rows = []
    if not years or any(set(values) != set(strategies) for values in years.values()):
        raise ValueError("Expected one annual result per weighting and SPY in each comparison.")
    for year in sorted(years, reverse=True):
        label = f"{year} (partiel)" if year in partial else str(year)
        rows.append([label, *[years[year][name] for name in strategies]])
    return _table(["Année", *strategies], rows, "Rendements annuels")


def _performance_templates(comparison: Mapping[str, Any]) -> str:
    strategies: tuple[str, ...] = _STRATEGIES
    if comparison.get("study") == "diversification":
        strategies = (*_STRATEGIES[:-1], *_PENALTIES.values(), "SPY")
    metrics = defaultdict(list)
    annual = defaultdict(list)
    for row in comparison["metrics"]:
        metrics[row["scope"], row["currency"], row["period"]].append(row)
    for row in comparison["annual"]:
        annual[row["scope"], row["currency"]].append(row)
    partial = {date.fromisoformat(comparison[key]).year for key in ("start", "end")}
    sections = []
    for i, scope in enumerate(_SCOPES):
        for j, currency in enumerate(_CURRENCIES):
            table = _annual_table(annual[scope, currency], partial, strategies)
            sections.append(f'<template id="selection-annual-{i}-{j}">{table}</template>')
            for k, period in enumerate(_PERIODS):
                table = _metric_table(metrics[scope, currency, period], strategies)
                sections.append(f'<template id="selection-metrics-{i}-{j}-{k}">{table}</template>')
    return "".join(sections)


def _basket(records: Sequence[Mapping[str, Any]], *, pending: bool, diversified: bool) -> str:
    labels = _DIVERSIFICATION_STATUS if diversified else _STATUS
    status = labels[records[0]["status"]]
    weights = _DIVERSIFIED_WEIGHTS if diversified else _WEIGHTS
    note = " · Cible non réalisée" if pending else ""
    rows = [
        [
            row["ticker"].removesuffix(".US"),
            *[_number(row[key]) for key in weights],
            str(row["sources"]),
            str(row["observations"]),
        ]
        for row in records
    ]
    title = f"<p><b>{status}</b> · {len(rows)} actions candidates{note}</p>"
    headers = ["Action", *weights.values(), "Sélection", "Observations"]
    return title + _table(headers, rows, "Poids de la poche active en début de mois")


def _basket_templates(comparison: Mapping[str, Any], pending: str) -> str:
    grouped = defaultdict(list)
    for row in comparison["targets"]:
        grouped[row["holding_month"]].append(row)
    months = sorted(grouped, reverse=True)
    if len(months) != comparison["months"] + 1 or months[0] != pending:
        raise ValueError("Monthly targets must include the last pending source basket.")
    selector = _selector("month", "Mois détenu", [_month(month) for month in months])
    parts = [f'<div class="filters">{selector}</div><div id="selection-basket"></div>']
    diversified = comparison.get("study") == "diversification"
    for index, month in enumerate(months):
        table = _basket(grouped[month], pending=month == pending, diversified=diversified)
        parts.append(f'<template id="selection-basket-{index}">{table}</template>')
    return "".join(parts)


def _penalty_method(c: Mapping[str, Any]) -> str:
    return f"""
    <p><b>Plafond</b> conserve les poids d’origine aussi fidèlement que possible sous la limite
    de {_number(c["max_weight"])} par action, à capital entièrement investi. Les trois variantes
    suivantes ajoutent chacune une seule pénalité à cette règle.</p>
    <p><b>Concentration</b> pénalise la somme des poids au carré (HHI).
    <b>Corrélation brute</b> compare les rendements des actions deux à deux.
    <b>Corrélation active</b> compare leurs écarts de rendement au SPY, séance par séance.
    Les deux calculs utilisent les mêmes dates avant la décision. Seules les corrélations
    positives supérieures au seuil s de {_number(c["threshold"])} sont pénalisées.</p>
    <p><b>Diversifié</b> minimise la somme des écarts quadratiques aux poids d’origine,
    augmentée des trois pénalités. Les coefficients sont {_number(c["concentration"], False)}
    pour le HHI, {_number(c["raw"], False)} pour la corrélation brute et
    {_number(c["active"], False)} pour la corrélation active. Pour chaque corrélation ρ
    dépassant s, la pénalité de la paire vaut ((ρ − s) / (1 − s))² × (wᵢ + wⱼ)².
    Chaque paire compte une seule fois. Avec moins de {c["minimum"]} variations communes,
    la règle revient aux poids égaux.</p>"""


def _method(c: Mapping[str, Any]) -> str:
    sources = " et ".join(escape(name) for name in c["sources"])
    diversified = c.get("study") == "diversification"
    labels = _DIVERSIFICATION_STATUS if diversified else _STATUS
    counts = " · ".join(
        f"{label} ({c['status_counts'].get(key, 0)})" for key, label in labels.items()
    )
    realized = "Mois réalisés · Diversifié" if diversified else "Mois réalisés"
    return f"""
    <details><summary>Construction, coûts et limites</summary>
    {_penalty_method(c) if diversified else ""}
    <p>Les titres proviennent des sélections mensuelles de {sources}.
    La fenêtre couvre jusqu’à {c["lookback"]} variations en dollars. Elle se termine
    à la séance précédant le signal. La règle Sharpe rapproche les rendements moyens
    estimés de la moyenne des titres à hauteur de {_number(c["mean_shrinkage"])} et emploie
    la covariance de Ledoit–Wolf. Le poids est plafonné à {_number(c["max_weight"])}
    par action dans l’optimisation, sans levier.</p>
    <p>Si aucun rendement excédentaire estimé n’est positif, la règle Sharpe minimise la variance.
    Si l’historique est inférieur à {c["minimum"]} séances, elle utilise des poids égaux.
    Le taux sans risque annuel vaut 2 %. Le ratio de Sharpe publié divise le rendement
    annualisé composé diminué de ce taux par la volatilité annualisée.</p>
    <p><b>{realized}</b> · {counts}</p>
    <p>Les rendements incluent {c["cost_bps"]:g} points de base par unité de rotation,
    hors transferts entre poches et frais de transaction des ETF. Les indicateurs utilisent
    les clôtures quotidiennes. Les séances estimées signalent une valorisation au dernier
    cours connu. La conversion en euros utilise le dernier taux BCE disponible.</p>
    <p class="note">Composition {escape(c["composition_id"][:12])} · Recherche rétrospective,
    sans modification des stratégies publiées.</p></details>"""


def _risk_view(c: Mapping[str, Any]) -> str:
    risk = c.get("risk")
    if not risk:
        return ""
    rows = [
        [
            r["strategy"],
            _number(r["max_weight"]),
            _number(r["effective_count"], False),
            _number(r["hhi"], False),
            _number(r["raw_exposure"], False),
            _number(r["active_exposure"], False),
        ]
        for r in risk
    ]
    headers = [
        "Pondération",
        "Poids maximal moyen",
        "Titres effectifs",
        "HHI",
        "Paires brutes",
        "Paires actives",
    ]
    return f"""
    <details><summary>Concentration et corrélations à la décision</summary>
    <p>Ces moyennes concernent les {c["months"]} mois clos de la poche AlphaRank,
    indépendamment des filtres. Un nombre effectif plus élevé indique une répartition
    plus uniforme. Il correspond à l’inverse du HHI calculé chaque mois.</p>
    {_table(headers, rows, "Risques moyens à la décision", focus="Diversifié")}
    <p class="note">Les deux dernières colonnes mesurent l’exposition aux paires fortement
    corrélées sur les {risk[0]["pair_months"]} mois suffisamment documentés.
    Elles donnent la somme des pénalités de chaque paire avant application des coefficients.
    Un score plus bas indique une exposition moindre.</p></details>"""


def _panel(c: Mapping[str, Any], pending: str, link: str) -> str:
    start = date.fromisoformat(c["start"]).strftime("%d/%m/%Y")
    end = date.fromisoformat(c["end"]).strftime("%d/%m/%Y")
    if c.get("study") == "diversification":
        title = "Diversifier la sélection Legacy et Boosting"
        intro = """Comparez <b>Diversifié</b> à <b>Plafond</b> pour mesurer l’effet combiné des
        pénalités. Les lignes Concentration, Corrélation brute et Corrélation active isolent
        chacune un effet sous le même plafond. Les actions candidates restent identiques."""
    else:
        title = "Mêmes actions, trois façons de les pondérer"
        intro = """Pour chaque mois, les trois règles partent de la même sélection. On compare les poids
        d’origine, les poids égaux par action et les poids qui visent le meilleur ratio de Sharpe estimé."""
    return f"""
    <section id="selection-comparison" aria-label="Comparaison des pondérations">
    <div class="stamp">ALPHARANK &nbsp; / &nbsp; RECHERCHE &nbsp; · &nbsp; {c["months"]} MOIS</div>
    <h1>{title}</h1>
    <p>{intro}</p>
    <p class="note">Clôture de départ du {start} · Dernière clôture réalisée du {end}</p>
    <p class="warn">Le panier de {_month(pending)} reste une cible. Ses performances
    sont exclues des résultats présentés ici.</p>
    <div class="filters">
    {_selector("scope", "Portefeuille", _SCOPES)}
    {_selector("currency", "Devise", _CURRENCIES)}
    {_selector("period", "Période", _PERIODS)}
    </div>
    <p><b>40/40/20</b> · 40 % AlphaRank, 40 % S&amp;P 500 via SPY et 20 % Europe via VGK.
    <b>AlphaRank</b> désigne la poche active seule. SPY inclut les dividendes réinvestis.</p>
    <div id="selection-metrics" aria-live="polite"></div>
    <p class="note">Origine répartit la poche active à parts égales entre les deux stratégies.
    Origine consolidée conserve les mêmes poids et compense les transactions opposées sur
    un même titre avant de calculer les frais. Le tiret indique une valeur indisponible.</p>
    {_method(c)}
    {_risk_view(c)}
    <details><summary>Rendements par année sur l’historique complet</summary>
    <p class="note">La devise et le portefeuille suivent les sélecteurs ci-dessus.</p>
    <div id="selection-annual"></div></details>
    <h2>Poids des actions à l’entrée du mois</h2>
    <p>Les poids sont exprimés en pourcentage de la poche AlphaRank uniquement.
    Une action retenue par deux stratégies figure sur une seule ligne. Les titres de poids nul restent visibles.</p>
    {_basket_templates(c, pending)}
    <p><a href="{escape(link)}">Consulter le rapport complet des stratégies sources ↓</a></p>
    {_performance_templates(c)}
    </section><script>{_SCRIPT}</script>"""


def _check_calendar(data: AnalysisDataset, comparison: Mapping[str, Any]) -> None:
    sessions = data.ledgers["history"]["valuation_date"]
    first, last = sessions.min(), sessions.max()
    if not isinstance(first, date) or not isinstance(last, date):
        raise ValueError("Expected dated daily source observations.")
    expected = {
        "composition_id": data.payload["lineage"]["composition_id"],
        "start": first.isoformat(),
        "end": last.isoformat(),
        "months": data.payload["calendar"]["months"],
    }
    for key, value in expected.items():
        if comparison[key] != value:
            raise ValueError(f"Comparison {key} does not match the selected source report.")


def _source_panels(report: bytes) -> tuple[str, str]:
    """Recover only extra styles and pre-app sections of the verified source."""
    boundary = report.find(b'<div id="app">')
    head, body, panels = report[:boundary].decode("utf-8").partition("<body>")
    if boundary < 0 or not body:
        raise ValueError("Source report lacks the expected React boundary.")
    if not panels.strip():
        return "", ""
    styles = head.partition("</style>")[2].partition("</head>")[0]
    return styles, (
        '<details id="selection-source"><summary>Analyses antérieures du portefeuille '
        "d’origine · calendrier distinct, décembre provisoire inclus</summary>"
        f"{panels}</details>"
    )


def _render_base(
    source: Path,
    catalog: Mapping[str, Any],
    payload: dict[str, Any],
    sealed_html: bytes,
) -> str:
    """Retain a newer embedded UI when the installed renderer predates offline archives."""
    renderer: Callable[..., str] = render_performance_report_html
    archived = {
        row["id"]: source / row["report"]["path"]
        for row in catalog["entries"]
        if row["id"] != catalog["default_version_id"]
    }
    styles, panels = _source_panels(sealed_html)
    if "offline_versions" in signature(renderer).parameters:
        read_packed = getattr(dataset_reader, "read_packed_performance_payload")
        versions = {key: read_packed(path) for key, path in archived.items()}
        analysis = payload["analysis"] | {"offline_versions": list(versions)}
        page = renderer(payload | {"analysis": analysis}, offline_versions=versions)
    elif "offline_versions" in payload["analysis"]:
        # These are the exact bytes verified by load_analysis_collection. Regenerating
        # them with the older bundle would remove all client-side version controls.
        if set(payload["analysis"]["offline_versions"]) != set(archived):
            raise ValueError("Offline version list differs from the verified catalog.")
        if any(f'id="archive-{key}"'.encode() not in sealed_html for key in archived):
            raise ValueError("An embedded version is missing from the verified report.")
        page = (
            sealed_html[: sealed_html.index(b"<body>") + len(b"<body>")]
            + sealed_html[sealed_html.index(b'<div id="app">') :]
        ).decode("utf-8")
        styles = ""
    else:
        page = renderer(payload)
    page = page.replace("</head>", f"{styles}<style>{_STYLE}</style></head>", 1)
    return page.replace("<body>", f"<body>{panels}", 1)


def _save_report(
    output_dir: Path,
    report_html: str,
    data: AnalysisDataset,
    source_dir: Path,
    generated_at_utc: datetime,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    report = output_dir / _REPORT
    report.write_text(report_html, encoding="utf-8")
    # Keep the original byte representation, including gap and reconciliation evidence.
    manifest = json.loads((source_dir / "analysis_manifest.json").read_text(encoding="utf-8"))
    for item in [*manifest["ledgers"].values(), *manifest["audit_artifacts"].values()]:
        name = item["path"]
        if Path(name).name != name or not name.endswith(".parquet"):
            raise ValueError(f"Invalid source ledger filename: {name}")
        shutil.copyfile(source_dir / name, output_dir / name)
        if sha256_path(output_dir / name) != item["sha256"]:
            raise ValueError(f"Copied ledger differs from its manifest: {name}")
    _write_manifests(data, report, manifest["ledgers"], generated_at_utc, source_dir / _REPORT)
    return report


def _copy_catalog(source: Path, destination: Path, catalog: dict[str, Any]) -> None:
    for entry in catalog["entries"]:
        if entry["id"] == catalog["default_version_id"]:
            for key in ("report", "analysis_manifest"):
                entry[key]["sha256"] = sha256_path(destination / entry[key]["path"])
    if len(catalog["entries"]) > 1:
        shutil.copytree(source / "versions", destination / "versions")
    (destination / _CATALOG).write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    load_analysis_collection(destination)


def _write_light(output_dir: Path, comparison: Mapping[str, Any], pending: str) -> None:
    link = quote(f"{output_dir.name}/{_REPORT}")
    page = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>AlphaRank · Comparaison des pondérations</title>"
        "<style>body{margin:0;background:#f4f7f9}"
        + _STYLE
        + "</style></head><body>"
        + _panel(comparison, pending, link)
        + "</body></html>"
    )
    with (output_dir.parent / "comparaison.html").open("x", encoding="utf-8") as handle:
        handle.write(page)


def write_selection_report(
    source_dir: Path,
    output_dir: Path,
    comparison: dict[str, Any],
    generated_at_utc: datetime,
) -> Path:
    """Render fractional monthly weights and supplied metrics, preserving archived versions.

    The first close anchors the completed performance window. The final target is pending.
    Return the full report path. Refuse mismatched dates or snapshots and existing outputs.
    """
    source, destination = source_dir.resolve(), output_dir.resolve()
    if destination.exists() or (destination.parent / "comparaison.html").exists():
        raise FileExistsError(f"Selection report destination already in use: {destination}")
    if destination.is_relative_to(source) or destination.parent == source.parent:
        raise ValueError("Use a separate delivery directory to protect the source index.")
    if generated_at_utc.utcoffset() is None:
        raise ValueError("Report generation requires a timezone-aware timestamp.")
    collection = load_analysis_collection(source)
    catalog = collection.metadata
    data = collection.datasets[collection.default_version_id]
    _check_calendar(data, comparison)
    sealed_html = collection.reports[collection.default_version_id]
    del collection
    pending = data.payload["current_portfolio"]["holding_month"]
    section = _panel(comparison, pending, "#app")
    payload = data.payload | {"generated_at_utc": generated_at_utc.isoformat()}
    page = _render_base(source, catalog, payload, sealed_html)
    page = page.replace("<body>", f"<body>{section}", 1)
    report = _save_report(destination, page, data, source, generated_at_utc)
    del page, sealed_html, payload, data
    _copy_catalog(source, destination, catalog)
    _write_light(destination, comparison, pending)
    publish_report_index(report)
    return report
