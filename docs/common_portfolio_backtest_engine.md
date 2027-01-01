# Common Portfolio And Backtest Engine

Last updated: 2026-11-21

This document is the source of truth for the code shared after signal
generation by the Legacy and boosting methodologies.

The complete signal-generation pseudocode, shared liquidity thresholds,
fundamental-data usage, and end-to-end architecture are documented in
[`legacy_boosting_methodology.md`](./legacy_boosting_methodology.md).

## Scope And Separation Of Responsibilities

Signal generation remains methodology-specific:

- Legacy ranks relative-price EMA ratios, applies fundamental and sector
  filters, tunes annually, and combines four Optuna tracks;
- boosting fits leakage-aware models and emits out-of-sample scores,
  probabilities, and optional risk forecasts.

Once a methodology has emitted a finalized monthly basket, both paths use
`src/alpharank/portfolio/` for holdings validation, allocation primitives,
monthly simulation, performance statistics, calendar alignment, and standard
audit artifacts.

The shared package is deliberately independent from XGBoost, Optuna, SHAP, and
the Legacy strategy classes.

## Completed-Month Contract

The raw immutable snapshot may contain the current partial month. That month is
freshness evidence, not a realized period. Legacy truncates price inputs to the
last completed decision month before signal construction. Boosting keeps the
same completed decision month available for scoring, but nulls every target
whose end month is later than the cutoff. The common adapter then admits only
rows with both a stock and benchmark one-month return.

The common replay must therefore end at the same completed holding month for
Legacy, Boosting, and SPY. A partial current-month return is a hard failure, not
an extra observation.

## Package Layout

```text
src/alpharank/portfolio/
├── contracts.py       # canonical holdings and monthly schemas
├── allocation.py      # top-N, equal/risk weights, turnover
├── simulation.py      # gross/net returns, costs, benchmark comparison
├── performance.py     # CAGR, Sharpe, drawdown, annual returns
├── attribution.py     # exact security/month/year CAGR attribution
├── optimizers/        # consolidate nominations and weight securities before simulation
├── risk/              # concentration, raw and benchmark-relative correlations
├── composition/
│   ├── monthly.py     # monthly equal-weight combinations
│   ├── sleeves.py     # mix simulated paths with drifting sleeve weights
│   └── frontiers.py   # constrained grid and profiles
├── daily/             # ledgers, dated windows, daily frontiers and offline calculations
├── comparison.py      # explicit common-calendar alignment
├── lineage.py         # input-snapshot hash comparison and fail-closed gate
├── artifacts.py       # standard parquet/csv/json audit outputs
└── adapters/
    ├── legacy.py      # finalized Legacy baskets -> common holdings
    └── boosting.py    # OOS boosting scores -> common holdings
```

Use [optimizers](../src/alpharank/portfolio/optimizers/README.md) to limit
a security’s total target weight across selections. Use
[composition](../src/alpharank/portfolio/composition/README.md) to combine
already simulated sleeves. The latter preserves each sleeve’s internal costs
and assumes no cross-sleeve order netting. `portfolio.combinations`,
`portfolio.daily.combinations` and `portfolio.frontiers` retain the original
imports for `composition.monthly`, `composition.sleeves` and
`composition.frontiers` respectively. `daily/frontiers.py` adapts the grid
to exact date windows.

Compatibility modules such as `alpharank.backtest.portfolio`,
`alpharank.backtest.kpis`, `alpharank.strategy.analytics`, and
`alpharank.multihorizon.trading` remain public, but their shared calculations
now delegate to this package.

## Canonical Holdings Contract

Every row represents one security selected at decision month `t` for the next
holding month `t+1`.

Required columns:

| Column | Meaning |
| --- | --- |
| `strategy` | Stable strategy identifier |
| `decision_month` | Month whose end-of-month information produced the signal |
| `holding_month` | Exactly `decision_month + 1 month` |
| `ticker` | Security identifier |
| `target_weight` | Long-only target weight; sums to one per strategy/month |
| `realized_return` | Security return realized during the holding month |
| `benchmark_return` | S&P 500 return over the same holding month |

Optional but recommended fields are `score`, `selection_rank`, `sector`, model
votes, calibrated probability, and predicted risk.

La politique R&D `boosting_sector_champions_top5_v1` ne modifie ni le modèle ni
ses scores. À chaque clôture de décision, elle joint uniquement la dernière
classification dont `max(observed_at, effective_at)` est antérieur ou égal à
la clôture, exclut avec audit les candidats non classés, puis parcourt le score
décroissant et retient au plus un nom par secteur jusqu'à cinq positions. Si
cinq secteurs distincts ne sont pas disponibles, le mois est bloqué ; aucune
classification actuelle ni relâchement implicite ne remplit le manque.
Les cinq positions ont chacune un poids cible de 20 % au rééquilibrage ; les
cinq secteurs choisis peuvent changer d'un mois à l'autre. La règle s'applique
aux deux variantes sectorielles Boosting, native et filtrée par tendance.

Les 11 secteurs autorisés par le
[mapping SIC SEC → AlphaRank](../configs/data_contracts/sec_sic_sector_taxonomy_v1.json)
sont `Basic Materials`, `Communication Services`, `Consumer Cyclical`,
`Consumer Defensive`, `Energy`, `Financial Services`, `Healthcare`,
`Industrials`, `Real Estate`, `Technology` et `Utilities`. Ce sont les libellés
exacts des artefacts : cette taxonomie de recherche n'est pas GICS. Pour la
release historique, le SIC n'est utilisable qu'à partir de l'acceptation du
dépôt annuel SEC qui le porte.

The validator rejects duplicate ticker/month rows, negative or non-finite
weights, weights that do not sum to one, and any holding month that is not
exactly one month after the decision month.

New simulations additionally require `feature_max_asof_at`,
`signal_cutoff_at`, `execution_at`, `first_return_observation_at` and
`holding_return_end_at`. Their strict order is feature availability at or before
the signal, then signal before execution, then the first return observation
strictly after execution, with the return ending inside `holding_month`.
Terminal returns resolved from an event must identify an event effective inside
that same holding interval. `causal_timing_policy="legacy_month_only"` is an
explicit reproduction escape hatch for the immutable `v1-audited-biased`
baseline; it is not admissible for promotion of a corrected methodology.

The reviewed terminal registry has two separate jobs. A
`terminal_consideration` record values a position that was validly opened
before an event; a `post_terminal_entry_block` record only rejects a new order
after primary trading ended and deliberately contains no shareholder value.
The v2 registry is a hash-bound delta over v1 and adds RX, TSS, TWTR and ABMD,
the four impossible fills exposed when the Legacy SEC/PE eligibility gate was
removed. These corporate-action records protect execution realism; they are
not SEC fundamental features and never enter a model score.

## Canonical Monthly Contract

The common simulator writes one row per strategy and holding month:

- `gross_return`: weighted realized stock return before trading costs;
- `turnover`: `0.5 * sum(abs(current_weight - previous_weight))`; the first
  invested month has turnover `1.0`;
- `transaction_cost`: `turnover * transaction_cost_bps / 10_000`;
- `net_return`: `gross_return - transaction_cost`;
- `benchmark_return`: S&P 500 total return on the same month;
- `active_return`: `net_return - benchmark_return`;
- `relative_return`: `(1 + net_return) / (1 + benchmark_return) - 1`;
- `n_positions` and concentration diagnostics.

Legacy production uses zero transaction cost to reproduce the published
historical convention. Alpha risk research currently uses 10 bps times
turnover and keeps gross and net returns separately.

### Convention de clôture approuvée le 2026-08-20

La convention économique AlphaRank est l'achat simulé à la clôture de référence
et le rendement mensuel de clôture ajustée à clôture ajustée. La variante
`next_session_open_v1`, ajoutée pendant l'audit `LEG-003`, reste un test de
sensibilité utile mais ne remplace pas la série canonique.

Le runtime identifie cette convention par
`reference_close_adjusted_close_v1`. `scripts/run_legacy.py` la fige dans
`run_config.canonical_execution_policy` et déclare séparément
`next_session_open_v1` sous `mandatory_execution_sensitivities`. Le rapport
versionné `execution_return_bridge.parquet`, accompagné de
`execution_return_policy.json`, ne peut être écrit que si les deux séries
partagent exactement titres, mois, poids et barème de coûts. Les replays `v2`
déjà scellés continuent d'accepter explicitement l'ancienne politique.

Le diagnostic du snapshot `9a2058c9…425ad`, sur les 180 mois réalisés d'août
2011 à juillet 2026 et avec 10 points de base multipliés par le turnover pour
les trois stratégies investissables, mesure un écart de CAGR clôture moins
prochaine ouverture de `+2,87` points pour Boosting Top 5, `+2,08` points pour
Boosting Top 10 et `+1,08` point pour Legacy. Il s'agit de l'effet composé de
petits écarts répétés à la frontière des mois, pas d'un rendement ajouté en une
seule journée.

Ces chiffres sont diagnostiques tant que `LIVE-022` n'a pas séparé l'ancien et
le nouveau titre portant le symbole SNDK. Le rapport exploratoire correspondant
est conservé sous
`outputs/production_refresh_20260820/execution_close_runtime_v2/`.
Son manifeste rapproche 540 lignes sur trois stratégies et 180 mois, avec
`sensitivity_is_canonical=false`; il reste non publiable jusqu'au replay SNDK.

### Ordres figés avant l'ouverture du replay commun v2 (`METH-012`)

`scripts/replay/build_common_v2_replay.py` fige les titres et les poids de
Legacy et de chaque Top-N Boosting avant de consulter les cotations et les
suspensions d'ouverture. Il garde le rang Boosting et contrôle la première
séance du mois selon les dates du SPY. La suspension doit être effective et
rendue publique avant l'heure de cette ouverture pour motiver un refus.

Le journal `opening_execution_journal.parquet` conserve les intentions, la
date et l'heure de l'ouverture prévue, le cours brut disponible et le motif
du résultat. Son reçu hashé distingue un blocage d'exécution d'un journal
entièrement observable. Une ouverture absente ou inexploitable ou un refus
empêche de calculer la performance du replay. Aucun titre de remplacement
ni poids modifié ne peut entrer à partir de ces données d'exécution. Les
exécutions valorisées sont rapprochées des intentions et des cours d'ouverture.

Le lot consomme le panier Legacy v2 fourni, avec son filtre d'appartenance
au mois de détention. Il ne reconstruit pas l'heure d'annonce de cette
appartenance et ne réapprend pas le modèle. Le rendement de la première
ouverture à la dernière clôture du mois reste la convention du v2 existant.

### Détention entre ouvertures de rééquilibrage (`METH-013`)

Dans le replay commun v2, `--holding-return-policy rebalance_open_to_rebalance_open_v1`
valorise Legacy, Boosting et SPY entre les premières ouvertures des mois de
détention consécutifs. La dernière clôture du mois de décision fixe la borne des
signaux. L'ouverture est ajustée par le rapport `adjusted_close / close` pour
mesurer le rendement total. Les titres sortants restent exposés jusqu'au
rééquilibrage suivant, y compris la variation entre clôture et ouverture.

Les ordres conservent la règle `METH-012`. Les frais sont un débit à l'ouverture
avant réinvestissement, avec `net = (1 - frais) × (1 + brut) - 1`. Les poids
sortants dérivent jusqu'au prix de rééquilibrage, et la comptabilité utilise le
même turnover unidirectionnel et le même barème qu'en v2. SPY n'a pas de frais
d'ordre simulés. L'attribution du moteur commun rapproche la performance nette
de cette convention. La série reste marquée au prix de rééquilibrage sans
liquidation de fin de test fictive.

Le journal `rebalance_valuation_journal.parquet` conserve les deux bornes,
les cours d'ouverture et le statut de chaque intention. Le dernier mois reste
en attente quand l'ouverture suivante du SPY manque. Le moteur bloque un trou
intérieur et un titre sélectionné sans marque de sortie exploitable. Une
contrepartie cash revue, effective entre les deux séances et publiée avant la
borne de sortie, est rapportée au prix brut d'entrée puis portée en cash. Les
échanges de titres sans résolution à la nouvelle borne et les événements
effectifs à une borne dont l'heure reste inconnue bloquent le calcul.

Le mode précédent conserve sa fenêtre jusqu'à clôture et sa convention de
frais. Ce candidat de recherche ne change pas le portefeuille de production.

#### Cash des ordres non exécutés en recherche (`METH-025`)

Le scénario `unfilled_new_positions_cash_v1` conserve les intentions et
laisse en cash la part des nouvelles positions dont l'achat ne peut être
simulé à l'ouverture. La ligne `__CASH__` est valorisée à 0 % sur les mêmes
bornes SPY. Elle porte son poids et aucune heure ou cotation de transaction.
Le moteur calcule le turnover et les frais sur les positions et le cash
effectifs. Un achat refusé ne génère pas de frais d'achat, les autres poids
sont conservés et les mesures de concentration excluent le cash.

Une position déjà détenue ne peut entrer dans cette règle de cash. Un cas
terminal utilise uniquement la preuve ou l'hypothèse versionnée de la mart
de recherche. L'overlay doit couvrir les clés de sortie indisponibles
exactement et ne modifie aucun cours. La série de ce scénario porte un
statut estimé et le moteur strict conserve son verdict.
[Preuve METH-025](research/sequence_research_20261203.md#rejeu-cash-et-sorties-terminales-meth-025).

#### Contreparties en actions et en cash (`METH-019`)

L'option `--reviewed-successor-openings` s'ajoute à la convention
`rebalance_open_to_rebalance_open_v1`. Le registre revu lie les termes de
l'opération à son hash, au successeur, à la date exacte de rééquilibrage et
à l'ouverture brute en USD par action contemporaine. Le moteur vérifie le
cours et le volume dans la source prix du snapshot scellé. Il inscrit le
prix observé, la part en actions et la part en espèces dans le journal. Les
ouvertures absentes ou divergentes laissent une valorisation bloquante.

Le rendement rapporte les actions reçues, valorisées à cette ouverture,
et le cash acquis au cours brut d'entrée du prédécesseur. Les distributions
explicites revues sont comptées une seule fois dans le cash. À l'ouverture
du rééquilibrage, les actions reçues s'agrègent aux positions directes du
successeur et les espèces rejoignent le cash avant le calcul du turnover.
Le mode cash seul reste celui du replay sans cette option. Les observations
revues couvrent KRFT → KHC et ESRX → CI. ECA reste bloqué. Le dossier daté
contient les sources et les hashes de `DATA-058`.
[Audit des ouvertures de sortie](research/sector_champion_full_backtest_20261109.md)

### Largeur et rétention en rang (`METH-016`)

Dans ce même replay candidat, `--top-n 10 20 --rank-buffer 5` compare, pour
chaque largeur, le Top K Boosting natif et une variante équipondérée. La
variante conserve les lignes du portefeuille précédent qui restent dans les
K + 5 premiers rangs de l'univers admissible du mois, puis complète avec les
meilleurs rangs restants. La première décision démarre sur le Top K.
Le journal et les frais utilisent les mêmes dates et les mêmes conventions
pour toutes les variantes. Le seuil est enregistré dans le manifeste. La
comparaison économique sur historique qualifié relève de `METH-020`.

Sur les 20 décisions de janvier 2025 à août 2026 du candidat archivé en
octobre, le tampon +5 conserve les sélections natives à l'identique et fait
passer les nouvelles entrées de 70 à 44 en Top 10 et de 118 à 99 en Top 20.
Le comptage exclut la formation du premier panier. Il mesure les entrées
de titres, indépendamment des poids dérivés et des frais.

## Allocation sur une union de sélections mensuelles (`METH-026`)

`portfolio.optimizers.allocate_union` accepte un dictionnaire de sélections
nommées et conserve uniquement les trois colonnes de nomination. Les dates
sont des `Date` au premier du mois. La détention suit la décision d’un mois.
Une source fournit uniquement ses titres retenus, sur le même calendrier que
les autres. Une clé dupliquée dans une source est refusée. Une clé commune
à plusieurs sources produit une seule candidature avec la liste des origines.
Les identités doivent être résolues en amont sur une même version des données.

```python
from alpharank.portfolio.optimizers import allocate_union, realize_targets

allocation = allocate_union(
    {"first": first_selection, "second": second_selection},
    adjusted_prices,  # date, ticker, adjusted_close
    market_sessions,  # série Date incluant la séance suivante
)
historical = allocation.targets.filter(pl.col("holding_month") <= last_completed_month)
holdings = realize_targets(historical, observed_outcomes)
```

Le calendrier officiel fourni fixe la dernière séance de chaque mois. Une
séance du mois suivant atteste la fin du mois dans le calendrier. La clôture
du signal est contrôlée, mais l’estimation s’arrête à la séance précédente.
La fenêtre contient au plus 252 variations quotidiennes simples en devise de
cotation. Si un cours manque, les deux variations adjacentes sont exclues
pour tout le panier. Aucune interpolation. Avec moins de 63 observations
communes, la règle équipondère les titres et inscrit `equal_short_history`.

Le modèle ramène chaque moyenne de rendements à 75 % vers la moyenne des
titres. La covariance utilise [Ledoit-Wolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html).
Le taux de référence annuel de 2 % est converti en taux composé par séance
sur 252 séances. Le portefeuille est investi à 100 %, sans vente à découvert
ni levier. Par défaut, le poids individuel est plafonné à 10 % de la poche
active. Le paramètre `max_weight` de `SharpeConfig` et de `DiversificationRule`
est une fraction comprise entre 0 exclu et 1 inclus. Avec N titres, un plafond
inférieur à 1/N bloque la décision, même si l’historique est court.

Pour rejouer le comparatif, `SelectionStudy(...).run(max_weight=0.12, diversify=True)`
ou `--max-weight 0.12 --diversify` fixe le même plafond à 12 % pour Sharpe et
les cinq variantes de risque. Chaque titre est consolidé entre sources avant
application du plafond. Les témoins d’origine et équipondéré sont conservés.
Le manifeste et le rapport indiquent la valeur appliquée.

Pour une prime estimée positive réalisable, le maximiseur du rapport entre
prime moyenne et volatilité est obtenu par minimisation quadratique de la
variance à prime fixée. Les bornes portent sur le poids normalisé de chaque
titre. Le solveur vérifie les contraintes et la condition d’optimalité du
premier ordre. Si aucune prime positive n’est réalisable, la règle utilise
la variance minimale sous les mêmes bornes et inscrit `minimum_variance`.
Un échec numérique bloque le calcul. Le Sharpe anticipé utilise la moyenne
arithmétique. Le Sharpe publié conserve la convention du moteur sur le CAGR.

`candidates` conserve aussi les poids nuls. `targets` ne contient que les
poids investis. `audit` enregistre le nombre de candidats et de positions,
les bornes de la fenêtre utilisée, son effectif, la règle appliquée et le
Sharpe anticipé si calculable. Les rendements observés restent séparés de
la décision. La jointure tardive exige un seul rendement observé par clé
et refuse tout rendement sélectionné manquant. Les coûts sont calculés
ensuite par le simulateur commun. La méthode ne modifie aucun signal source.

## Benchmark Contract

Performance comparisons use one explicit benchmark convention:

- identifier: `spy_total_return_adjusted_close`;
- label: `SPY total return`;
- source column: `adjusted_close`;
- distributions: included through the adjusted-price series.

`SP500` in older `legacy_monthly_returns_*.parquet` files is a price-return
series calculated from `close`. It is retained only as part of the frozen
Legacy signal/replay history. It must not be used as the standard performance
benchmark and must be described as `SPY price return` when audited.

`src/alpharank/portfolio/benchmark.py` is the only shared constructor for
monthly benchmark returns. New common artifacts record benchmark id, label,
price column and distribution treatment in `<prefix>_calendar.json`.

For a standalone Legacy performance query, use the latest validated Legacy
run and rebuild its common replay with:

```bash
./.venv/bin/python scripts/build_legacy_common_replay.py \
  --run-dir outputs/2026-07-27/runs/20260727_221253 \
  --output-dir outputs/common_portfolio_replays/legacy_20260727_221253_spy_total_return
```

For a Legacy/Boosting comparison, use the Legacy replay attached to the exact
same snapshot as Boosting, even if a newer standalone Legacy replay exists.
The UI and report must show both snapshot ids instead of using an unqualified
`Legacy` label.

If a Legacy holding has no realized return, the historical convention is
preserved: the missing name is excluded from that month's performance and the
remaining available weights are renormalized. The target holdings themselves
are not rewritten. A month with no available return is rejected.

## Performance Convention

Comparisons between Alpha, Legacy, and SPY use one convention:

- CAGR compounds monthly returns using `months / 12` as elapsed years;
- annualized volatility is monthly sample standard deviation times `sqrt(12)`;
- Sharpe is `(CAGR - risk_free_rate) / annualized_volatility`;
- max drawdown is computed on the compounded wealth curve;
- worst year uses complete January-to-December years only;
- partial boundary years remain visible in annual tables but cannot become the
  reported worst full calendar year.

The older arithmetic Sharpe remains available only through the explicit
`sharpe_convention="arithmetic"` compatibility option. New Alpha/Legacy/SPY
comparisons must use the Legacy convention.

`advanced_performance_statistics()` étend la même base canonique avec Sortino,
Calmar, information ratio, beta, alpha, corrélation, taux de surperformance du
benchmark, VaR/CVaR historique, Omega et capture haussière/baissière. Il expose
également :

- `annualized_excess_return`, défini comme le CAGR de la stratégie moins le CAGR
  du benchmark sur le même calendrier ;
- `tracking_error`, écart-type échantillon des rendements mensuels actifs
  multiplié par `sqrt(12)` ;
- `skewness` et `excess_kurtosis`, moments centrés de population des rendements
  mensuels, la kurtosis étant exprimée relativement à la loi normale.

Sans benchmark, les deux premières métriques restent explicitement `NaN`. Les
consommateurs utilisent cette fonction commune et ne réimplémentent aucun KPI.

`portfolio_period_statistics()` ajoute aux mêmes métriques les mesures
opérationnelles de la fenêtre : turnover, coûts, nombre de positions et
concentrations maximales. `subperiod_portfolio_metric_grid()` applique cette
fonction à chaque couple inclusif de mois sur le calendrier commun. L’archive
mensuelle du rapport sélectionne ces valeurs pré-calculées. Pour les dates
libres, les [modules du moteur quotidien](../src/alpharank/portfolio/daily/README.md)
calculent les vues dans le navigateur à partir des données scellées. Les
[tests de parité](../tests/unit/reporting/test_daily_analysis_service.py)
les comparent à Python. Les filtres et les matrices sont décrits dans le
[standard du rapport](performance_reporting_standard.md).

`equal_weight_strategy_combination_grid()` construit toutes les combinaisons
non vides d'au plus dix poches de stratégie sur leur calendrier commun. Le
rendement mensuel d'une combinaison est la moyenne arithmétique des
`net_return` de ses poches, ce qui représente une équipondération rétablie à
chaque mois. Les frais propres aux stratégies sont donc inclus ; aucun frais
additionnel entre poches n'est imputé. La fonction appelle
`advanced_performance_statistics()` pour chaque combinaison et chaque fenêtre
annuelle. L’archive mensuelle utilise ces KPI pré-calculés. Le même résultat contient la matrice de corrélation de
Pearson des rendements mensuels de chaque poche sur chaque fenêtre. Une
corrélation est indéfinie et publiée comme `null` si une série n'a pas de
variance ; elle n'est jamais calculée sur les richesses cumulées.

### Risque de perte face au SPY

Pour évaluer l’[objectif économique](research_governance.md#objectif-économique),
aligner les clôtures, la devise et la fréquence du portefeuille et du SPY total
return (`adjusted_close`). Préciser les frais inclus et l’exécution simulée.
Exprimer l’avance en points de CAGR net avec `annualized_excess_return`.

| Mesure | Portefeuille et SPY séparément | Comparaison au SPY |
| --- | --- | --- |
| Drawdown maximal | Pour chaque capital cumulé `W` en base 1, minimum de `W(t) / max(W jusqu’à t) − 1`, capital initial inclus. Dater le sommet, le creux et le retour au sommet s’il a eu lieu. | Donner l’écart signé des deux drawdowns maximaux en points. Pour mesurer la baisse relative, appliquer aussi la formule à la richesse relative `W(portefeuille) / W(SPY)`. |
| Pire mois et pire année | Minimum des rendements composés par mois civil complet puis, séparément, par année civile complète. Dater chaque minimum. | Pour chaque horizon, prendre le minimum de `rendement portefeuille − rendement SPY` sur les **mêmes périodes**. Dater ce minimum et donner les deux rendements correspondants. |
| Corrélation | Pour un mix, comparer les rendements des poches entre elles. | Calculer le coefficient de Pearson des rendements synchronisés avec le SPY. Distinguer la corrélation entre les rendements actifs des poches, chacun diminué du rendement du SPY. |

Un drawdown de −25 % contre −20 % donne un écart de −5 points. Les creux
peuvent survenir à des dates différentes. Pour le pire mois relatif, soustraire
les deux pires mois pris séparément serait une erreur. Un mois à +2 % face
à +9 % peut être le pire écart (−7 points) malgré un gain en capital.

Exclure les périodes de bord incomplètes des minima calendaires. Signaler toute
période complète non mesurable et laisser le minimum concerné indisponible.
Un drawdown aux clôtures mensuelles peut manquer un creux intramensuel.

#### Épisodes et minima datés (`REPORT-038`)

Sur la fenêtre du [rapport](performance_reporting_standard.md#kpi-et-filtres-temporels),
chaque série, SPY et portefeuille composé compris, expose un bloc `loss_risk`.
Les rendements et les écarts sont stockés en fractions. Un écart de `−0,05`
s’affiche comme −5 points. Le calcul concerne uniquement les séries affichables
et laisse la grille des frontières et ses critères de sélection inchangés.

- Les courbes `drawdown` et `relative_drawdown` des points partent du capital
  initial à la clôture d’ancrage. `max_drawdown_gap` soustrait le drawdown
  maximal de SPY à celui du portefeuille. `max_relative_drawdown` mesure la
  baisse maximale du ratio des capitaux depuis son propre sommet.
- Pour chaque courbe, conserver l’épisode le plus profond et le plus long
  séparément. Dater le dernier sommet avant la baisse, le premier creux le
  plus bas puis le premier retour au niveau du sommet ou au-dessus. La durée
  totale court du sommet au retour, ou à la dernière clôture si l’épisode
  reste ouvert. Dans ce dernier cas la durée est un minimum observé, la date
  de récupération et le délai creux–retour restent à `null`. Les
  durées sont en jours calendaires. En cas d’égalité, retenir le premier
  épisode. Une série sans baisse a un maximum nul et aucun épisode.
- Une lacune invalide les statistiques des deux courbes sur la fenêtre.
  Les points de drawdown restent indisponibles dès cette lacune car un sommet
  peut manquer. La richesse relative redevient calculable si l’ancre et les
  deux clôtures du jour sont connues. SPY doit rester strictement positif.
- Pour chaque mois civil, année civile et fenêtre glissante de douze mois
  civils complets, calculer les rendements entre la dernière clôture du mois
  précédent et la dernière clôture du mois de fin. Avancer d’un mois pour
  chaque fenêtre glissante. Les dates rendues sont les bornes civiles incluses.
  Une sélection arrêtée avant la fin civile reste partielle.
- Si la fin civile demandée suit la dernière séance observée, la colonne
  `sealed_monthly_return`, répétée chaque jour, ne suffit pas à valider le
  mois. Vérifier le mois de détention, l’ancre du mois précédent et l’accord
  entre la variation du capital SPY, son facteur mensuel à la clôture et son
  rendement scellé. Si seuls des jours de week-end suivent, ce rapprochement
  suffit. Pour une fermeture supplémentaire en semaine, le journalier exige
  aussi que la référence mensuelle scellée porte la même date de clôture
  SPY. Seul son calendrier intervient, aucun rendement ne lui est emprunté.
  Si plus d’un jour de semaine reste sans séance, ou si une preuve manque,
  garder le mois et les horizons se terminant sur ce mois incomplets. La date
  effective et les courbes s’arrêtent toujours à la dernière séance observée.
- Chaque minimum conserve les deux rendements et leur différence aux mêmes
  dates. À égalité, la première période prévaut. La tolérance de comparaison
  des rendements et des profondeurs est `1e-12`. Le nombre de périodes
  attendues inclut celles dont une borne manque. Dans ce cas les deux minima
  de cet horizon sont indisponibles. Un trou intérieur laisse mesurable un
  rendement dont les bornes sont connues, y compris sur douze mois.
- `down_months` compte les mois complets où SPY baisse et donne les moyennes
  arithmétiques des deux rendements et de leur écart sur ces seuls mois.
  Sans mois de baisse, le compte vaut zéro et les moyennes sont indisponibles.
  Sans mois complet ou si une borne mensuelle manque, tout le bilan
  conditionnel reste indisponible.

Les [cas limites](../tests/unit/portfolio/test_loss_risk.py) et la
[parité Python et navigateur](../tests/unit/reporting/test_daily_analysis_service.py)
couvrent notamment les minima décalés, une récupération ouverte, les périodes
partielles, les lacunes et le portefeuille composé.

## Frozen-Basket Price Valuation

`value_frozen_holdings()` values an explicitly frozen strategy/ticker/weight
allocation using `adjusted_close` on exact dates. It is a price-only diagnostic,
not a new monthly simulation or signal. Required prices share SPY's entire
observed calendar; a missing, nonpositive or nonfinite selected price fails
without filling prices, dropping stocks or renormalizing the remaining basket.

The injected entry date fixes the original allocation. For each subperiod,
`drifted_weights_after_returns()` carries that allocation to the subperiod start
before calculating its weighted return. October's 20% weights therefore do not
silently become 20% again in November. Returns are gross of entry/exit costs,
in USD, with no FX or hypothetical rebalance order. Excess return is the
percentage-point difference to SPY; relative wealth is the ratio of wealth
factors, never the ratio of percentage returns.

If the valuation extends past the basket's intended holding month, it must be
labelled hypothetical continued holding. It cannot be presented as the model's
actual next-month performance or spliced into the historical monthly KPI cube.
Hash equality of frozen holdings proves that valuation did not edit them; only
a separate inter-vintage model replay can test historical signal stability.

`frozen_valuation_curves()` projects the same exact returns into daily wealth,
drawdown and relative-wealth paths, including the initial close at wealth 1.
The reported maximum drawdown reuses the frequency-independent field of
`performance_statistics()` with the starting observation included. None of its
monthly annualization fields is exposed for the daily follow-up. The complete
HTML consumes these precomputed paths separately from its historical KPI cube.

## Daily Research Valuation And Free Date Windows (`REPORT-023`)

`alpharank.portfolio.daily` revalues the **sealed monthly baskets** at each
observed adjusted close from their original snapshot, with SPY's explicit
session calendar. This neither reselects securities nor reruns a model. Prices
are not redownloaded or overwritten. Each monthly basket starts at the exact
preceding month-end SPY session, holds its original quantities, and lets weights
drift within the month.

The recorded monthly fee is a fixed debit relative to month-entry capital,
applied at the first holding close. Thus month-end wealth is exactly
`1 + gross_return - transaction_cost`, not
`(1 - transaction_cost) * (1 + gross_return)`. Every observable monthly endpoint
must reconcile to its sealed net return at `1e-12` absolute tolerance; a mismatch
fails, never rescales quotes. This explicitly assigns intramonth timing to the
existing monthly charge; it is not evidence of actual daily trading fills.

Missing daily closes remain null with an exhaustive ticker/date/month audit.
There is no fill, ticker removal, last-quote liquidation, terminal consideration
invented from a monthly number, or return interpolation. The next monthly
capital is still anchored to the sealed monthly ledger, which preserves the
historical baseline but does not make its unobserved intramonth path knowable.
Endpoint return/CAGR can be evaluated when both window bounds are observed;
daily risk statistics require the complete path, and are null otherwise.
Drawdown after a gap remains unknown because the missing peak is unknown.
Such a reconstruction is research-only and not a corrected-method promotion.

An inclusive requested return window `start..end` uses the last observed close
strictly **before** start as its base 1, then every realized return dated inside
the window. Closed-market dates resolve to the available sessions; requested,
effective and anchor dates are all returned. A period filter does not retrain
or read later observations. Annual and cumulative model-card windows retain
these exact bounds; worst year and year-beating-SPY counts exclude partial years.

`PerformanceCalendar` extends the existing canonical statistics rather than
introducing a frontend formula engine. Its defaults preserve all monthly
replay results. Daily analysis explicitly uses 252 sessions for volatility,
downside risk, tracking error, alpha and related ratios, and actual elapsed
calendar days divided by 365.25 for CAGR. Initial capital is included in daily
drawdown. These daily risks need not equal monthly-observation volatility or
drawdown; that is a frequency difference, not historical portfolio/data drift.
For a one-session return window, sample volatility is undefined (`null`), not
zero (`REPORT-026`). Observed endpoint growth and initial-capital drawdown remain
available. Two or more identical returns may legitimately have zero volatility;
the historical single-observation monthly convention is unchanged.

Daily sleeve combinations rebalance **between sleeves monthly**, not between
their securities daily. A price-only frozen follow-up instead uses an explicit
entry-only allocation. Both inherit the sleeves' own costs, without additional
transfer costs or netting duplicate securities. Daily frontiers reuse the
canonical constrained simplex and Pareto/profile selector. An undefined Calmar
on a zero-drawdown short window is omitted, not replaced by infinity. Daily
correlations use same-session returns or active returns versus SPY, never wealth
levels or pairwise deletion of missing observations.

## Sealed Monthly Reference (`REPORT-028`)

`monthly_reference` is an explicit, research-only alternative observation source
when the daily path is incomplete. `build_monthly_reference_ledger()` compounds
the **existing sealed monthly net returns** on actual benchmark month-end
sessions. It keeps the preceding anchor and one endpoint per holding month;
it does not fill, interpolate or create a security price on an absent session.
All strategies retain the same complete monthly calendar and source composition.

The shared observation engine receives the declared frequency: 12 periods/year
for this source, 252 sessions/year for strict daily analysis. CAGR uses actual
calendar elapsed time and drawdown includes initial capital in both modes.
Monthly-observation risks do not measure intramonth troughs; they are not
substitutable for daily risks. The legacy archived KPI cube is preserved rather
than rewritten to match these explicit-calendar conventions. An insufficient
sample still yields null risk, never a false observed zero.

The reporting boundary requires complete calendar months (`start.day == 1`,
end at calendar month-end). A partial selection is rejected, not rounded. A
separate proposal may name only whole months contained in the requested
interval; switching source and adopting those bounds requires explicit action.
Strategy comparison, sleeve composition, correlations and frontiers all use
the same chosen source/frequency. Monthly sleeve rebalance, existing sleeve
costs, maximum 70% and 5%-step frontier weights remain unchanged.

The gap audit stays visible in the monthly reference. It names each missing
ticker/session, affected sealed sleeve/month and target weight. Its source is
the hash-captured report payload, not a live lookup. Old reports without this
captured detail declare it unavailable, not complete. Strict daily gaps and
their unavailable risk remain unchanged.

This fallback inherits archived terminal-return assumptions. It does **not**
resolve cash-versus-stock consideration, a non-traded contingent value right,
or a provider's flat post-delisting row. Reconstructing those economic values
requires a separately sourced policy, revised candidate and reconciliation;
an unchanged monthly reference is not a corrected-method promotion.

### Explicit last-observed-mark scenario (`METH-011`)

`build_daily_ledger(..., valuation_policy="last_observed_mark_v1")` is an
explicit reporting **scenario**, not a correction of observed market data or a
new signal replay. `observed_only` remains the default financial API policy.
Raw prices, snapshot, holdings, target weights, execution and costs are kept.

For each selected security, the scenario starts at its observed month-entry
adjusted close. An absent close carries that security's latest available
adjusted mark from the same holding interval, using only earlier sessions.
Its gross price factor since the previous session is therefore 1 while the
mark is unchanged (simple return 0); other securities still move and portfolio
weights drift. A resumed quote includes the full catch-up move, not a zeroed
return. Costs remain the fixed month-entry cash debit. No future quote, monthly
interpolation, redistribution of weights, missing entry anchor or benchmark
fallback is allowed. Invalid non-positive quotes still fail.

This is **not** evidence that a stopped share was sold, nor that its last quote
is recoverable cash. Cash/stock merger consideration and non-traded CVRs are
not valued by this policy; their sourced correction remains `DATA-048`.
The SIVB bankruptcy/OTC episode is particularly unsuitable for interpreting a
stale mark as liquidation proceeds. The scenario can understate true volatility
and drawdown; its risks and efficient frontiers must be labelled estimated.

Every missing ticker/session retains `mark_date` and `mark_value` (snapshot
adjusted-price units). Ledger rows identify `estimated_close`. Reconciliation
keeps the original sealed return, the scenario `valuation_return`, signed
`return_drift` and `estimated_endpoint` status. A drift is allowed only when the
endpoint itself uses a fallback; an unexplained observed endpoint still fails.
The next month's capital and sleeve combinations compound the **scenario**
`valuation_monthly_return`, never jump back to the sealed result. The original
`sealed_monthly_return` remains a separate audit field. A missing entry anchor
is not carried from a preceding month. No source file is filled or overwritten.

For both policies, worst-year/beat-count summaries exclude partial calendar
years, but not silently missing complete years: `complete_years` counts the
eligible calendar years, `unavailable_years` records missing annual endpoints,
and worst-year/beat statistics are undefined if any eligible year is unavailable.
Defined annual endpoint growth may survive interior gaps; daily risk may not.

## Exact CAGR Attribution

CAGR is nonlinear and cannot be split by adding ordinary percentage-point
contributions. All security, year, and month waterfalls therefore use
`src/alpharank/portfolio/attribution.py` and the following exact contract.

For month `t`, the simulator's simple-return contribution is allocated to each
available security as `effective_weight * realized_return`; unavailable returns
follow the simulator's existing weight-renormalization rule. Transaction costs
are a separate negative component. Those simple contributions must sum to the
month's `net_return` within `1e-12`.

Each simple contribution is then multiplied by
`log1p(net_return_t) / net_return_t`. The resulting components add exactly to
`log1p(net_return_t)`. Over `N` selected months, the annualized additive value
shown by the waterfall is:

```text
component_log_annualized = (12 / N) * sum(component_log_contribution_t)
CAGR = exp(sum(component_log_annualized)) - 1
```

The chart's `Effet composé` bridge is the nonlinear difference between the sum
of annualized log contributions and the final CAGR. The exhaustive table also
shows each component's marginal CAGR impact. For a one-month action drill-down,
the terminal metric is that month's return rather than a misleading annualized
rate. New reports must preserve full precision for these audit rows; rounding
individual components before reconciliation is prohibited.

## Standard Artifacts

`write_common_portfolio_artifacts()` produces:

```text
<prefix>_holdings.parquet
<prefix>_monthly.parquet
<prefix>_monthly.csv
<prefix>_annual.csv
<prefix>_performance.csv
<prefix>_calendar.json
```

Legacy runs use the `legacy_common` prefix. Generic boosting runs use
`boosting_common`. Multi-horizon allocation scripts use `portfolio_common`.
Reports should consume these files instead of reimplementing financial
formulas inside an individual experiment script.

## Frozen Parity And Lineage Validation

Two independent conditions now exist:

- `engine_parity_passed`: each frozen strategy is reproduced by the common
  simulator;
- `comparison_eligible`: every input hash consumed by boosting is identical to
  the corresponding Legacy snapshot hash, and both methods declare the same
  full-trajectory data-quality ticker exclusions and monthly price-eligibility
  policy.

Overall `passed=true` requires both. Distinct snapshots may be replayed only
with `--allow-distinct-snapshots`; this leaves `comparison_eligible=false` and
must never be interpreted as a strategy-performance comparison.

The validation entrypoint is:

```bash
./.venv/bin/python scripts/validate_common_portfolio_engine.py \
  --legacy-detailed outputs/2026-07-27/runs/20260727_221253/legacy_detailed_returns_polars.parquet \
  --legacy-aggregated outputs/2026-07-27/runs/20260727_221253/legacy_aggregated_returns_polars.parquet \
  --alpha-holdings outputs/multihorizon_boosting/legacy_ema_risk_overlay_ticker_quarantine_v6_20260726/allocation_holdings.parquet \
  --alpha-monthly outputs/multihorizon_boosting/legacy_ema_risk_overlay_ticker_quarantine_v6_20260726/allocation_monthly.csv \
  --legacy-data-manifest outputs/2026-07-27/runs/20260727_221253/data_input_manifest.json \
  --alpha-data-manifest outputs/multihorizon_boosting/legacy_ema_risk_overlay_ticker_quarantine_v6_20260726/manifest.json \
  --allow-distinct-snapshots \
  --output outputs/common_portfolio_engine_validation_20260809.json
```

The 2026-08-09 reference proves mechanical parity only. Legacy used the
2026-07-27 snapshot while Alpha used the 2026-07-13 snapshot, so all seven
Alpha-consumed input hashes differ and `comparison_eligible=false`.

Mechanical result with tolerance `1e-12`:

| Reference | Rows/months | Maximum absolute error |
| --- | ---: | ---: |
| Legacy `Combined_Equal` | 197 complete months | `1.87e-16` |
| Legacy `Combined_Frequency` | 197 complete months | `2.08e-16` |
| Eight Alpha/risk allocations | 1,376 strategy-months | `2.22e-16` turnover; `1.67e-16` return |

The Legacy comparison ends at June 2026 because later rows in that frozen run
do not have a complete benchmark holding period. Partial future rows remain in
the production audit package but are not accepted by the completed-month
comparison contract.

## No-Lookahead Rules

The shared engine does not decide which data a model may see; that remains the
responsibility of each signal adapter and training pipeline. It enforces the
downstream temporal contract only.

Every caller must additionally prove:

- features are available by the decision cutoff;
- S&P 500 membership is point-in-time;
- target maturity and horizon purging are respected during training;
- a filtered period slices already saved OOS returns and does not retrain;
- Legacy and boosting use an identical holding-month calendar when compared.
- Legacy and boosting input manifests pass `require_matching_data_contexts()`;
  a shared calendar or simulator is not sufficient when source hashes differ.

### Target maturity versus portfolio maturity

The multi-horizon runner exposes an explicit `--score-only-end-month YYYY-MM`
for the recent causal tail. This does not relax the H6 learning contract:

- train, validation, AUC, NDCG, calibration, and all other model-quality
  metrics use only rows whose H6 target is evaluable;
- a fitted outer-fold model may score later test decisions without an H6 label;
- those later decisions enter a portfolio replay only when their one-month
  stock and benchmark returns are complete;
- predictions record `target_status=evaluable`,
  `ticker_target_unavailable`, or `horizon_pending`;
- SHAP may explain all scored test rows, but its report must identify the H6
  status instead of implying that pending rows are model-quality observations.

The comparable calendar is the intersection of realized one-month Boosting,
Legacy, and SPY returns. `scripts/build_common_legacy_boosting_replay.py`
enforces matching input hashes and rejects a Legacy/Boosting pair that does not
declare the exact same `input_snapshot/` and full-trajectory ticker exclusions.

### Optional causal-trend universe

The common replay can add the `METH-006` research universe without altering its
native strategies:

```bash
./.venv/bin/python scripts/build_common_legacy_boosting_replay.py \
  --legacy-run-dir <legacy-run> \
  --boosting-run-dir <boosting-run> \
  --output-dir <new-output-root> \
  --native-only \
  --include-causal-trend-universe
```

The builder validates every fold OOS replay against its recorded SHA-256,
requires an exact one-to-one match with all prediction keys, then applies
`causal_majority_relative_ema_v1` before score ranking. It emits
`causal_trend_eligibility.parquet`, monthly coverage CSV, trend-filtered
realized holdings and trend-filtered live holdings. A missing raw EMA pair makes
that ticker-month ineligible instead of falling back to a smaller vote.

Because the policy was chosen after reviewing recent SHAP behaviour, a replay
containing it records `methodology_status=post_hoc_research_diagnostic` and
`publication_eligible=false`. The native strategies remain mechanically
comparable inside the same run, but the trend variant cannot become canonical
from this retrospective result alone. `METH-007` owns the clean full-history
run and its dated economic evidence.

## Current No-SEC Reference — 2026-08-28

```text
fresh composed package: outputs/data_refresh_replay_20260827/composed_history/alpharank_input_20260827_122648_5bfbc1d3cb04
prices and benchmark acquired through: 2026-08-26
Legacy run: outputs/no_sec_fresh_replay_20260828/legacy/2026-08-28/runs/20260828_184601
Boosting run: outputs/no_sec_fresh_replay_20260828/boosting
common replay: outputs/no_sec_fresh_replay_20260828/common_replay
fundamental eligibility: no_sec_fundamentals_v1
holding calendar: 2011-08 through 2026-07, 180 realized months
benchmark: SPY total return from adjusted_close
transaction costs: 10 bps times turnover for Boosting and Legacy
```

This is the reference produced by `REPLAY-005`. Legacy selection uses prices,
historical membership and `monthly_price_eligibility_v1`, with no PE, market
capitalization or other SEC value. Boosting has no direct fundamental feature;
it is nevertheless retrained because its point-in-time EMA catalogue comes
from the winners of that Legacy run. The common replay passes the seven input
hashes, the ten-ticker exclusion registry, the public Boosting profile and the
shared price gate. It blocks eight post-terminal prediction rows and selects
zero approved-censored return.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Boosting Top 5 | 19.9416% | 35.9188% | 0.4995 | -37.2782% |
| Boosting Top 10 | 19.9271% | 31.4932% | 0.5692 | -31.3583% |
| Boosting Top 15 | 18.8992% | 29.7037% | 0.5689 | -32.7137% |
| Boosting Top 20 | 17.8061% | 28.6770% | 0.5512 | -31.8439% |
| Legacy | 19.6430% | 26.5670% | 0.6641 | -26.4931% |
| SPY total return | 14.3975% | 14.3014% | 0.8669 | -23.9272% |

The standalone Legacy frequency series starts in February 2010 and has a
18.7106% CAGR over 198 months. The common table above is the only valid direct
Legacy/Boosting comparison because it uses their exact shared 180-month
calendar and the same 10 bps cost convention. Both the common manifest and its
performance table are retained under the paths above; the output manifest SHA
is `a7cbd381…4fef4` and the performance-table SHA is `ee039bc1…d6e34`.

The production `latest.json` pointer was still bound to the 20 August snapshot
when the first no-SEC smoke was launched. That run is retained as an audit
artifact but is not called “fresh” or used for this promotion; freshness here
means the explicitly identified composed package acquired through 26 August,
not whichever package happened to be the last promoted pointer.

## Causal-Trend Allocation Diagnostic — 2026-08-29

`METH-007` ran the policy implemented at commit `3b9bf72` against the exact
Legacy and Boosting inputs of the no-SEC reference above. The retained research
replay is:

```text
outputs/no_sec_fresh_replay_20260828/common_replay_causal_trend_top5_top10
```

It uses the same 180 realized months, 10 bps times turnover, SPY total-return
benchmark, eight terminal-entry blocks and zero selected censored return. All
88,950 model prediction keys have one eligibility row: 40,135 pass before
maturity and terminal gates, 39,912 completed rows remain eligible, and 217 of
502 July 2026 live candidates pass. Native holdings are exactly identical to
the reference; re-simulation differs only by floating-point residue up to
`6.94e-18` on monthly net returns.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Mean turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boosting Top 5 | 19.9416% | 35.9188% | 0.4995 | -37.2782% | 51.5429% |
| Boosting Top 5, causal trend | 23.6320% | 31.7346% | 0.6817 | -27.3678% | 49.1366% |
| Boosting Top 10 | 19.9271% | 31.4932% | 0.5692 | -31.3583% | 47.2495% |
| Boosting Top 10, causal trend | 21.9512% | 26.1454% | 0.7631 | -24.7904% | 46.0514% |
| Legacy | 19.6430% | 26.5670% | 0.6641 | -26.4931% | 44.3899% |
| SPY total return | 14.3975% | 14.3014% | 0.8669 | -23.9272% | 0.0000% |

The point estimates improve both return and risk, but temporal confirmation is
not decisive. Each trend variant beats its native comparator in only 8 of 14
full calendar years. A paired moving-block bootstrap with 50,000 samples,
12-month blocks and seed 42 gives a 95% annualized mean-return interval of
`[-17.61%, 24.71%]` for Top 5 and `[-9.85%, 11.06%]` for Top 10; the respective
Sharpe-difference intervals are `[-0.263, 0.552]` and `[-0.111, 0.430]`. Every
interval crosses zero, so the variant remains post-hoc research and is not
promoted despite the better full-sample table.

The July 2026 decision produces this equal-weight August Top 10:

| Rank | Ticker | Boosting score | Positive trend pairs |
| ---: | --- | ---: | ---: |
| 1 | DELL.US | 0.349872 | 49 / 49 |
| 2 | SNDK.US | 0.337033 | 42 / 49 |
| 3 | MU.US | 0.318474 | 49 / 49 |
| 4 | WDC.US | 0.314044 | 47 / 49 |
| 5 | STX.US | 0.311204 | 49 / 49 |
| 6 | INTC.US | 0.299029 | 42 / 49 |
| 7 | MRVL.US | 0.295930 | 42 / 49 |
| 8 | AMD.US | 0.287544 | 49 / 49 |
| 9 | LRCX.US | 0.281418 | 42 / 49 |
| 10 | FLEX.US | 0.259821 | 42 / 49 |

Only DELL overlaps the native Top 10. The largest individual July SHAP
contribution for all ten names is the cross-sectional z-score of relative EMA
pair `100/311`, between `+0.2449` and `+0.3117`; this is a current-snapshot
explanation, not evidence of SHAP stability through time and not an input to
the trend filter.

The initial Top 5/10/15/20 attempt is retained as a failed run at
`outputs/no_sec_fresh_replay_20260828/common_replay_causal_trend`. Top 15 and
Top 20 would select `SATS.US` for May 2026 despite the missing return under that
snapshot key, so the common engine stopped. The economic observations were
subsequently found in the same snapshot under the provider key `ECHO.US`.
SATS changed ticker only on 24 June 2026, announced 22 June; excluding it at
the April decision using that later event would be a leak.

`DATA-029` derives an additive, line-audited SATS extension from ECHO daily
returns after validating the common 24 April anchor. `REPLAY-006` then rebuilds
every upstream feature and target on immutable composition
`bb1f90a907bbb25e34a32f632abce2f6e4982c1005daa80e778c0f335d968375`.
The score is exactly unchanged at `0.1067675874`, SATS remains rank 14 on the
April trend-filtered decision, and its April-to-May return becomes evaluable at
`+4.9131095%`. The retained failed run is not modified.

The new common replay at
`outputs/sats_echo_replay_20260829/common_replay_causal_trend` completes all
Top 5/10/15/20 strategies. Legacy holdings and performance are identical;
common Boosting scores and probabilities have zero changes; Top 5/10 results
are identical to the prior successful replay. Top 15/20 add this evidence:

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Mean turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boosting Top 15, causal trend | 21.1093% | 23.9306% | 0.7985 | -35.3611% | 48.2660% |
| Boosting Top 20, causal trend | 18.3883% | 21.7840% | 0.7523 | -33.8463% | 47.7861% |

For the May 2026 holding month, SATS contributes `+0.327541%` gross to Top 15
and `+0.245655%` to Top 20. The portfolios return `+18.3627%` and `+14.6553%`
net respectively, versus `+5.2626%` for SPY. Both manifests pass matching data
lineage, the common profile and price policy; eight terminal entries are
blocked and zero selected censored return remains. The trend replay stays
`publication_eligible=false` because it is post-hoc research, not because of a
missing SATS price.

The autonomous report is
`outputs/sats_echo_replay_20260829/ticker_transition_replay_report.html`; its
hash and the full run protocol are frozen in
`docs/research/sats_echo_replay_20260829.md`.

Key SHA-256 evidence:

| Artifact | SHA-256 |
| --- | --- |
| `manifest.json` | `34da25d01c94a8ba01bd41fc99c434aefdfc68e6b4f170b43e01f06a9128cb81` |
| `comparison_common_performance.csv` | `ad89959aee95f62332be58ed122e70b9fe54f4e236c21eaa111fe31efddc7225` |
| `comparison_common_holdings.parquet` | `8e8c6fb304127da91a56f67a5f2431fb4078572f888fa3a4c5642705e037f1b2` |
| `causal_trend_eligibility.parquet` | `f20bc325607c3a3c1383a210f5e8099d9765649cd695d773cf3dcc2c73222d39` |
| `boosting_live_score_holdings.csv` | `56ca017b6b2db051ac646d356a6de16a9b4b421fe0282708715a71cfaf517142` |

The manifest records `status=research_common_strategy_replay`,
`methodology_status=post_hoc_research_diagnostic`,
`comparison_eligible=true` and `publication_eligible=false`.

## Retained SEC/PE Reference — 2026-08-16

```text
ingestion: 20260816_103942
composed snapshot: data/model_inputs/history/alpharank_input_20260816_120458_2a01288bab06
Legacy run: outputs/production_refresh_20260816/legacy_runs_v3/2026-08-16/runs/20260816_142810
Boosting run: outputs/production_refresh_20260816/boosting_latest_common_v3
common replay: outputs/production_refresh_20260816/common_replay_v4_sec_universe
holding calendar: 2011-08 through 2026-07, 180 realized months
benchmark: SPY total return from adjusted_close
transaction costs: 10 bps times turnover for Boosting and Legacy
```

The replay passes the seven required input hashes, the ten-ticker
`historical_ticker_exclusions_v1` registry, and the shared
`monthly_price_eligibility_v1` policy. The last raw price date is 2026-08-14,
but August is incomplete and excluded before feature construction. The July
decision is retained as score-only for the August target; it has no realized
August return and therefore cannot enter performance.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Boosting Top 5 | 28.1562% | 41.4778% | 0.6306 | -51.9717% |
| Boosting Top 10 | 26.5717% | 33.4204% | 0.7352 | -25.3178% |
| Boosting Top 15 | 24.3051% | 30.7396% | 0.7256 | -25.5978% |
| Boosting Top 20 | 20.6066% | 28.6445% | 0.6496 | -31.9839% |
| Legacy | 18.9965% | 23.1727% | 0.7335 | -25.7052% |
| SPY total return | 14.3975% | 14.3014% | 0.8669 | -23.9272% |

These figures use the common cost and calendar convention. Standalone Legacy
production retains its historical zero-cost convention. Boosting remains R&D;
its higher CAGR is paired with much higher volatility, and Top 5 has a 51.97%
maximum drawdown.

### SEC/PE-universe sensitivity

`common_replay_v4_sec_universe` reconstructs Legacy's point-in-time valuation
eligibility for every one of the 88,948 Boosting test predictions. The registry
contains 75,824 eligible ticker-months, 5,581 observations with PE at or below
zero, 2,434 with PE at or above 100, 2,086 without a point-in-time PE despite
some SEC rows, and 3,023 with no SEC source row. The matched variants filter the
Boosting predictions to the same `0 < PE < 100` universe before ranking.

| Strategy on Legacy PE universe | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Boosting Top 5 | 29.7055% | 29.2400% | 0.9475 | -25.7806% |
| Boosting Top 10 | 26.0726% | 26.1535% | 0.9204 | -21.8392% |
| Boosting Top 15 | 20.8325% | 23.8169% | 0.7907 | -26.1402% |
| Boosting Top 20 | 19.9549% | 22.2000% | 0.8088 | -25.8106% |

Top 10 loses only 0.50 percentage point of CAGR after imposing Legacy's SEC/PE
eligibility, while volatility falls by 7.27 points and maximum drawdown improves
by 3.48 points. This rejects the narrow hypothesis that Top 10's historical
advantage is mainly caused by selecting names unavailable to Legacy because of
SEC coverage. It does not by itself prove absence of universe, model-selection,
or data-snooping bias.

A 50,000-draw circular block bootstrap with 12-month blocks is stored in
`paired_block_bootstrap_top10_matched.csv`. Matched Top 10 minus Legacy has an
annualized arithmetic-return difference of +6.49 points, but its 95% interval
[-3.18, +15.92] crosses zero. Against SPY the difference is +12.09 points with
a 95% interval [+5.54, +19.56]. The same-data result is therefore strong enough
to continue validation, but not sufficient to replace Legacy.

The retained machine-readable evidence is stored with
`common_replay_v4_sec_universe`: performance, monthly returns, the valuation
registry and `paired_block_bootstrap_top10_matched.csv`. It is a research
diagnostic, not a promotion or an application dashboard contract.

## Retained Same-Raw-Snapshot Reference — 2026-08-11

The retained replay below passes the original raw-input hash gate:

```text
open-source run: 20260811_001503
retained snapshot: data/open_source/history/output/open_source_output_20260811_014746
Legacy run: outputs/2026-08-11/runs/20260811_035522
Boosting run: outputs/multihorizon_boosting/legacy_ema_latest_common_score_tail_20260811_001503_standard
common replay: outputs/common_portfolio_replays/legacy_boosting_20260811_001503_035522_standard
holding calendar: 2011-08 through 2026-07, 180 months
benchmark: spy_total_return_adjusted_close
```

All seven required hashes match. However, Legacy declared only
`SII.US/CBE.US/TIE.US`, while Boosting declared the ten-ticker
`historical_ticker_exclusions_v1` registry. The artifact predates the new
preprocessing-parity gate and is not an eligible pure strategy comparison.
Boosting uses 10 bps times turnover; Legacy retains its historical zero-cost
convention.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Boosting Top 5 | 27.8676% | 38.3422% | 0.6747 | -35.7550% |
| Boosting Top 10 | 23.5175% | 32.3422% | 0.6653 | -32.3580% |
| Legacy | 19.2049% | 22.3273% | 0.7706 | -23.3821% |
| SPY total return | 14.3779% | 14.3043% | 0.8653 | -23.9272% |

The higher Boosting CAGR is not a promotion decision: it comes with materially
higher volatility, lower Sharpe than Legacy and SPY, and a deeper drawdown.
These retained metrics remain useful for diagnosing the old artifact, but must
not support a Legacy-versus-Boosting conclusion. Regenerate both methods with
matching exclusions before interpreting the performance gap.

The public comparison also requires the versioned Boosting profile
`legacy_ema_latest_common_v1`. Launch it with
`--latest-common-comparison-profile`; the common replay builder validates the
actual manifest values and fails closed on drift. This gate was added after an
intermediate 2026-08-11 run accidentally used the permissive defaults for the
three price-tradability thresholds and produced materially different returns.

`data_revision_audit.json` beside the common replay is generated by
`scripts/audit_open_source_snapshot_revisions.py`. Against the preceding clean
snapshot, the current standard replay has identical ticker/month membership,
maximum Legacy numerical drift `2.22e-16`, and zero changed Boosting prediction
rows. The input audit still records four mutable Yahoo earnings revisions from
2005-2007; same-snapshot comparability does not turn those vendor values into a
true historical point-in-time feed.

## Tests

Core tests are in `tests/unit/test_portfolio_engine.py` and
`tests/unit/portfolio/test_portfolio_attribution.py`. They cover timing,
lookahead rejection, missing-return handling, adapter equivalence, turnover,
calendar alignment, and complete-year performance. Existing backtest and
multi-horizon tests exercise the compatibility wrappers.

## Previous Eligible Reference — 2026-08-12

This reference supersedes the ineligible 2026-08-11 comparison above:

```text
open-source run: 20260811_001503
retained snapshot: data/open_source/history/output/open_source_output_20260811_014746
Legacy run: outputs/2026-08-12/runs/20260812_171646
Boosting run: outputs/multihorizon_boosting/legacy_ema_latest_common_shared_eligibility_final_20260812
common replay: outputs/common_portfolio_replays/legacy_boosting_shared_eligibility_final_20260812
holding calendar: 2011-08 through 2026-07, 180 months
benchmark: SPY total return from adjusted_close
transaction costs: 10 bps times turnover for Boosting and Legacy in this comparison
```

The replay passes all three blocking controls: seven required raw-input hashes,
the ten-ticker `historical_ticker_exclusions_v1` registry, and
`monthly_price_eligibility_v1` (`>=10` observations, median daily dollar
volume `>=USD 1m`, OHLC violation rate `<=5%`). Legacy applies that monthly
gate before its EMA Top 30 ranking; Boosting applies the same gate before its
monthly ranking.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Boosting Top 10 | 24.2818% | 32.8269% | 0.6788 | -40.3548% |
| Boosting Top 5 | 23.6497% | 36.1436% | 0.5990 | -29.6798% |
| Legacy | 17.0257% | 22.2918% | 0.6740 | -24.6856% |
| SPY total return | 14.3779% | 14.3043% | 0.8653 | -23.9272% |

The standalone Legacy production artifact retains its historical zero-cost
convention. The cross-method replay resimulates its saved holdings with the
same 10 bps times turnover as Boosting, so the comparison cost policy is
homogeneous. Boosting has the highest CAGR but not the best risk-adjusted result: SPY has
the highest Sharpe, and Top 10 has the deepest drawdown. This is an eligible
historical comparison, not a production promotion decision.

The full start-year and calendar-year tables are generated by
`scripts/experiments/render_start_year_performance.py`. Boosting has no OOS
portfolio before August 2011; rows requested for 2010 or 2011 are marked
partial rather than backfilled.

### Alignement des poches et référence de corrélation (CODE-023)

Les dates de valorisation doivent être identiques, uniques et renseignées pour
toutes les poches et la référence. La longueur seule ne suffit pas. Après
alignement chronologique, le rendement actif de chaque série soustrait celui
du benchmark désigné par son nom, quelle que soit sa place dans la sélection.
Une corrélation de variance nulle reste indéfinie. Le rapport hors ligne
dispose du même contrôle de calendrier et de position du benchmark dans
`portfolio/daily/sleeve_calendar.mjs`.

### Dépendance des rendements (METH-029)

`portfolio/risk/correlations.py` calcule Pearson sur les mêmes intervalles
pour toutes les séries. Il renvoie séparément la corrélation des rendements
et celle des rendements diminués du rendement de référence sur chaque date.
Une série constante, incomplète ou de moins de deux observations n’a pas de
corrélation exploitable. Les vues la présentent comme indisponible. Le calcul
de risque à la décision doit recevoir exclusivement les intervalles antérieurs
à cette décision. La même primitive sert aux diagnostics ex post des poches.
