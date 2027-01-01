# Legacy And Boosting Methodologies

Last updated: 2027-01-01

This document is the source of truth for signal generation in the two methods
compared by the common replay. Portfolio simulation, benchmarks,
performance metrics, lineage validation, and CAGR attribution are documented
separately in [`common_portfolio_backtest_engine.md`](./common_portfolio_backtest_engine.md).

## Profil Legacy candidat avec secteurs SEC (`METH-014`)

`scripts/run_legacy.py --sector-profile-manifest <profil.json>` active
`legacy_sec_sector_at_close_v1` pour les quatre recherches Legacy. Les chemins
relatifs sont résolus depuis le manifeste de profil.

```json
{
  "policy_id": "legacy_sec_sector_at_close_v1",
  "first_decision_month": "2009-02-01",
  "sector_release": {
    "path": "sector_history_55fbc0c519ea",
    "manifest_sha256": "<SHA-256 de manifest.json dans la release>"
  },
  "session_calendar": {
    "path": "xnys_sessions.parquet",
    "sha256": "<SHA-256 du parquet>",
    "source": "<source et millésime du calendrier de marché>"
  }
}
```

Le calendrier contient une colonne `date` et une colonne `close_at` horodatée
avec fuseau, à raison d'une ligne par séance. La dernière séance du mois doit
concorder avec les cours SPY scellés. Le profil utilise l'heure de clôture de
cette séance, y compris lorsqu'elle ferme tôt, pour résoudre les classifications
SEC déjà connues et effectives. La release et toutes ses pièces inventoriées
sont vérifiées. Un calendrier absent, incomplet ou différent de SPY bloque la
préparation concernée.

Le classement du mois suivant applique la limite sectorielle Legacy aux seules
classifications disponibles au signal. Les exclusions de sectorisation restent
dans `legacy_sector_candidate_keys.parquet`, une ligne par titre et mois, avec
la date de décision, l'identifiant de classification et le motif. Le reçu
`legacy_sector_candidate_manifest.json` scelle le journal et ses sources.
Les sorties et checkpoints du candidat utilisent la sous-racine
`legacy_sector_candidates`. Le comportement historique reste le défaut.
Le premier mois éligible du profil est fixé d'après la disponibilité SEC, avant
le replay. Les décisions antérieures restent journalisées et sont exclues du
classement sectoriel. Un mois sans secteur après cette borne bloque le profil.
Cette borne est distincte de `--first-date`, qui pilote le premier split annuel
de Legacy, et des dates des rendements réalisés. Elle doit laisser des mois
classifiés pour la calibration avant ce premier split, avec la même fenêtre
d'apprentissage pour toute comparaison de variantes. L'exemple fixe février 2009
après les mois historiques peu ou pas classifiés sur la release citée.
Les preuves de couverture et de sélection sur des cas contrôlés précèdent un
replay économique comparatif, qui doit attribuer aux secteurs et à la nouvelle
optimisation les écarts observés sur le même snapshot.

## Current Validated Comparison

The current replay is built from one immutable composed input snapshot:

- source ingestion: `20260816_103942`, with prices and SEC filings through
  `2026-08-14`;
- composed snapshot:
  `data/model_inputs/history/alpharank_input_20260816_120458_2a01288bab06`;
- Legacy run:
  `outputs/production_refresh_20260816/legacy_runs_v3/2026-08-16/runs/20260816_142810`;
- Boosting run:
  `outputs/production_refresh_20260816/boosting_latest_common_v3`;
- common replay:
  `outputs/production_refresh_20260816/common_replay_v4_sec_universe`;
- input lineage: all seven required hashes, the ten-ticker quarantine, and the
  monthly price-eligibility policy match;
- decision calendar with realized one-month returns: 2011-07 through 2026-06;
- holding calendar: 2011-08 through completed 2026-07;
- score-only decision: 2026-07, producing the August 2026 target without using
  partial August prices or unevaluable future labels;
- benchmark: SPY total return from `adjusted_close`;
- timing: decision at month `t`, holding and return at month `t+1`.

The composed package uses strict SEC-only fundamentals. Prices use one fresh
Yahoo vintage for 502 refreshable active tickers and preserve 338 validated
inactive/terminal histories from the frozen EODHD-seeded lineage. Its routine
price revision gate passes with zero removed historical keys, zero return
availability changes, zero historical daily-return changes above 1 bp, and
zero adjustment-transition findings. The SEC package is a reviewed one-time
point-in-time migration: raw Companyfacts retain filing versions and model
exports select the earliest available filing.

The two methods may intentionally use different signal logic, but they may not
silently use different data-quality quarantines or monthly tradability gates.
A common snapshot proves raw-data comparability, not methodological identity or
preprocessing parity.

## Data Usage Matrix

| Input | Legacy `Combined_Frequency` | Boosting `legacy_ema_latest_common_v1` |
| --- | --- | --- |
| Daily stock prices | Yes | Yes |
| Daily S&P 500 prices | Yes | Yes |
| Historical S&P 500 membership | Yes | Yes |
| Full-trajectory data-quality quarantine | Required; versioned registry is now the default | Required; must match Legacy exactly |
| Volume and OHLC quality | Yes, shared point-in-time monthly gate | Yes, identical shared gate |
| Income, balance, cash flow, earnings | Present and hash-checked, but not read by the default `no_sec_fundamentals_v1`; used only by the compatibility PE policy | Loaded and hash-checked, but not fed to the current model |
| Sector | Yes, position cap | No |
| Legacy historical winners | Native output | Yes, only to define the causal EMA feature catalogue available in each fold |

For any new official comparison, the fundamental files in this matrix must be
SEC/GAAP only. EODHD is retained for historical prices, not fundamental values.
Both methods must consume the same composed snapshot and hashes even though the
current Boosting profile ultimately drops fundamental features.

### Does The Current Boosting Model Use Fundamentals?

No. The shared research-frame builder computes broad technical and fundamental
features, and the manifest records the fundamental input hashes. The public
profile then uses `feature_mode=legacy_winners_pit_ema_only`, which removes all
non-relative-EMA features before fold preprocessing and model fitting.

Each retained EMA pair contributes five columns:

1. raw short-EMA / long-EMA ratio on stock price divided by S&P 500 price;
2. monthly cross-sectional percentile rank;
3. monthly cross-sectional z-score;
4. top-quartile flag;
5. bottom-quartile flag.

The 16 outer folds contain 10 to 185 features and zero fundamental features.
The last fold has 37 causal EMA pairs, hence 185 model inputs. Other research
modes such as `broad` or `legacy_winners_pit_ema_plus` may include fundamental
features, but they are not the current public comparison.

### Optional Causal Trend Allocation Diagnostic

`METH-006` adds the optional policy
`causal_majority_relative_ema_v1`. It does not retrain Boosting and does not
change any native score. For each outer fold, the policy reads only the winning
EMA pairs already frozen at that fold's training cutoff and their raw OOS
relative-price ratios at decision month `t`.

A pair points to positive relative trend when its short-span EMA is above its
long-span EMA. The sign is inverted when the stored pair lists the longer span
first. A ticker is eligible only if every required raw pair is finite and
strictly more than half point to positive trend; incomplete coverage therefore
fails closed. This decision is joined one-to-one to the OOS prediction keys and
is applied before the monthly Boosting score ranking and Top-N selection.

The policy never reads the score, SHAP value, future target or realized return.
Recent SHAP behaviour motivated the experiment, however, so its full-history
replay is a post-hoc diagnostic rather than independent validation. The native
Boosting universe remains the default and this variant is not promotion
eligible without a separate pre-registered forward or sealed temporal gate.

### Momentum 12–1 Reference

`METH-015` adds an optional price-only reference to the common replay.

```bash
python scripts/build_common_legacy_boosting_replay.py \
  --legacy-run-dir <legacy-run> --boosting-run-dir <boosting-run> \
  --output-dir <research-output> --include-momentum-reference
```

For decision month `t`, the score is adjusted close at month-end `t−1` divided
by adjusted close at month-end `t−12`, minus one. The endpoints are the last
observed SPY session of each anchor month. The reference starts with the
completed native Boosting candidate keys after the shared terminal entry gate
and uses the same `--top-n` sizes, equal weights and holding month `t+1`.
It records unavailable anchor prices before ranking. Ties use ticker order.
A month with insufficient eligible names stops the reference replay.

After selection, the run requires `evaluable` one-month return status and a
finite realized return for every holding. An unsupported terminal or censored
outcome stops the run at the selected basket. The simulator uses the common
turnover costs and verifies the exact shared realized calendar and SPY total
returns. `momentum_reference_candidates.parquet` records the anchors, scores
and eligibility. The other `momentum_reference_*` artifacts use the common
portfolio schema.

The package is a research diagnostic. The input price hashes must match the
shared snapshot manifest. Realized returns use the historical month-only
execution convention. Historical price-vintage and exact execution
certification remain open.

On the archived October candidate, the July and August 2026 decisions contain
1,004 native candidate keys. Of these, 998 have both required closes. The
native Top 5 holdings are byte-identical. The momentum Top 20 selects one
censored outcome among 40 positions, so this sample cannot produce an
economic comparison under the strict policy.

### Comparaison du classement à allocation Legacy constante

`METH-021` compare le panier Legacy Frequency publié dans le replay commun
avec un panier qui remplace les noms de chaque secteur selon les scores H6
déjà calculés. Le même univers natif après la gate terminale, les mêmes places
et poids par secteur, le même calendrier, SPY total return et les mêmes
coûts s'appliquent aux deux bras. Les titres communs gardent leur poids. Les
places libérées reviennent aux nouveaux titres par ordre de score, du poids
le plus grand au plus petit. Les positions Legacy sans secteur connu à la
décision restent identiques. Aucun retour réalisé n'intervient avant la
sélection. Les retours manquants ou censurés bloquent le replay.

Le journal associe à chaque remplacement son poids, les scores, les retours
réalisés et sa contribution au rendement brut. Les écarts mensuels de
turnover et de frais réconcilient le rendement net. La compatibilité de
valorisation mensuelle est celle de l'archive commune. La preuve datée et
les limites figurent dans le [replay apparié](research/legacy_boosting_rank_match_20261201.md).

### Comparaison des modèles sur séquences de marché

`METH-022` réutilise la sélection appariée de `METH-021` et la convention
candidate d'ouverture à ouverture du moteur commun. Ridge, CNN et LSTM
reçoivent les mêmes 63 dernières séances de données marché et les mêmes
masques d'observation. Les folds H6 sont purgés. Les normalisations et les
paramètres sont ajustés sur le train, et la validation fixe l'arrêt des
réseaux avant l'échantillon de test. Chaque titre éligible reçoit un score,
quel que soit son statut de cible. Le moteur commun impose une valorisation
complète de toutes les positions sélectionnées avant de calculer les
performances. Le profil de recherche `market_prices_only_v1` (`METH-024`)
utilise le rendement relatif à SPY, le rendement intrajournalier et l'amplitude
haut/bas, chacun avec son masque d'observation. Le filtre de liquidité de
l'univers commun continue d'utiliser le volume à la décision. Le
[journal de recherche](research/sequence_research_20261203.md) conserve les
résultats du profil prix et volume, l'ablation prix seul et les motifs de refus
d'exécution.

`METH-025` rejoue les intentions `METH-024` dans le moteur commun avec une
poche de liquidités à 0 % pour les nouveaux achats refusés et une mart
de valorisation terminale documentée. Il mesure le rendement mensuel
des cinq bras sur les mêmes 182 mois. Les cibles H6 et les scores figés
restent les entrées du diagnostic de classement.
[Preuve et rapport METH-025](research/sequence_research_20261203.md#rejeu-cash-et-sorties-terminales-meth-025).

### Complementary Boosting Sleeve

Enable the `METH-008` research allocation on the common replay builder.

```bash
python scripts/build_common_legacy_boosting_replay.py \
  --legacy-run-dir <legacy-run> --boosting-run-dir <boosting-run> \
  --output-dir <research-output> --complementary-top-n 5
```

At decision month `t`, `boosting_ex_legacy_frequency_v1` removes the tickers
from the Legacy `Combined_Frequency` basket formed at `t` for holding month
`t+1`. It ranks the remaining native Boosting out-of-sample scores descending,
breaks ties by ticker ascending, and equally weights the Top-K sleeve. The
Legacy exclusion uses the same lineage-verified detailed file as the common
replay. It reads the strategy, holding month and ticker, including the latest
basket with pending realized returns. Stock returns and model targets play no
role in selection.

Supply `--complementary-max-per-sector` and `--complementary-sector-history`
together to limit names per sector. Classifications must have been observed and
effective by 00:00 New York time on the last observed market session date of
the decision month. This cutoff precedes early closes. Unknown sector names are
excluded when this option is active. The sleeve blocks a month when the
same-decision Legacy basket is absent or the eligible pool cannot fill Top-K.

The run writes `boosting_complementary_holdings.parquet`,
`boosting_complementary_eligibility.parquet`, and
`boosting_complementary_monthly_audit.parquet` alongside the standard comparison.
The eligibility journal distinguishes completed replay from score-only live
rows. The manifest records the diagnostic status, input hashes and ineligibility
for publication or promotion. `METH-009` covers combined portfolio evaluation
with pre-registered sleeve weights of 10%, 20% and 30%, including diversification,
turnover, drawdown and risk contribution.

## Shared Liquidity And Price-Quality Gate

The policy `monthly_price_eligibility_v1` applies all three conditions to each
ticker and decision month in both Legacy and Boosting:

| Condition | Threshold | Exact calculation |
| --- | ---: | --- |
| Price observations | at least 10 | non-null daily `close` observations in the month |
| Median daily dollar volume | at least USD 1,000,000 | median of daily `close * volume` |
| OHLC violation rate | at most 5% | invalid OHLC days divided by observed days |

A daily OHLC row is invalid if any of these conditions is true:

- `high < max(open, close, low)`;
- `low > min(open, close, high)`;
- `high < low`;
- `open <= 0` or `close <= 0`;
- a required OHLC value is null.

Failure removes only that ticker-month from both investable universes. A ticker
can become eligible again in another month. Legacy applies the gate before its
monthly EMA Top 30 so the next eligible security can enter the ranking; it is
not removed after selection. Separately, the versioned
historical ticker quarantine removes the complete trajectory of known broken
identifiers before feature construction. This list must match Legacy exactly
for a common comparison.

Observed effect before and after the SATS transition overlay:

| Snapshot | Decision month | S&P 500 rows | Eligible | Excluded | Explanation |
| --- | --- | ---: | ---: | ---: | --- |
| pre-`DATA-029` | 2026-05 | 503 | 501 | 2 | `SATS.US` lacks May rows and permanent quarantine removes `SW.US` |
| `REPLAY-006` | 2026-05 | 503 | 502 | 1 | SATS has 20 derived/audited observations; only `SW.US` remains excluded |
| `REPLAY-006` | 2026-06 | 503 | 502 | 1 | membership now uses `ECHO.US`; only `SW.US` remains excluded |
| `REPLAY-006` | 2026-07 | 503 | 502 | 1 | every non-quarantined member passes the monthly gate |

The versioned transition overlay derives the missing SATS dates from ECHO daily
returns and leaves every common price row unchanged. `REPLAY-006` rebuilt all
features and targets: the candidate adds only the May SATS prediction, changes
zero common Boosting score, and leaves all 6,686 Legacy holdings unchanged.
SATS remains causal-trend rank 14 for the April decision; its May return becomes
evaluable at +4.9131% instead of the historical compatibility zero.

Legacy's published policy is `no_sec_fundamentals_v1`. It intersects observed
monthly prices, historical membership and the shared price-eligibility gate;
it does not read or compute a SEC value. The former
`legacy_pe_market_cap_v1` policy, which additionally required available market
capitalization and `0 < PE < 100`, remains available only for an explicitly
labelled compatibility replay. Boosting's public feature profile has no
fundamental feature, but its exact EMA pairs are relearned from the Legacy run
produced under the same policy; SEC therefore has no direct model feature and
the Legacy policy still has an indirect effect on its learned EMA catalogue.

The single code owner is `src/alpharank/data/price_eligibility.py`. Every run
records the policy id and three thresholds in its manifest. Legacy also writes
`monthly_price_eligibility.parquet`. A Legacy/Boosting replay fails closed if
raw hashes, full-trajectory exclusions, or the monthly policy differ.

## Reproduire la calibration Legacy

Depuis `GOV-006`, une nouvelle calibration par le pipeline Legacy exige
CPython 3.11.15 et les versions de production de sa plateforme. Le
[projet Python](../pyproject.toml) déclare les dépendances directes, la version
de Python et les empreintes des deux verrous. Le
[verrou macOS arm64](../requirements-legacy-aarch64-apple-darwin.lock) couvre
62 distributions, dont les dépendances transitives. Le
[verrou Linux x86_64](../requirements-legacy-x86_64-unknown-linux-gnu.lock)
en couvre 61. La CI AlphaRank utilise ce dernier. Les outils de développement
et l’option de recherche sur séquences restent séparés.

Dans un environnement virtuel neuf, depuis la racine, sélectionner le verrou
qui correspond à la plateforme puis installer les roues vérifiées par pip.

```bash
lock=requirements-legacy-aarch64-apple-darwin.lock
# Sous Linux x86_64, utiliser la ligne suivante à la place.
# lock=requirements-legacy-x86_64-unknown-linux-gnu.lock
python -m pip install --only-binary=:all: --require-hashes -r "$lock"
python -m pip install --no-deps -e .
python -m pip check
python -c 'from pathlib import Path; from alpharank.strategy.search_protocol import require_legacy_runtime; print(require_legacy_runtime(Path.cwd()))'
```

Le [pipeline](../src/alpharank/production/legacy_pipeline.py) contrôle la
plateforme, Python, le SHA-256 du verrou, les versions installées et Optuna
avant de réserver un run. Un écart bloque le calcul. Le contrôle des versions
ne certifie pas rétroactivement les octets d’une installation existante.
`data_input_manifest.json` conserve le verrou, le profil du sampler et les
empreintes des fichiers critiques dans la provenance du run.

Le [protocole](../src/alpharank/strategy/search_protocol.py)
`legacy-optuna-search-v1` conserve la grille, les ancres et le départage.
Le profil `legacy-tpe-single-objective-v1` crée à chaque split une étude
indépendante qui maximise un seul score avec Optuna 5.0.0. Le `TPESampler`
utilise `multivariate=True`, `group=False`, `constant_liar=True`, sans
fonction de contrainte. Il démarre par 10 essais aléatoires puis examine
24 candidats internes par proposition. Les options obsolètes de l’API,
dont `gamma` et `weights`, gardent le comportement de la version verrouillée.
L’ordre des paramètres est `n_long`, `n_short`, `n_asset`, `n_max_per_sector`.
La graine vaut 42 pour les pistes 11 et 21, 41 pour les pistes 12 et 22.
Seuls les essais séquentiels (`n_jobs=1`) respectent le protocole de production.

`legacy_search_protocol.json` décrit le profil attendu dans
`protocol.sampler_profile` et le profil observé, graine comprise, dans
`experiments[].sampler`. Une étude sans profil ou avec une graine incompatible
ne peut pas justifier une promotion. Les archives antérieures restent lisibles
sans réécriture. Pour identifier leur version, consulter
`code_context.package_versions.optuna` dans le manifeste d’entrée. Une
reproduction de 4.9.0 exige son code et son environnement historiques.

### Contrôler une évolution

Avec l’extra `dev` installé, les [tests de calibration](../tests/unit/legacy/test_legacy_search_protocol.py)
comparent les 30 propositions de chaque graine sur des scores synthétiques
fixés. Les [tests du verrou](../tests/unit/quality/test_dependency_sync.py)
vérifient les deux empreintes et les dépendances directes. Sur une plateforme
de référence, ils parcourent aussi les dépendances installées.

Pour contrôler la résolution Linux sans installation, avec `uv 0.10.9`,
utiliser la commande suivante. Répéter pour `aarch64-apple-darwin`.

```bash
target=x86_64-unknown-linux-gnu
python scripts/quality/check_dependencies.py --compile-legacy-lock "$target" \
  --constraints "requirements-legacy-$target.lock"
```

Pour changer les versions, résoudre avec les contraintes révisées et
`--write`, examiner le diff des deux fichiers puis reporter les SHA-256
affichés dans `pyproject.toml`. Sans `--constraints`, la commande demande
une résolution neuve. Un changement du sampler demande un profil distinct
et une nouvelle comparaison des propositions avant tout replay.

Le contrôle de `GOV-006` a comparé chaque proposition à l’archive avant
de restituer le score enregistré à Optuna par `study.tell`. Les 62 versions
macOS correspondent aux manifestes de `20261031_184502` (candidat) et
`20261226_134310`. Les 2 040 propositions de chacun de ces deux runs
coïncident (68 études de 30 essais). Avec les scores du candidat
`20261024_172912` sous Optuna 4.9.0, les 68 études coïncident sur les
dix premiers essais puis divergent au onzième. La comparaison s’arrête à
la première divergence de chaque étude. Elle vérifie les propositions à
scores fixés. Elle laisse à vérifier les scores recalculés, les portefeuilles
et leurs performances lors du prochain replay complet.

## Complete Legacy Pseudocode

Canonical entrypoint: `scripts/run_legacy.py`.

```text
INPUT one immutable composed package:
      approved EODHD/open prices + SEC-only fundamentals + constituents

1. Create timestamped run directory.
2. Copy every required source into run/input_snapshot.
3. Hash source files, copied files, critical code, and run configuration.
4. Refuse an unclean open-source package lineage.
5. Load prices, SPY and historical constituents. The immutable package still
   contains the four fundamental files required by its schema, but the default
   selection policy does not read their values.
6. Remove the declared versioned historical ticker quarantine from all relevant
   inputs. A new production run uses historical_ticker_exclusions_v1 by default.
7. Build monthly_price_eligibility_v1 from rows observed in each decision month.
   Intersect historical S&P membership with eligible ticker-months before EMA
   ranking and retain the complete eligibility ledger.

8. Build market series:
   stock_monthly_return[ticker, month]
       = product(1 + adjusted_close_daily_return) - 1
   relative_close[ticker, day]
       = stock_adjusted_close / SP500_close

9. Apply the manifest's fundamental eligibility policy:

   `no_sec_fundamentals_v1`, the production default, intersects observed
   ticker-month prices with historical S&P membership and performs no
   fundamental calculation.

   `legacy_pe_market_cap_v1`, retained for compatibility, builds point-in-time
   fundamental eligibility:
   a. consolidate statements using filing/report dates;
   b. compute rolling net income, shares, revenue, equity, debt, cash, EBITDA;
   c. forward-fill only after the value's available date;
   d. compute market_cap and valuation ratios;
   e. retain historical S&P 500 members with market_cap present and 0 < PE < 100;
   f. shift this eligibility by one month before applying it to holdings.

   A compatibility PE replay performs steps a-f only when that policy is
   requested explicitly.

10. Run four independent annual expanding Optuna tracks:
   track 11 = alpha 2, seed 42
   track 12 = alpha 2, seed 41
   track 21 = alpha 1, seed 42
   track 22 = alpha 1, seed 41
   common settings = EMA, trailing half-life 120 months, mean aggregation

11. For each January split S from first_date onward, in each track:
    train_prices = rows with decision month < S

    Optuna samples 30 candidates in production:
        n_long in [50, 400]
        n_short in [1, 100]
        n_asset in [5, 30]
        n_max_per_sector in [1, 2]

    For each candidate:
        relative_ema_short = EMA(relative_close, n_short)
        relative_ema_long  = EMA(relative_close, n_long)
        mtr = relative_ema_short / relative_ema_long
        take last daily mtr for each ticker and decision month
        keep only point-in-time S&P 500 members
        preselect the 30 highest mtr values
        move signal month t to holding month t+1
        intersect with shifted fundamental eligibility
        cap each sector at n_max_per_sector
        retain highest n_asset values
        portfolio_return = equal-weight realized return
        relative_factor = portfolio_gross_factor / SP500_price_return_factor
        monthly_score = log(1 + alpha * (relative_factor - 1))
        objective = decreasing weighted mean of monthly_score,
                    with 120-month half-life

    Re-score the ten best sampled candidates plus stable anchor candidates.
    Resolve an exact tie deterministically by asset count, sector cap,
    long EMA, then short EMA.
    Refit the selected parameters on all available prices.
    Keep only holdings after S until the next annual split replaces them.

12. Combine the four finalized tracks by month:
    Combined_Equal:
        union all selected tickers and assign equal weights
    Combined_Frequency (production Legacy):
        union all selected tickers
        vote_count = number of tracks selecting the ticker
        target_weight = vote_count / sum(vote_count)

13. Convert finalized baskets to the common holdings contract:
    decision_month = holding_month - 1 month
    Legacy historical transaction cost = 0 bps
    simulate returns with the shared portfolio engine
    compare with SPY total return from adjusted_close

14. Write detailed holdings, monthly returns, reports, manifest, checkpoints,
    immutable input snapshot, and CLI log.
```

The fundamental screen is a filter, not a predictive regression input. Legacy's
ranking score itself is the relative EMA ratio; fundamentals decide whether a
ranked stock remains investable.

## Complete Boosting Pseudocode

Canonical research entrypoint:
`scripts/experiments/run_multihorizon_boosting.py --latest-common-comparison-profile`.

```text
INPUT the exact Legacy run/input_snapshot and Legacy detailed holdings
PROFILE legacy_ema_latest_common_v1

1. Validate profile constants and hash every input.
2. Load daily prices, SPY, historical constituents, and fundamentals.
3. Apply the shared historical ticker quarantine.
4. Build the monthly liquidity/OHLC eligibility table using only data in month t.
5. Build a broad monthly research frame:
   monthly prices + technicals + fundamentals + relative EMA features
   INNER JOIN historical S&P 500 membership at decision month t
   FILTER the point-in-time price eligibility at t

6. Build each relative EMA feature from daily data available through month t:
   relative_close = stock_price / SPY_price
   ratio(short,long) = EMA(relative_close, short) / EMA(relative_close, long)
   take the last ratio in decision month t
   add rank, z-score, top-quartile, and bottom-quartile cross-sectional forms

7. Build the six-month learning target:
   stock_future_6m = close[t+6] / close[t] - 1
   spy_future_6m   = spy[t+6] / spy[t] - 1
   future_excess_6m = (1 + stock_future_6m) / (1 + spy_future_6m) - 1
   target = 1 when the stock is in the top 10% of future_excess_6m at t,
            otherwise 0

   classify every H6 row before training as evaluable, terminal-event resolved,
   horizon pending, benchmark unavailable, ticker target unavailable, or
   terminal event unresolved. A mature missing benchmark/ticker/terminal target
   fails the fold before fitting; it is never removed by a generic null filter.
   Write the complete train/validation/test census to
   fold_target_censoring.csv for every outer fold.

8. Create strict expanding outer walk-forward windows:
   minimum train = 62 months
   validation = 6 months
   test = 12 months
   step = 12 months
   purge H-1 months between label-bearing intervals for H=6
   include the final partial test window
   hold one fitted model fixed over each test block

9. For each outer fold:
   train_cutoff = last decision month in outer train
   read only Legacy EMA winners observable by train_cutoff
   candidate_features = five forms of each causally available winning EMA pair
   discard every broad technical, regime, and fundamental feature

   inner CPCV exists for tuning, but the public profile has n_trials=0;
   therefore use the fixed XGBoost parameters below without parameter search.

   fit preprocessing on outer train only:
       remove feature if train missing ratio > 35%
       record train global median
   transform train, validation, and test:
       fill with same-month cross-sectional median
       then train global median
       then zero

   fit XGBoost classifier through mlcraft:
       eta=0.04, max_depth=5, min_child_weight=20
       subsample=0.8, colsample_bytree=0.75
       lambda=5.0, alpha=0.2
       seed=42+fold, up to 100 rounds
       early stopping after 25 validation rounds

   if validation contains both classes:
       fit isotonic calibration on validation raw probabilities only

   predict train, validation, and untouched outer test rows
   compute test metrics only where the six-month target is mature
   retain score-only tail decisions through 2026-06 when the t+1 return exists,
   even if the six-month target is still pending

   compute SHAP for every outer-test prediction; no row sampling

10. For each test decision month and N in {5, 10, 20}:
    rank raw XGBoost scores descending with deterministic ticker tie-break
    retain isotonic probabilities for calibration diagnostics only
    select top N
    assign equal target weights
    hold during t+1

11. Convert predictions to the common holdings contract, then join realized
    returns without changing the selected names. If a selected return is absent,
    resolve it only from a sourced terminal event in the holding month:
    cash consideration for a cash merger; cash plus exchange ratio times the
    successor month-end price for a stock merger; explicit recovery, including
    zero, for bankruptcy or delisting; or a one-for-one/declared-ratio successor
    price for a ticker change. Every event and successor price must identify the
    same immutable price vintage. Keep an unresolved row missing so simulation
    fails closed; never promote the next surviving ticker.
12. Simulate gross return, turnover, 10 bps * turnover cost, and net return.
13. Fail comparison unless all seven input hashes, both full-trajectory
    ticker-exclusion sets, and both monthly price-eligibility policies match.
14. Resimulate both Legacy and Boosting holdings with the same comparison cost
    policy (`10 bps * turnover` in the current reference); keep standalone
    Legacy production metrics under their documented historical convention.
15. Write predictions, fold boundaries, feature manifests, train/validation/test
    metrics, exhaustive SHAP, holdings, monthly returns, performance, and lineage.
```

## Code Architecture

```text
data/open_source/output or retained history snapshot
                    |
                    v
scripts/run_legacy.py ---------------------- immutable Legacy run package
        |                                             |
        v                                             |
src/alpharank/data/price_eligibility.py               |
        |                                             |
        v                                             |
src/alpharank/data/processing.py                      |
        |                                             |
        v                                             |
src/alpharank/strategy/legacy.py                      |
        |                                             |
        +---- detailed finalized Legacy baskets ------+
                                                      |
                                                      v
scripts/experiments/run_multihorizon_boosting.py <----+
        |
        v
src/alpharank/multihorizon/
    config.py          versioned public profile
    data.py            research frame and targets; consumes shared gate
    legacy_ema.py      causal Legacy-winner EMA feature catalogue
    splits.py          outer walk-forward and purged CPCV
    preprocessing.py   train-only sparse filter and imputation
    modeling.py        mlcraft/XGBoost and calibration
    pipeline.py        fold orchestration, predictions, SHAP, artifacts
        |
        +---- out-of-sample Boosting scores
        |
        v
src/alpharank/portfolio/
    adapters/          methodology outputs -> common holdings
    contracts.py       decision t / holding t+1 validation
    allocation.py      top-N, weights, turnover helpers
    terminal_returns.py terminal-event total shareholder returns
    simulation.py      gross/net return and transaction costs
    benchmark.py       SPY adjusted-close total return
    performance.py     shared performance statistics
    attribution.py     exact CAGR decomposition
    lineage.py         same-snapshot hash gate
    artifacts.py       standard audit package
        |
        v
scripts/build_common_legacy_boosting_replay.py
        |
        +---- auditable Parquet / CSV / JSON artifacts
```

## Ownership And Change Rules

| Concern | Single owner |
| --- | --- |
| Monthly production entrypoint | `scripts/run_legacy.py` |
| Legacy signal and annual Optuna logic | `src/alpharank/strategy/legacy.py` |
| Current Boosting profile | `src/alpharank/multihorizon/config.py` |
| Shared monthly liquidity/OHLC gate | `src/alpharank/data/price_eligibility.py` |
| Boosting data and target construction | `src/alpharank/multihorizon/data.py` |
| Walk-forward and purge | `src/alpharank/multihorizon/splits.py` |
| XGBoost fitting | `src/alpharank/multihorizon/modeling.py` |
| Shared holdings and simulation | `src/alpharank/portfolio/` |
| Common Legacy/Boosting lineage gate | `src/alpharank/replay/common_strategy.py` |
| Optional pre-ranking universes | `src/alpharank/replay/prediction_universes.py` |
| Causal trend eligibility audit | `src/alpharank/replay/trend_eligibility.py` |

Portfolio owns interactive monitoring and allocation views. AlphaRank publishes
only the underlying immutable calculations, manifests and audit artifacts.

Do not implement another local CAGR, Sharpe, drawdown, benchmark, portfolio
return, or lineage comparison. Signal changes belong to the method-specific
modules; everything after finalized holdings belongs to
`src/alpharank/portfolio/`.

## Validated Reference Run

The current same-data reference uses the composed package
`alpharank_input_20260827_122648_5bfbc1d3cb04`, whose prices and benchmark were
acquired through 26 August 2026. Legacy run `20260828_184601` declares
`no_sec_fundamentals_v1`; Boosting uses only the exact point-in-time Legacy
winner EMA catalogue. The common replay under
`outputs/no_sec_fresh_replay_20260828/common_replay` passes matching input
hashes, ticker exclusions, monthly price eligibility and terminal-entry gates.
Its complete realized holding calendar is August 2011 through July 2026;
Boosting has no OOS portfolio before August 2011.

On that exact calendar, with 10 bps times turnover for both strategies and no
simulated cost for SPY, native-universe CAGR is 19.9416% for Boosting Top 5,
19.9271% for Top 10, 18.8992% for Top 15, 17.8061% for Top 20, 19.6430% for
Legacy, and 14.3975% for SPY total return. The manifest records
`comparison_eligible=true`, `publication_eligible=true`, eight post-terminal
prediction rows blocked and zero selected censored return. Boosting remains a
research result, not a promotion into the canonical monthly production
workflow.

The retained 16 August PE-universe replay remains a diagnostic for SEC coverage
asymmetry. `src/alpharank/strategy/legacy_valuation.py` can reconstruct its
point-in-time `0 < PE < 100` universe when explicitly requested; the matched
Top 10 CAGR was 26.0726%, with 26.1535% volatility, 0.9204 Sharpe, and
-21.8392% maximum drawdown. Those figures do not describe the current no-SEC
default and are not a substitute for chronological out-of-sample validation.

Boosting retains 88,950 test predictions and exactly 88,950 SHAP rows over 181
decision months. SHAP is exhaustive, not sampled. There are 16 outer folds;
the H6 target is mature through decision January 2026, while February through
July are score-only H6 rows. July's one-month return is deliberately null
because August is incomplete.

### Completed-month boundary

Both methods share the same completed-month contract. Legacy truncates daily
price inputs before feature construction. Boosting may still score the final
completed decision month, but every target whose return window ends after that
month is forced to null. Such rows remain available for portfolio selection
and exhaustive SHAP; they are excluded from model metrics and realized
performance. This prevents a partial current month from becoming either a
one-month return or a mature six-month label.
