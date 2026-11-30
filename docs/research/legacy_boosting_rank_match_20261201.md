# Choix des titres à allocation Legacy constante — 1er décembre 2026

**Rôle — preuve datée de recherche (`METH-021`).**

Sur les 182 mois d'août 2011 à septembre 2026, le classement Boosting H6
appliqué aux places et poids du panier Legacy Frequency réduit le rendement
annualisé de 0,97 point et ramène la baisse maximale de 25,57 % à 24,49 %.
L'intervalle de l'écart de rendement moyen inclut zéro. Cette expérience
mesure la sélection des titres sous l'allocation Legacy, avec des scores
Boosting déjà entraînés et un budget sectoriel fixé à chaque décision.

| Portefeuille | CAGR net | Volatilité | Max drawdown | Sharpe | Turnover mensuel moyen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy Frequency | 26,69 % | 28,00 % | −25,57 % | 0,88 | 41,47 % |
| Boosting aux poids sectoriels Legacy | 25,72 % | 28,27 % | −24,49 % | 0,84 | 50,53 % |

Le rendement net du challenger est supérieur sur 87 mois et inférieur sur
95. L'écart moyen annualisé est de −0,68 point, avec un IC à 95 % de −5,29
à +3,81 points par bootstrap circulaire apparié par blocs de 12 mois, 10 000 tirages,
seed 42. Cet écart est une différence de moyennes mensuelles multipliée
par 12, distincte de l'écart de CAGR. Il se décompose en −0,57 point brut
et −0,11 point de frais supplémentaires, en moyenne annualisée. Le Sharpe
du tableau suit la convention commune des rapports. Le CAGR du tableau est
annualisé sur les dates réelles du rapport HTML. La convention historique
`182 / 12` donne respectivement 26,70 % et 25,73 %.

Les 906 remplacements couvrent 2 645 places Legacy sur la fenêtre, à partir
de 89 444 prédictions admissibles après gate terminale. Le journal rapproche
le retour brut de chaque mois à la somme des contributions de ses
remplacements et rapproche le retour net en déduisant l'écart de frais,
à `1e-12` près. Pour septembre 2026, remplacer MRNA.US par PODD.US
sur une place santé à 16,67 % explique à lui seul −8,24 points de
rendement brut du portefeuille ce mois-là.

## Contrat et limites

- Témoin reproduit par le moteur commun jusqu'aux rendements, turnover, frais
  et benchmark mensuels. SPY total return à partir des prix ajustés. Frais
  linéaires de 10 pb multipliés par le turnover dans les deux bras.
- Les quatre pistes Legacy du run archivé n'appliquaient pas leur plafond
  sectoriel faute de référentiel à leur exécution. Le test fige l'exposition
  réellement détenue, selon les classifications SIC SEC disponibles à chaque
  décision. Il conserve aussi les 72 positions Legacy sans secteur connu sur
  58 mois. Les 1 969 observations sans classification sont inéligibles aux
  substitutions. Avancer le cutoff de 16h à 13h New York pour toutes les
  sessions change deux classifications parmi les candidats et reproduit
  exactement les positions, secteurs et poids retenus.
- Le rang reproduit le score brut Boosting, décroissant, puis le ticker
  croissant. Au sein d'un secteur, un nom retenu par les deux méthodes
  conserve son poids. Le meilleur nouveau nom reçoit la plus lourde place
  vacante. C'est l'effet de cette politique sur le panier Legacy, sous ses
  budgets sectoriels. Il reste dépendant notamment du risque pris à
  l'intérieur des secteurs et du choix historique du modèle H6.
- Le replay réutilise les scores hors échantillon de l'archive et sa
  convention mensuelle `legacy_month_only`. Il contrôle tous les
  rendements sélectionnés avant valorisation et refuse un retour non
  évaluable. La fenêtre se termine au dernier mois réalisé du replay commun.
  La sonde aux ouvertures retrouve les 2 645 entrées par bras, mais il manque
  huit sorties par bras (onze clés titre/séance distinctes) avant examen
  des contreparties terminales. Dans l'archive, ces positions restent
  évaluables avec une dernière cotation antérieure à la clôture SPY du mois.
  La qualification à horodatages d'exécution explicites relève de
  `REPLAY-017`. Ces résultats rétrospectifs ne sont pas un test prospectif
  indépendant du choix du H6 et n'autorisent aucune promotion.

## Lignée et reproduction

- Composition candidate `e0e6045a5b9b2702840a4f96c94618aecc708272adacfea8a2c2e843790ef95a`
  du 31 octobre 2026. Scores H6 `838e0246206940019e137c4e6b01a04fb38396f7949cbdbe370a9281a977da5f`.
- Référentiel sectoriel `55fbc0c519ea8b50d77fb87b7c0d62ef7ab02d6ee2694c0c2e4faf0f8b5eda84`,
  lu depuis le DEF scellé.
- Référence commune `replay_headc315821/candidate/common_end_2026_09_trend`.
  Le paquet `outputs/rank_match/METH-021_20261201_sealed` contient
  positions, rendements, substitutions, écarts de frais, bootstrap et
  hashes des sources et sorties. SHA-256 du manifeste
  `1a26c10300e3c1ca3d373dda95af0f831b264048fd9cf670c9ff712d4cba6d5d`.
  Deux exécutions avec la configuration ci-dessous reproduisent le manifeste
  et ses dix hashes d'artefacts octet pour octet.
- Rapport HTML canonique `outputs/performance_reports/METH-021_20261201_monthly/backtest_performance_report.html`,
  version `bt-7082677ecaed650e`, 14 séries et référence mensuelle navigable
  par le service local. SHA-256 du HTML
  `c71d6b62c3ce6d5a4291682f4e8458dc738380e713e2cc297bf7f7ed00e0a115`.
  SHA-256 du manifeste d'analyse
  `920cc540a7a85e0534fb308b57cfa6e33ff2c104c3da27059ef7408ffed1d266`.

```bash
PYTHONHASHSEED=0 POLARS_MAX_THREADS=1 .venv/bin/python scripts/experiments/portfolio/run_legacy_rank_match.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --sector-release-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --output-dir outputs/rank_match/METH-021_20261201_sealed

PYTHONHASHSEED=0 POLARS_MAX_THREADS=1 .venv/bin/python scripts/research/build_backtest_performance_report.py \
  --common-replay-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --legacy-run-dir outputs/data_refresh_replay_20261031/replay_head3b17eb7/candidate/legacy/2026-10-31/runs/20261031_175053 \
  --snapshot-manifest outputs/data_refresh_replay_20261031/composed_history/alpharank_input_20261031_161144_e0e6045a5b9b/snapshot_manifest.json \
  --portfolio-as-of-evidence outputs/data_refresh_replay_20261031/price_candidate/audit/benchmark_return_extension_audit.parquet \
  --sector-backtest-dir outputs/sector_champion_backtest/REPLAY-014_20261109 \
  --sector-history-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --rank-match-dir outputs/rank_match/METH-021_20261201_sealed \
  --analysis-frequency monthly_archive \
  --output-dir outputs/performance_reports/METH-021_20261201_monthly
```
