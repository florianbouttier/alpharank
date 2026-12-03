# Rentabilité brute SEC à la date de décision — 3 décembre 2026

**Rôle — preuve datée de recherche (`DATA-074`).**

La composition scellée `e0e6045a5b9b2702840a4f96c94618aecc708272adacfea8a2c2e843790ef95a`
ne permet de prouver aucune observation annuelle de rentabilité brute sur
l'univers hors échantillon de `METH-022`. Le contrôle conserve les 89 444
clés admissibles, toutes avec `gross_profitability = null` et le motif
`blocked_unverified_annual_source`. Le bras prix et fondamentaux reste
bloqué. La preuve porte sur la couverture des sources locales scellées.

## Couverture mesurée

| Univers contrôlé | Décisions | Clés uniques | Ratios prouvés |
| --- | ---: | ---: | ---: |
| Replay commun H6 après le filtre d'entrée terminale | 182, juillet 2011 à août 2026 | 89 444 | 0 |
| Grille de recherche avant le filtre d'entrée terminale | 256, mai 2005 à août 2026 | 122 376 | 0 |

Le replay commun `common_end_2026_09_trend` retient entre 453 et 504 clés
par décision. Les 89 953 prédictions H6 archivées incluent septembre 2026,
hors fenêtre achevée de cette comparaison. La commande prend le calendrier mensuel
Legacy dans le replay commun et applique le journal d'exclusion à l'entrée.
La première coupure est le 29 juillet 2011 à 20 h UTC et la dernière le
31 août 2026 à 20 h UTC. La grille de recherche fournie via `--decision-universe`
comprend les dates d'entraînement et d'évaluation. Elle commence le 31 mai
2005 à 20 h UTC, retient entre 427 et 504 clés mensuelles et ses 122 376
horodatages correspondent exactement à ceux recalculés depuis SPY. Ce contrôle
porte sur les candidats avant le filtre d'entrée et la maturité des cibles.

Le reçu est dans `outputs/sequence_research/DATA-074_20261203_common_coverage/`.
Il porte les SHA-256 des entrées, des deux modules de calcul, des sorties et
la version du runtime. La commande termine avec le code `1` après avoir écrit
les preuves lorsque la couverture est nulle.

| Fichier | SHA-256 |
| --- | --- |
| `manifest.json` | `b6f6502596d1cfb20fbc3498cff73743469142fbdd05adb277351ee3f68219c3` |
| `gross_profitability.parquet` | `2348c152daed590018b5c3daac6b5b4c97d0f7707859d882044fd44c84cad924` |
| `coverage_by_month.parquet` | `86e00980ee4a8f7d8d95f2198f4124a06dd15315a45cba9f784f1cb70f0be61b` |

Le contrôle de la grille complète est dans
`outputs/sequence_research/DATA-074_20261203_train_and_oos_coverage/`.
Son entrée `outputs/sequence_research/METH-022_20261203/candidate_keys.parquet`
a le SHA-256 `ca10e6c364087deeffee25d65625aa7765491a45820ddb200613217654cb0803`.

| Fichier | SHA-256 |
| --- | --- |
| `manifest.json` | `924c822659ae6976ee5e319dd52da93a7d455023f343b556c636841eeea71377` |
| `gross_profitability.parquet` | `536ce78a1653d3664dd80afe9869d58c8d839f4bd6b5fb3b6a51c0d14833e570` |
| `coverage_by_month.parquet` | `aece845753c6a788fc7dcd834ca23158f4888f31861346737f7e03fd4650f99e` |

Une seconde exécution sur les clés du run METH-022 retenu reproduit la table
des 122 376 valeurs nulles octet pour octet. Son reçu
`outputs/sequence_research/DATA-074_20261203_verified_grid/manifest.json`
porte le SHA-256 `525ce01d5559faed1fbf7337b4bd06528dbc49a82b4ccbe690f67deab6f50a11`.

```bash
python scripts/experiments/portfolio/run_sequence_profitability.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --output-dir outputs/sequence_research/DATA-074_20261203_common_coverage

python scripts/experiments/portfolio/run_sequence_profitability.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --decision-universe outputs/sequence_research/METH-022_20261203/candidate_keys.parquet \
  --output-dir outputs/sequence_research/DATA-074_20261203_train_and_oos_coverage
```

Choisir un nouveau `--output-dir` pour reproduire le reçu. Les Parquet ont
les mêmes octets avec le même runtime et les mêmes entrées. Le manifeste
mémorise le chemin et l'heure propres à chaque exécution.

## Origine du blocage

Le manifeste du replay commun rattache le run Legacy et son snapshot
immuable à la version SEC `20261031_151756`. Le manifeste SEC a le SHA-256
`4001cda622ebd150c68301a4d8fef364f2175826f9a284083ed65e7918f59b1d`.
Les deux tables effectivement liées proviennent de
`outputs/data_refresh_replay_20261031/sec_raw_version_candidate/`.

| Table | Lignes | SHA-256 | Preuve manquante |
| --- | ---: | --- | --- |
| `financials_sec_companyfacts.parquet` | 516 393 | `f639372f17ddd84a8ff367df2f3b99a9277dba910eb7505ddda2d6989ed8c881` | `accession_number` entièrement nul, début de période, unité, CIK, dimension de consolidation et heure d'acceptation absents |
| `financials_sec_filing.parquet` | 145 650 | `fd44591fca3d261bb1ded76db5274f573993240a702359f327cbfcc270400b9a` | Accessions conservées pour certaines lignes, début de période, unité, CIK, consolidation et heure d'acceptation absents |

La [projection Companyfacts historique](../../src/alpharank/data/open_source/sec.py)
retient des trimestres directs ou dérivés pour les faits de durée. Elle
emploie le total annuel pour calculer certains T4 puis déduplique par fin de
période. Le registre de versions de cette projection ne restaure donc ni les
contextes annuels d'origine, ni la totalité des versions publiées. Pour Apple,
le 31 octobre 2025 porte un `GrossProfit_derived_q4` de 48 341 000 000 avec
une fin projetée au 28 septembre, et un `Assets` de 359 241 000 000 avec une
fin fiscale au 27 septembre. Le formulaire `10-K` et cette date de dépôt
commune ne prouvent pas un numérateur annuel homogène.

Les en-têtes SEC conservés décrivent les dépôts, tandis que le
[contrat d'ingestion](../open_source_ingestion_architecture.md#production-source-refresh-contract)
documente l'absence de persistance locale des charges Companyfacts et des
documents XBRL. La source nécessaire est une archive officielle de contextes
annuels SEC par accession, avec les versions et les intervalles historiques
d'identité rattachés au même manifeste. Le contrôle n'a effectué aucune
acquisition réseau.

## Plus petit changement nécessaire à l'ingestion

1. Au prochain lot autorisé, écrire en parallèle de la projection trimestrielle
   les faits directs `GrossProfit` et `Assets` avant le choix de version et la
   réécriture des périodes dans `SecCompanyFactsClient.extract_financials`. Persister les
   preuves SEC par CIK et accession avec taxonomie, unité, dates de contexte
   exactes, valeur consolidée, formulaire, date officielle de dépôt et heure
   d'acceptation. Si le flux Companyfacts ne prouve pas l'original ou sa dimension,
   contrôler le contexte XBRL du dépôt correspondant. L'heure d'acceptation
   peut provenir des en-têtes SEC par accession.
2. Conserver les révisions d'une même fin fiscale dans une archive append-only
   et les intervalles historiques de correspondance ticker/CIK avec leur date
   de connaissance. Relier `financials_sec_annual_facts.parquet` et
   `sec_issuer_identity_intervals.parquet` et leurs sources officielles au
   manifeste SEC immuable. Rejouer ensuite les contrôles de couverture sur la
   même grille de recherche et sur le même univers d'évaluation.

Le rétablissement historique dépend des dépôts accessibles, des contextes
consolidés comparables et des identités des instruments actifs comme sortis.
Une absence de `GrossProfit` GAAP direct ou de preuve d'une version antérieure
laisse un null. Tester la couverture par secteur et par période avant de
comparer un bras incluant cette caractéristique.

## Contrat du calcul

- Une ligne par `(decision_month, ticker)` avec le CIK connu à la décision.
  L'intervalle de validité `effective_until` est exclusif. Deux CIK admissibles
  pour une même clé rendent la preuve ambiguë.
- Numérateur `us-gaap:GrossProfit`, fait consolidé direct en USD sur 350 à
  380 jours, et `us-gaap:Assets`, instantané consolidé en USD à la même fin
  fiscale et pour le même CIK. Formulaires `10-K` et `10-K/A` avec accession
  identifiable. La sélection retient le dernier exercice complet et la
  dernière version de chaque composant connue à la décision.
- Coupure à 16 h à New York lors de la dernière séance SPY observée dans
  le snapshot. La politique `sec-filing-availability-v1` impose 24 heures après
  l'acceptation SEC, ou 24 heures après 23 h 59 min 59 s à New York lorsque seule
  la date du dépôt est authentifiée. La paire devient disponible à la plus
  tardive des deux dates. Une révision ultérieure prend effet à sa propre date.
- Âge maximal de 550 jours calendaires depuis la fin fiscale. La valeur
  `Float64` est nulle lorsque la paire reste indisponible, périmée ou a un
  actif total non positif. Un bénéfice brut attesté de zéro conserve son zéro.
  Les statuts, périodes, valeurs, accessions et dates par composant restent
  visibles dans le Parquet de recherche.

Les tests ciblés couvrent la mutation d'une révision future, le délai de
disponibilité, la séparation des fins fiscales, le changement de CIK et
les refus sur preuve ambiguë ou dont le contenu ne correspond plus au hash.
La disponibilité synthétique vérifie le calcul et le chemin de lecture des
preuves. Le blocage observé sur le snapshot d'octobre demeure.
