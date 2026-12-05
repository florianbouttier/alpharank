# Ridge, CNN et LSTM sur séquences de marché

**Rôle — preuve datée de recherche (`METH-022` et `METH-024`, 3 décembre 2026).**

## Résultat historique prix et volume (`METH-022`)

Le CNN et le LSTM classent mieux les cibles H6 identifiées dans cette archive.
Le backtest économique intégral a rendu le statut `blocked_opening`. Il
conserve les ordres et les journaux, sans série de performance.

| Bras | AUC ROC H6 | Précision moyenne H6 | Positions au décile H6 | Substitutions sur 2 645 places |
| --- | ---: | ---: | ---: | ---: |
| Legacy Frequency | — | — | 21,52 % | 0 |
| Boosting H6 archive | 0,6000 | 0,1731 | 22,62 % | 906 |
| Ridge | 0,6100 | 0,1750 | 20,86 % | 2 041 |
| CNN | 0,6645 | 0,1999 | 22,82 % | 1 956 |
| LSTM | 0,6510 | 0,1912 | 22,74 % | 2 005 |

Les AUC et précisions sont des moyennes des métriques calculées séparément
chaque mois sur les mêmes 85 679 étiquettes identifiées après le filtre
terminal, sur 177 mois. La fréquence positive de référence est de 9,53 % en
moyenne par mois. La dernière colonne compte les substitutions figées.
La part de titres au décile H6 utilise chaque panier figé et uniquement ses
titres aux étiquettes identifiées, soit 2 538 à 2 563 selon le bras.
Cette part mesure le décile à six mois et non le rendement de détention
du mois suivant. Les données de cette fenêtre ont déjà servi à la recherche.

Les 16 folds reconstruisent 89 453 scores OOS par modèle. Après le filtre
terminal commun, 89 444 candidats restent classables. Sur la grille complète,
118 416 cibles sont identifiées, 725 fins exactes manquent, 725 classements
sont ambigus et 2 510 cibles restent immatures. Ridge a convergé dans les
16 folds avec un maximum de 264 itérations. Les logits et les tables de
validation du CNN et du LSTM sont identiques entre deux exécutions.

Sur 13 225 intentions, le moteur a observé 13 211 entrées et recensé
14 ouvertures manquantes. Parmi les lignes ouvertes, 21 sorties n'ont
pas de cotation probante et une contrepartie est hors du contrat de
valorisation actuel. Sept autres événements terminaux ont été résolus
par le moteur. Le témoin Legacy seul bloque sur quatre sorties. Aucun
mois, poids ou titre sélectionné n'a été retiré pour calculer des KPI.

## Protocole

La composition candidate d'octobre
`e0e6045a5b9b2702840a4f96c94618aecc708272adacfea8a2c2e843790ef95a`
est la même que celle du [diagnostic METH-021](legacy_boosting_rank_match_20261201.md).
Les trois nouveaux modèles apprennent la même cible H6 avec la même frontière
de temps et les mêmes données. Le H6 Boosting archivé est un témoin séparé.
Ses facteurs EMA et sa politique de cible censurée lui sont propres.

- Les entrées couvrent les 63 dernières séances SPY. Les quatre séries
  sont le rendement logarithmique relatif à SPY, le rendement intrajournalier,
  l'amplitude haut/bas et le changement logarithmique du volume. Chaque série
  a un masque d'observation. Aucune cotation n'est propagée sur une séance
  manquante. Les normalisations sont ajustées uniquement sur le train et
  les niveaux de prix ajustés ne sont jamais des entrées du modèle.
- Les membres et la liquidité suivent le replay commun. La reconstruction
  retrouve exactement les 89 453 clés Boosting avant la gate terminale sur
  les 182 mois de décision de juillet 2011 à août 2026. La dernière séance
  SPY observée à 16h New York borne les informations du jour. Le calendrier
  historique d'annonce de la composition de l'indice reste celui du snapshot.
- Une cible H6 mobilise uniquement des cours ajustés à la séance commune
  exacte de départ et de fin. Si des fins de période manquent, on calcule le
  rang dans les deux cas extrêmes, toutes les lignes inconnues devant le
  titre puis toutes derrière. Un titre reçoit une étiquette uniquement
  quand les deux classements donnent la même appartenance au décile.
  Les cibles non identifiées sont auditées. Elles ne filtrent jamais
  l'univers classé au test.
- Entraînement initial à partir de mai 2005, validation de six mois, test de
  douze mois, purges du moteur H6 et dernier bloc partiel. Chaque cible
  utilisée en train et validation est mûre au cutoff suivant. Ridge utilise
  une logistique L2. Le CNN et le LSTM à une couche ont une largeur de 16
  et au plus huit époques. L'arrêt est décidé sur la perte de validation.
  Le fit et le score s'exécutent sur CPU avec des seeds fixées.
  La limite Ridge de 200 itérations a été atteinte dans la sonde technique.
  Le rejeu porté à 1 000 conserve exactement l'objectif L2 et échoue s'il
  atteint à nouveau cette limite. La sonde reste archivée.
- Chaque bras reçoit les mêmes places et poids sectoriels Legacy. Les
  secteurs sont connus à la décision. Les positions sans secteur connu
  restent dans les deux bras. Les 182 mois de détention sont verrouillés,
  d'août 2011 à septembre 2026. Les intentions sont figées avant toute
  consultation des cours d'ouverture de détention. Le moteur commun applique
  ouverture à ouverture, SPY total return et les coûts v2 identiques.

## Pièces de valorisation examinées

### Cours d'entrée manquants

Les 14 refus d'entrée `opening_quote_unavailable` de `METH-022` couvrent
10 couples titre et date. La table de prix scellée ne contient aucune barre
sur ces couples et SPY dispose bien de son ouverture à chaque date. Le
journal n'attribue aucune suspension à ces 14 ordres. Un cours absent ne
suffit donc pas à établir que le titre était non négociable.

Le 29 juin 2012 à la clôture de référence, COV.US restait éligible sur
l'historique observé du mois. CNN, LSTM et Ridge le choisissaient pour
l'ouverture du 2 juillet. SPY ouvre ce jour-là à 136,48 USD brut. La
dernière barre COV du snapshot date du 15 juin, avec une clôture brute à
52,93 USD. Les 11 barres de juin et 167,09 M USD de volume médian en
dollars passent le filtre commun malgré dix séances sans barre avant la
décision. Les séquences masquent ces séances. Le communiqué de Medtronic
confirme l'arrêt de cotation de Covidien en janvier 2015. L'archive est
donc insuffisante pour estimer l'exécution COV en juillet 2012.
[Communiqué déposé à la SEC](https://www.sec.gov/Archives/edgar/data/1613103/000119312515021837/d859367dex991.htm).

Le replay conserve le poids et le titre prévus. Employer la clôture du
15 juin simulerait un achat avant la décision. Décaler l'ordre changerait
la période détenue. Remplacer le titre ou redistribuer son poids à la
lecture de la cotation réaliserait une autre règle d'allocation. Le moteur
déclare les rendements et la trajectoire de capital incomplets jusqu'à
réconciliation des bornes d'entrée et de sortie.

### Valorisation de sortie

L'archive conserve plusieurs opérations terminales hors registre de
valorisation actif. GMCR dispose d'une preuve de règlement à 92 USD.
Pour APC, les 59 USD et les 0,2934 actions OXY sont documentés et le snapshot
contient l'ouverture OXY du 3 septembre 2019. Pour TSS, l'échange de 0,8101
action GPN est documenté et le snapshot contient l'ouverture GPN du
1er octobre 2019. Ces cas demandent une qualification des contreparties et
des droits associés dans le registre commun. [GMCR](https://www.sec.gov/Archives/edgar/data/909954/000110465916102088/a16-5728_1ex99d1.htm) ·
[APC](https://www.sec.gov/Archives/edgar/data/773910/000095015719000863/form8k.htm) ·
[TSS](https://www.sec.gov/Archives/edgar/data/876661/000087666119000970/ruleprovisionnotice.htm).

Abiomed comportait 380 USD cash et un droit conditionnel non négociable
pouvant payer jusqu'à 35 USD. L'estimation d'un fonds à fin décembre est une
juste valeur comptable de niveau 3. Elle ne donne aucun cours d'exécution
à l'ouverture de janvier. Le replay garde la ligne bloquée.
[8-K Abiomed](https://www.sec.gov/Archives/edgar/data/815094/000119312522311074/d353287d8k.htm) ·
[Déclaration du fonds à la SEC](https://www.sec.gov/Archives/edgar/data/1105446/000175272423049190/NPORT_D8C4_82686027_1222.htm).

## Reproduction historique prix et volume

Reçu du run `outputs/sequence_research/METH-022_20261203_qualified_inputs/manifest.json`
SHA-256 `f4b8971114b92a977265680f95a4edc06db0618afb74746be294e44947df6990`.
Le reçu d'exécution stricte porte le SHA-256
`83f98022c0e8b6edcdca96ca407736be945757e782f1456019e7852d52676c47`.
Les journaux, les poids, les scores et les hashes des paramètres s'y
retrouvent avec les fichiers `frozen_orders.parquet`, `scores.parquet` et
`folds.parquet`. La commande de reproduction ci-dessous utilise la version
`f1f840eb7f9be899bc5dd552e2c500a4db2b98f0` des modèles prix et volume.
La commande signale le blocage par un code retour 1.

```bash
uv pip install --python .venv/bin/python 'torch==2.10.0'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONHASHSEED=0 \
  .venv/bin/python scripts/experiments/portfolio/run_sequence_research.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --sector-release-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --output-dir outputs/sequence_research/METH-022_price_volume_reproduction
```

## Ablation prix seul (`METH-024`)

Ridge, CNN et LSTM réapprennent sur 63 séances avec trois mesures de prix
et leurs trois masques. La première mesure est la différence des rendements
logarithmiques ajustés entre le titre et SPY. Les deux autres sont
`log(close / open)` et `log(high / low)`. Le filtre d'univers applique
toujours la liquidité commune connue à la décision. Les étiquettes H6, les
folds, le poids par secteur, le calendrier d'exécution et le barème de frais
suivent le protocole précédent. Les facteurs EMA du Boosting archivé lui
restent propres. Le passage de huit à six canaux réduit aussi la dimension
des entrées ajustées par les modèles.

Les 16 folds ont produit 89 453 scores par modèle avant le filtre terminal
commun. Les clés des scores sont identiques à celles du run précédent.
Le ledger des cibles et les clés candidates sont identiques octet pour octet.
Les intentions Legacy et Boosting archivées ont été rapprochées ligne par
ligne. Ridge a convergé sur tous les folds en 181 itérations au maximum.
Le tableau reprend les 85 679 étiquettes identifiées des mêmes 177 mois.

| Bras | AUC ROC H6 | Précision moyenne H6 | Positions au décile H6 | Substitutions sur 2 645 places |
| --- | ---: | ---: | ---: | ---: |
| Legacy Frequency | — | — | 21,52 % | 0 |
| Boosting H6 archive | 0,6000 | 0,1731 | 22,62 % | 906 |
| Ridge | 0,6139 | 0,1788 | 21,81 % | 2 019 |
| CNN | 0,6646 | 0,2040 | 24,34 % | 1 927 |
| LSTM | 0,6507 | 0,1935 | 22,56 % | 1 972 |

Le CNN reste en tête sur les mesures de classement H6 et sa part de titres
au décile H6 passe de 22,82 % à 24,34 %. Le résultat utilise les étiquettes
identifiées des paniers figés sur la même fenêtre rétrospective. La cible à
six mois et le rendement du portefeuille détenu un mois mesurent deux
résultats différents.

Le statut `blocked_opening` couvre 13 entrées sur 13 225 intentions, soit
une pour le CNN, quatre pour le LSTM et huit pour Ridge. Les huit couples
titre et date sont absents de la table des cours et toutes les ouvertures
SPY correspondantes sont observées. Les trois ordres COV du 2 juillet 2012
subsistent. Les dix autres ordres concernent une transition de symbole
et six acquisitions rendues publiques avant la décision. Le registre
actif ne couvre pas ces événements. L'ordre du 1er novembre 2023 sur
Activision en est un exemple. L'acquisition du 13 octobre avait déjà été
déposée à la SEC.
[Avis de changement de symbole Yahoo](https://nasdaqtrader.com/TraderNews.aspx?id=ETA2017-128) ·
[8-K Activision Blizzard](https://www.sec.gov/Archives/edgar/data/718877/000110465923108985/tm2328253d1_8k.htm).

Parmi les 13 212 entrées observées, sept sorties terminales sont résolues et
18 prix de sortie manquent, dont GMCR, APC, TSS et ABMD chez Legacy. Les
182 mois et les intentions sont conservés dans le journal complet. Le
moteur laisse les performances mensuelles indéterminées et sort avec le
code 1 après écriture du reçu et des journaux.

Le [nouveau test de séquence](../../tests/replay/test_sequence_panel.py)
vérifie l'identité du tenseur avec ou sans colonne de volume. Les 25 tests
du panel, des modèles, de la sélection appariée et de l'exécution passent,
ainsi que les 49 tests CI, Ruff, mypy et les contrôles de documentation et
d'inventaires.

Le run `outputs/sequence_research/METH-024_20261203_price_only` publie
localement `manifest.json` de SHA-256
`fa55a16bdebad6ddd8acfd248c28cd55825f5474fc829577fd9e9f2f4dc5331c`.
Le reçu `strict_execution/sequence_execution_receipt.json` porte le SHA-256
`bf7684744b89bd29a51aac0d68b554cac5ae39129a423f7a0ee404434342791d`.
Tous les hashes des artefacts du manifeste ont été recalculés. La provenance
inclut le diff de travail et les empreintes des fichiers exécutés.

La recette utilise la même archive avec une destination vierge.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONHASHSEED=0 \
  .venv/bin/python scripts/experiments/portfolio/run_sequence_research.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --sector-release-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --output-dir outputs/sequence_research/METH-024_price_only_reproduction
```

## Rejeu cash et sorties terminales (METH-025)

Le 5 décembre 2026, les 13 225 intentions scellées de l'ablation prix seul
ont été rejouées sur les mêmes 182 mois de détention, d'août 2011 à septembre
2026. La dernière sortie utilise l'ouverture du 1er octobre 2026. Les cinq
bras partagent la composition candidate d'octobre, SPY total return et 10 pb
par unité de turnover unidirectionnel, déduits avant réinvestissement. Le
reçu strict de `METH-024` et ses journaux restent consultables séparément.

Les 13 achats refusés se réconcilient avec 11 poches de cash par bras et mois.
Le cash ne rapporte rien pendant la période et chaque poids investi reste
celui de l'intention. Les journaux gardent le rendement observé à `null`
et un rendement de scénario de 0 % sur le cash. À titre d'exemple,
les deux refus Ridge de juillet 2017 laissent 17,24 % du panier en USD.
Un refus pour un titre porté depuis le mois précédent bloque ce scénario.

| Sorties manquantes dans le replay strict | Traitement dans la mart | Lignes |
| --- | --- | ---: |
| GMCR, CSRA | Cash contractuel en USD | 4 |
| APC, TSS, RTN, PXD | Actions du successeur à l'ouverture exacte, plus espèces et droits à dividende documentés | 10 |
| ABMD | 380 USD contractuels. Le scénario crédite zéro au droit non négociable encore soumis à conditions. | 1 |
| SIVB | Dépréciation de scénario de 100 % à la borne du 3 avril 2023 après le dépôt de bilan. | 3 |

La configuration fixe pour chaque opération les identifiants, dates,
montants et pièces primaires. Les cours des successeurs viennent des
ouvertures du snapshot scellé. Pour PXD, la créance de dividende XOM est
comptée à sa valeur nominale au rééquilibrage,
sept jours avant son paiement, dans l'hypothèse de cash immédiatement
réinvestissable. Le cours OTC SIVBQ du 3 avril n'est pas vérifié dans la
composition. La dépréciation SIVB mesure un scénario de perte totale,
distinct d'une transaction ou d'une liquidation constatée à cette date.
Le CVR ABMD est conservé dans les preuves à part du cash contractuel et
son upside éventuel est exclu. [Hypothèses et sources des huit événements](../../configs/research/sequence_terminal_settlements_v1.json).

| Bras | CAGR net | Sharpe mensuel annualisé | Drawdown sur bornes mensuelles |
| --- | ---: | ---: | ---: |
| Legacy Frequency | 25,70 % | 0,86 | −24,04 % |
| Boosting H6 archive | 24,12 % | 0,78 | −27,94 % |
| Ridge | 20,29 % | 0,57 | −36,20 % |
| LSTM | 16,96 % | 0,46 | −34,76 % |
| CNN | 16,23 % | 0,44 | −38,33 % |
| SPY | 14,33 % | 0,84 | −23,31 % |

Le bootstrap apparié circulaire sur blocs de douze mois utilise 10 000
tirages et la seed 42. L'écart de rendement moyen net annualisé vis-à-vis
de Legacy est de −1,08 point pour Boosting, −3,08 pour Ridge, −5,95 pour
LSTM et −6,50 pour CNN. Les quatre intervalles à 95 % incluent zéro. Ils
portent sur une fenêtre rétrospective déjà utilisée en recherche et sur
les hypothèses de valorisation retenues. Le classement du CNN sur la
cible H6 ne se retrouve pas sur les portefeuilles détenus un mois.

Les artefacts locaux de `outputs/sequence_research/METH-025_20261205_verified` lient
le snapshot, les intentions et les journaux stricts par leurs empreintes.
Le manifeste du rejeu porte le SHA-256
`96b5d6d467340c0703a8bcc0c60c3ba2b2023ac496a58eaf4dc987b7a6a19cfc`.
`paired_legacy_bootstrap.parquet` porte le SHA-256
`991ef7bf7a1d779ba158398438edddbfa837f5a7330b039ee339e4a5995d689f`.
Les deux exécutions réconcilient les poids et produisent les mêmes fichiers
économiques octet pour octet. Les artefacts de provenance sont propres à
chaque exécution.

Le rapport canonique `backtest_performance_report.html` se trouve sous
`outputs/performance_reports/METH-025_20261205_verified`. Il porte le SHA-256
`2bebe62bda17c7734dc65855dc6568635d46d583e09a3cb2ea01001de495f017`.
Le manifeste d'analyse porte le SHA-256
`d1f6ce45afa822bda041ac9cf1fdddaab9cd93fdc56ef6315cabd33f25f844ad`.
Le rapport conserve les dates, les positions, les KPI mensuels, les
combinaisons et les sources de valorisation du scénario.
Le HTML et la requête mensuelle du service local renvoient HTTP 200. Les
168 tests portefeuille, replay et reporting passent, ainsi que les 18
tests JavaScript qui couvrent l'interface canonique.

```bash
POLARS_MAX_THREADS=1 PYTHONHASHSEED=0 \
  .venv/bin/python scripts/experiments/portfolio/run_sequence_cash_replay.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --sector-release-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --sealed-study outputs/sequence_research/METH-024_20261203_price_only \
  --settlement-config configs/research/sequence_terminal_settlements_v1.json \
  --output-dir outputs/sequence_research/METH-025_cash_terminal_reproduction \
  --report-dir outputs/performance_reports/METH-025_cash_terminal_reproduction
```
