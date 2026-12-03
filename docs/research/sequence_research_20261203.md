# Ridge, CNN et LSTM sur séquences de marché

**Rôle — preuve datée de recherche (`METH-022`, 3 décembre 2026).**

## Résultat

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

## Reproduction

Reçu du run `outputs/sequence_research/METH-022_20261203_qualified_inputs/manifest.json`
SHA-256 `f4b8971114b92a977265680f95a4edc06db0618afb74746be294e44947df6990`.
Le reçu d'exécution stricte porte le SHA-256
`83f98022c0e8b6edcdca96ca407736be945757e782f1456019e7852d52676c47`.
Les journaux, les poids, les scores et les hashes des paramètres s'y
retrouvent avec les fichiers `frozen_orders.parquet`, `scores.parquet` et
`folds.parquet`. La commande écrite signale le blocage par un code retour 1.

```bash
uv pip install --python .venv/bin/python 'torch==2.10.0'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONHASHSEED=0 \
  .venv/bin/python scripts/experiments/portfolio/run_sequence_research.py \
  --common-dir outputs/data_refresh_replay_20261031/replay_headc315821/candidate/common_end_2026_09_trend \
  --sector-release-dir data/warehouse/def/sector_history/sector_history_55fbc0c519ea \
  --output-dir outputs/sequence_research/METH-022_20261203_qualified_inputs
```
