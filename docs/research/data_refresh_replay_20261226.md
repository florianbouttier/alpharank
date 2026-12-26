# Portefeuille 2026 à la clôture du 24 décembre

Le 26 décembre, `REPLAY-021` mesure les cibles mensuelles de recherche sur
l’année en cours. Les mois de janvier à novembre sont terminés. Décembre
reste provisoire. Tout le suivi est isolé sous
`outputs/data_refresh_replay_20261226/` et
`outputs/performance_reports/portefeuille_20261226/`.

## Admission des sources

L’acquisition nocturne `20261226_011506` couvre les cours du 24 décembre.
Le calendrier de composition validé s’arrête en novembre et la dernière date
commune aux membres de ce calendrier est le 1er décembre. Le contrôle de
fraîcheur a donc arrêté la publication. Le diagnostic séparé du calendrier
de décembre a conservé les 2 012 observations de référence aux quatre dates
historiques vérifiées. Les clôtures des 503 membres ont été retrouvées,
dont 499 dans les données de la nuit et quatre compléments Yahoo pour SN,
RKT, LNG et ROIV. Les 35 titres sélectionnés ont tous un cours vérifié.

Les cinq tables SEC du 26 décembre ont été reconstituées séparément.
Pour Companyfacts, 512 588 observations reçues pour 728 symboles portent
l’historique à 521 211 versions. Le dernier dépôt observé date du 22 décembre.
Le garde à 730 jours refuse les changements antérieurs au 26 décembre 2024
sur les résultats, le bilan, les flux, les actions et les bénéfices par action.
Le contrôle `audit_refresh_replay.py --failed-refresh-run` sur les preuves
réunies de cette acquisition et du rejet SEC conclut à `blocked_before_replay`.
Aucune dérogation. Aucune entrée du modèle publiée à partir de ces sources.

Le pointeur de production référence toujours `9a2058c98ecd` du 20 août.
Le rejeu décrit ici utilise exclusivement le [candidat scellé du 6 décembre](data_refresh_replay_20261206.md)
`5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678`.
Les prix du modèle s’arrêtent le 1er décembre pour la décision du 30 novembre.
Le dernier dépôt retenu date du 30 octobre. Il a 55 jours à la valorisation,
au-delà de la fenêtre de 45 jours du précédent exercice. Les prix de suivi
servent à mesurer un panier figé. Aucun signal du 31 décembre n’est formé.

## Méthode et contrôles

Le répertoire isolé `runtime/` pointe sur le code
`df68b8d881a0ba622649776b0eca42c512973f3f`. Le pilote
`runtime/outputs/december/models/run_classical_models.py` reprend celui
du 6 décembre. La vérification préalable couvre les neuf fichiers scellés
et les 51 cours restaurés de TTD. Le modèle Legacy démarre en janvier 2010
avec 30 essais par calibration, un seul processus et sans checkpoint.
Boosting H6 emploie le profil du comparatif commun. Les deux allocations
sectorielles s’appuient sur `sector_history_55fbc0c519ea`.

Le run Legacy `20261226_134310` passe la validation stricte du code et
retrouve les 12 474 lignes détaillées du 6 décembre à 10⁻¹² près.
Le premier démarrage H6 a échoué avant entraînement faute de résolution de
la dépendance locale mlcraft. Il est conservé sous `interrupted_before_training/`.
La reprise emploie la source locale via `MLCRAFT_SRC`, avec état des sources
haché. Les reçus de reprise héritaient du libellé Legacy. La réexécution des
trois validateurs dans `verified_receipts/` a corrigé les libellés, en contrôlant
l’identité de tous les autres champs. Les reçus initiaux sont conservés.

Le rapprochement au 30 novembre avec le rejeu du 6 décembre donne
`identical_historical_portfolios`. Les 90 957 prédictions H6, les 30 264
lignes de détention du moteur commun et les deux allocations sectorielles
de 925 lignes correspondent à 10⁻¹² près. La comparaison inter-vintages
retrouve les 120 lignes du dernier panier commun, puis la comparaison
étendue retrouve exactement les titres et poids des 130 lignes des douze
stratégies, soit 35 actions distinctes. Le rapport contient 184 mois
d’août 2011 à novembre 2026, 13 séries, 2 392 rendements et 25 568 positions
historiques. Écart absolu maximal de rendement 5,56 × 10⁻¹⁷.
Les contrôles de sélection et les hypothèses historiques ne sont pas
requalifiés par cette seule parité mécanique.

Ce contrôle sur entrée identique ne résout pas la dérive entre les versions
d’octobre et de décembre. Le [rejeu précédent](data_refresh_replay_20261206.md)
recense 14 substitutions sur huit stratégies. Dans le Top 10 natif d’octobre,
CRWD remplace HPE par rapport au calcul du 31 octobre, soit un transfert de
deux points du portefeuille total. Les archives disponibles au cours du mois
sont comparées aux cibles reconstruites dans `comparaison_aux_archives.csv`.
Elles couvrent août, septembre, octobre et décembre. Le [suivi du 23 novembre](data_refresh_replay_20261123.md)
valorisait encore le panier d’octobre. Le comparatif 2026 reste rétrospectif.

## Valorisation du portefeuille mixte

Le portefeuille rétablit chaque mois 20 % de Legacy Fréquence, 20 % de
Boosting Top 10 natif, 40 % de SPY et 20 % de VGK. Le moteur commun
`simulate_weighted_portfolio` reporte les poids après performance de novembre
pour calculer la rotation du 1er décembre sur une table de valorisation
distincte, avec la convention mensuelle historique. Les deux stratégies
supportent 10 points de base par unité de rotation. Il n’y a pas de compensation
entre les poches, de frais sur les ETF ou sur les transferts, de coût du change
ni d’impôt personnel simulé.

`build_daily_ledger`, `combine_daily_sleeves` et `daily_period_analysis`
mesurent les rendements de clôture à clôture. Les rendements de décembre
partent du 30 novembre. Le suivi brut du rapport canonique part quant à lui
du 1er décembre. Le taux de référence [BCE](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html)
en dollars par euro est celui du jour ou le dernier connu. La série passe
de 1,1750 à 1,0695 et deux dates utilisent la publication précédente.

Le flux Yahoo de VGK ne reflétait pas la distribution de 0,9436 USD du
18 décembre confirmée par [Stock Analysis](https://stockanalysis.com/etf/vgk/dividend/)
et [MarketBeat](https://www.marketbeat.com/stocks/NYSEARCA/VGK/dividend/).
La copie de valorisation applique le facteur 0,9886804223477558 aux 14 cours
ajustés antérieurs du panneau récent, ancre du 30 novembre comprise. Les
689 autres lignes sont identiques. Les trois distributions précédentes
étaient déjà prises en compte. Les données brutes sont conservées.

La vérification indépendante des 4 333 clés sur 248 dates comprend les
clôtures des 53 actions détenues aux dates utiles et des deux ETF. Les 40
marques WBD proviennent de deux archives concordantes avant la sortie du titre.
Les cours de MOH et TTD ont été complétés séparément. Le changement d’échelle
de SNDK est cohérent avec la division par huit. Aucun intervalle de détention
du mix ne traverse cette opération. L’écart maximal sur les 3 713 variations
journalières contrôlées des actions et de SPY jusqu’en novembre vaut
0,053 point de base sur MU le 19 août. La nouvelle valorisation à titres
inchangés diffère de moins de 0,00000034 par unité initiale en EUR.
Le mix de 2026 n’utilise aucun cours estimé sur ses 247 séances.

| Mesure du 31 décembre 2025 au 24 décembre 2026 | Mix | SPY |
| --- | ---: | ---: |
| Rendement EUR | +66,79 % | +20,58 % |
| Rendement USD | +51,81 % | +9,76 % |
| Volatilité annualisée EUR | 23,39 % | 16,03 % |
| Baisse maximale EUR | −10,33 % | −9,81 % |
| Décembre provisoire EUR | +4,28 % | +3,21 % |

L’assemblage historique inclut les cours estimés explicitement signalés
dans le rapport en dehors de 2026. La baisse maximale du mix en EUR depuis
août 2011 atteint 34,73 %. La sélection des stratégies après examen des
rendements et les changements de données entre versions limitent la portée
prédictive des résultats. Aucune promotion de Boosting, modification du
pointeur, opération de courtage ou prévision d’exécution.

## Rapport et preuves

Le livrable local est `rapport/backtest_performance_report.html` dans le
répertoire de performance daté. Le rendu utilise le code de présentation
hors ligne présent dans le répertoire principal. Ses changements préexistants
restent distincts de cette preuve. Le panneau 2026 ajoute les douze paniers
agrégés, les comparaisons aux archives, les indicateurs EUR et USD et les
scénarios de fin décembre. Le reçu local `manifest.json` lie les fichiers
du calcul et du rapport. Les données et le dimensionnement individuel restent
hors Git.

Les 79 tests ciblés couvrent le moteur quotidien, le service de rapport, le
suivi figé, le rapport de performance, les allocations et backtests sectoriels
ainsi que la dérive au refresh. Un avertissement NumPy concerne le cas de deux
rendements constants. Le chargement du catalogue vérifie les neuf versions.
Chromium hors connexion valide les douze paniers, 39 indicateurs, 23 séries
du panneau de comparaison et le passage EUR/USD aux largeurs 1 440 et 390 px.
Aucune requête externe ni erreur de page. La vue allégée a son contrôle mobile
distinct. Le retour au rapport antérieur reste possible sans changer les données.

| Preuve locale | SHA-256 |
| --- | --- |
| Contrôle SEC | `9e12cce7f0ae6198eb7c775ed17d5f1f4bc71b2b8cca538e5a817ea5b02a5f8f` |
| Rejet avant rejeu | `3c1bff60c45b2fbd9a72fb1cc8dc6e7a85d0ad69588260875814abfbe8b70efc` |
| Reçu des modèles vérifié | `71e001347d7d526edec3e9a27fc226068a72f2fa13837d7d626bd6fd52af3654` |
| Inter-vintages | `036a41022898b1fb23774a9e16148b53bc83bc4c9e2229ee41446e78a7abdee2` |
| Comparaison étendue JSON | `98fce431c778741f4d5d7aad586b74d9e993e34ecfc003fc575e6b2179be1c51` |
| Comparaison étendue HTML | `58e2cafae1e1f7c82cb2a8f3b20dea58d66ae9d9d20c0f180e839139d4b79941` |
| Cours de contrôle 2026 | `a8ba6913faf1994169a88a1d581f97baf28edf9590969d60eebcec0ddb73a0fb` |
| Contrôle de valorisation | `a5a52103b13e2dbd4cea36c670035cdd22500d185650bce89675e81ea83f98e8` |
| HTML complet | `315ad21472d41a9df3d5686c47612cf1bd8d3c2966db7afd78cdc2e579a688b6` |
| Catalogue des versions | `0eaadee12ac6d282428ce685edcd8f3dad6b5d2e0531deab98db0aa82808b88f` |
| Manifeste de livraison | `7e86cedbe18e41c8cb2ea14fde24d98f1e0fa4d99e1525f72b16a21451c0bbec` |
