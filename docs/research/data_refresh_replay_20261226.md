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

## Clôture anticipée du 24 décembre 2026

Le 28 décembre, `REPLAY-024` simule une décision de fin de mois anticipée
à la [clôture du 24 décembre à 13 h à New York](https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/).
Le 25 était férié. Les 18 séances de décembre jusqu’au 24 servent à recalculer
les deux sélections. Janvier est l’étiquette du mois suivant. Une entrée
avant la clôture du 31 décembre s’écarte du calendrier mensuel classique.

**Statut de recherche.** La tentative `20261227_011506` est bloquée avant
publication. Son calendrier officiel s’arrête en novembre et la dernière
date commune obtenue sur cet ancien univers est le 1er décembre. Le rejet
SEC décrit plus haut reste en vigueur. Les deux profils utilisent les prix,
sans valorisation par les fondamentaux refusés. Aucun changement de pointeur,
d’apprentissage, de score historique publié ou de portefeuille officiel.

### Entrées et vérifications

- Le calcul local sous `outputs/anticipation_20261224/` utilise le code
  `2af20c1`. Les neuf empreintes du candidat `5d388a9cc4ae` sont vérifiées.
  Pour 499 membres et SPY, les rendements ajustés des cours Yahoo reçus
  le 27 prolongent le préfixe scellé au 1er décembre via
  `_scale_tail_from_validated_anchor`. À la jonction du 30 novembre au
  1er décembre, l’écart absolu maximal de rendement vaut 9,06 × 10⁻⁸ au plus.
  Conserver séparément les prix négociés non ajustés pour le dimensionnement.
- Le calendrier reconstitué au 24 intègre les changements S&P DJI du
  [2 décembre](https://press.spglobal.com/2026-11-23-SharkNinja-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600),
  du [4 décembre](https://press.spglobal.com/2026-12-01-Rocket-Companies-Set-to-Join-S-P-500)
  et du [21 décembre](https://press.spglobal.com/2026-12-04-Cheniere-Energy-and-Roivant-Sciences-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600).
  Le 28, une extraction Yahoo complète depuis 2005 ou le début disponible,
  bornée au 24, complète SN, RKT, LNG et ROIV. Les 19 observations communes
  par entrant, ancre incluse, concordent à moins de 1 point de base sur
  les prix contrôlés. Les 503 clôtures du 24 concordent avec le contrôle
  d’univers du 26. Les observations reçues après la séance peuvent inclure
  des révisions. Ce calcul ne certifie pas leur disponibilité en temps réel.
- 502 titres sont admissibles après exclusion de `SW.US`. Legacy reprend
  les quatre calibrations de janvier 2026 du run `20261226_134310`, sans
  contrainte sectorielle active. Boosting H6 réutilise le modèle du pli 16.
  La prolongation du calendrier à décembre conserve les bornes d’entraînement
  et de validation de ce pli. Aucun rendement de janvier ne filtre les titres.
- En revenant à la dernière décision antérieure du 30 novembre avec les
  nouvelles entrées, les dix titres, votes et poids de Legacy, les 502 scores
  et les dix titres, rangs et poids de Boosting concordent exactement.
  Ce contrôle ciblé laisse ouverts les écarts historiques des anciens millésimes.

### Cible théorique avant arrondi

| Source | Poids du portefeuille | Sélection |
| --- | ---: | --- |
| Legacy Fréquence | 20 % | 4 votes chacun pour BIIB, MRNA, OKTA, PANW et SN, 2 pour CRL, 1 pour CRWD et ROIV, sur 24 votes |
| Boosting Top 10 natif | 20 % | MRNA, SN, FIS, FICO, OKTA, DELL, PANW, COIN, CRWD et CHTR dans cet ordre, équipondérés |
| S&P 500 | 40 % | Référence SPY, dimensionnement en [CSPX Amsterdam](https://live.euronext.com/en/product/etfs/IE00B5BMR087-XAMS) |
| Europe | 20 % | Référence VGK, dimensionnement en [IMEU Amsterdam](https://live.euronext.com/en/product/etfs/IE00B1YZSC51-XAMS) |

La fonction `source_anchor` consolide 13 actions, dont cinq communes.
Cette référence conserve les poids d’origine. Les variantes de
[diversification](diversification_20261227.md) restent distinctes.
Sur les 252 variations précédant la séance du signal, PANW et CRWD ont
une corrélation brute de 0,863 et une corrélation de 0,847 sur leurs
rendements diminués de ceux de SPY. Les poids directs de PANW, CRWD et
OKTA totalisent 13,5 % avant exposition indirecte via les indices.

Les deux ETF UCITS peuvent s’écarter des références historiques. Les quinze
clôtures ont été vérifiées par une nouvelle requête Yahoo. La [BCE](https://www.ecb.europa.eu/stats/exchange/eurofxref/shared/pdf/2026/12/20261224.pdf)
donne 1,0695 USD par euro au 24. `scripts/portfolio_allocation.py` fournit
les quantités fractionnaires de contrôle. L’arrondi compare les deux entiers
voisins par ligne sous contrainte de budget et de réserve. Le change et les
cours d’exécution restent inconnus. La fiche de calcul locale ne transmet
aucun ordre. Le budget, les quantités et les fichiers générés restent hors Git.

Le reçu `receipt.json` relie les entrées, les sélections et les livrables.
Les 65 tests ciblés couvrent notamment Legacy, le scoring H6, les poids,
les risques et le raccord des prix. Le contrôle Chromium hors ligne à 390 et
1 440 pixels vérifie les quantités, la modification des prix et du change,
le refus des entrées incomplètes, la remise à zéro et l’export des 15 lignes.

| Reçu local | SHA-256 |
| --- | --- |
| `inputs.json` | `69fe7979328898ef1a8255185a6b6e236f3028d5926924371eb0e372708164f8` |
| `legacy.json` | `ac3746644bf4faa3dfeab92a103e1a62015989599495ed3da2d58d3c7357a146` |
| `boost.json` | `5b377b03c160ea7ed3dd8efde015d4b02a1f7534e6b6d7d4209189db42aabcc2` |
| `boost_intervintage.json` | `87f096d357d02e81ff59dd1aa320bd45079728a06e1d55cc2aba333390c3049e` |
| `receipt.json` | `de21bc5315a7d409b81f97857cacabf1325ab7366a85806fa68a745337aa1f23` |

## Lecture avant achat du 28 décembre 2026

`REPORT-036` utilise la cible anticipée et le reçu ci-dessus. La décision
reste datée du 24 décembre. Le calcul ne réentraîne aucune stratégie et ne
déplace aucun pointeur de production. Les données comptables servent à
expliquer les lignes après la sélection. Les deux positions à conserver
sont des paramètres de simulation privés, sans lien avec les votes du modèle.

La vue présente les treize actions et deux ETF de la cible. Elle décompose
les deux fonds selon les fichiers iShares du 24 décembre,
[CSPX](https://www.ishares.com/uk/individual/en/products/253743/ishares-sp-500-b-ucits-etf-acc-fund?locale=en_GB)
et [IMEU](https://www.ishares.com/uk/individual/en/products/251860/ishares-msci-europe-ucits-etf-inc-fund?switchLocale=y).
Les treize émetteurs figurent aussi dans CSPX. Les secteurs descriptifs
iShares sont communs aux fonds et actions. La taxonomie du backtest reste
inchangée. Les prix de clôture non ajustés des quinze actions étudiées
concordent au centime avec iShares. Le change de référence reste celui de
la BCE au 24 décembre.

Les comptes proviennent de [SEC Companyfacts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
et des dépôts antérieurs au 24. Le CA et le bénéfice dilué par action
glissants prennent le dernier exercice plus le cumul courant moins le cumul
comparable. Le PER est une estimation, sensible au nombre d’actions et aux
arrondis. CRWD tient compte du fractionnement de juillet. Le trimestre de
FICO est dérivé par différence avec neuf mois. Pour SN, le
[comparatif déposé à la SEC](https://www.sec.gov/Archives/edgar/data/1957132/000162828025049846/exhibit993pressreleaseofsh.htm)
complète la période de neuf mois de 2024. Un BPA négatif laisse le PER vide.
Les ratios publiés des deux fonds suivent leur méthode propre.

Les fenêtres ajustées partent des clôtures du 24 novembre 2026, du
24 septembre 2026 et du 24 décembre 2025. Les 251 variations en USD
sur un an incluent le 24 décembre 2026. Pour les deux ETF, les séries en EUR
conservent Yahoo ajusté, complété sur cinq trous par les clôtures Euronext
après la dernière distribution. Treize écarts de prix bruts par ETF entre
fournisseurs concernent des dates intermédiaires, aucun les quatre bornes.
Les dossiers locaux `financial/` et `etfs/` conservent les reçus, les
calculs par dépôt et les écarts. La vue ne mesure aucun rendement réalisé
par le futur portefeuille.

### Reproduction et contrôle

Dans `outputs/achat_research_20261228/`, `market.json` contient les seules
données descriptives. Le générateur [Avant achat](../performance_reporting_standard.md#avant-achat)
reprend le HTML complet `diversification_20261227/rapport/`, dont les
huit archives demeurent lisibles. Seule la vue sans relevé est destinée
au site. Le manifeste local sous `livraison/` distingue chaque fichier.
Aucun solde, quantité personnelle ou identifiant de compte n’est versionné.

| Élément | SHA-256 |
| --- | --- |
| HTML historique | `49e2b6c06359656fe885976f5d5d731408339c32a43013341a7b432b64b69a21` |
| `financial/fundamentals.json` | `90bfbb7abed43c15339d2008f6ffc40fc5e5f3a855598862703ef8ffea302aeb` |
| `etfs/funds_complete.json` | `d8c01026439c016cc7df69419c84b189a6c6d1668391e184207e81a7bc97854d` |
| `market.json` | `ce3a288f8227e09b4461092058219439455e97a12f57342e79004a8062e3aad2` |
| `avant_achat.html` pour Portfolio | `8b95f56ea1b42c43a39b72a10a68d52a18e8339e760319450127fa263987809b` |
| HTML complet local | `67b19eab897bc3841f4b57e21680e961e2c9d17fabda508c0d1a86957d581a82` |

Les 51 rendements sont rapprochés des clôtures, 60 mesures des statistiques
Python et 105 paires de chacune des deux matrices du moteur. L’énumération
des 32 768 arrondis retrouve les quantités de la vue. Chromium vérifie
l’import local, les quantités protégées, les filtres, les thèmes, les
valeurs invalides et l’export à 390 et 1 440 pixels. Le rapport complet
conserve les onglets, les tableaux d’indicateurs et le calcul hors ligne.

## Accueil AlphaRank du 28 décembre 2026

`REPORT-037` rend la cible consultable sur [la première page](https://alpharank.net/).
Le [contrat de publication](../performance_reporting_standard.md#accueil-public-alpharank)
décrit la mise à jour et la reprise. La livraison `SITE-009` dans le dépôt
consommateur porte uniquement sur la navigation et la copie des pièces.

La [série d’origine](diversification_20261227.md) de `REPLAY-023` fournit
3 857 clôtures EUR du 29 juillet 2011 au 30 novembre 2026, dont 92 estimées,
et 184 mois complets. Le portefeuille et SPY terminent respectivement à
16,03 et 9,68 par euro initial. La baisse maximale du mix atteint 34,73 %.
Les indicateurs et années ont été rapprochés de ceux du moteur quotidien.
Les données appartiennent au candidat
`5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678`.
Aucun changement des signaux, cours, hypothèses ou statuts de production.

La [vue mensuelle](https://alpharank.net/#evolution) distingue deux dates
supplémentaires. Les 18 lignes de décembre formées le 30 novembre concordent
avec les poids de la valorisation provisoire au 24 décembre. Le point EUR
s’élève à +4,28 % contre +3,21 % pour SPY. La cible de janvier de `REPLAY-024`
repose sur une fin de mois simulée au 24 décembre. Ses 13 actions comprennent
8 entrées et 5 maintiens. On dénombre 11 sorties. Les deux ETF sont suivis
par exposition. Aucun de ces deux mois ne figure dans les statistiques
clôturées. Le rejet de publication SEC décrit plus haut reste en vigueur.

### Reproduire cet accueil

Depuis la racine AlphaRank, après construction du composant React, lancer

```sh
.venv/bin/python scripts/research/build_portfolio_portal.py \
  --replay-dir outputs/performance_reports/diversification_20261227 \
  --signal-dir outputs/anticipation_20261224 \
  --review-dir outputs/achat_research_20261228 \
  --marks-dir outputs/performance_reports/portefeuille_20261226 \
  --output-dir outputs/alpharank_portal
```

Le HTML historique est reconstruit avec les neuf versions économiques, sans
le dimensionnement personnel ajouté à l’ancienne présentation. Le reçu
conserve le hash de la source initiale. Les empreintes suivantes désignent
les octets servis le 28 décembre. Une reconstruction avec un autre composant
d’interface peut produire un rendu différent à calcul identique.

| Pièce publique | SHA-256 |
| --- | --- |
| [Accueil](https://alpharank.net/research/index.html) | `969ca9e0bc1a6dff48fb8f59938ffb711ffebfbc036967cf409bc757708bb9a5` |
| [Rapport complet](https://alpharank.net/research/backtest-49e2b6c06359656f.html) | `1ac1671fc7dc4dbb0a029b5c02d46665a1e4734d3241390ab29f83d8a3c039c0` |
| [13 CSV et manifeste](https://alpharank.net/research/donnees-01c61c525d2beb3c.zip) | `01c61c525d2beb3ca8fcfce5a253a7ca320e2e3344d7d100a97703f2afcb8175` |

Contrôles effectués avec 32 tests Python ciblés et 28 tests JavaScript,
puis navigation Chromium à 1 366 et 390 px en local et sur le site.
Les cinq rubriques, la sélection mensuelle, les deux sens de navigation et
l’export des positions fonctionnent sans appel à l’API du compte. Le retour
au compte a été vérifié en local. Les neuf versions ont été décompressées
et contrôlées. Le passage à une archive puis le retour à la référence ont
été vérifiés dans le navigateur. Les trois SHA-256 publics correspondent
aux fichiers locaux.
