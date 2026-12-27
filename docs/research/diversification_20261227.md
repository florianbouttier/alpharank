# Diversification de la sélection Legacy et Boosting

Protocole de `REPLAY-023` fixé le 27 décembre 2026 avant mesure. Reprendre
sans réentraînement les sélections et références du [comparatif Sharpe](selection_sharpe_20261227.md).
La référence du portefeuille mixte conserve 40 % d’AlphaRank (20 % Legacy
Fréquence et 20 % Boosting Top 10 natif), 40 % de SPY et 20 % de VGK.

## Hypothèse et contrôles

Une pénalisation des concentrations et des paires fortement corrélées peut
mieux préserver les positions d’origine qu’une estimation des rendements
futurs. Pour isoler ses effets, on compare les poids d’origine, les mêmes
après compensation des ordres, l’équipondération, le Max Sharpe, le plafond
seul, puis le plafond avec chacune des trois pénalités isolée et avec les
trois simultanément. SPY total return est la référence.

Les [règles du solveur](../../src/alpharank/portfolio/optimizers/README.md)
sont fixées sans calibration sur les performances. Pour une ancre a et des
poids w, le coût à minimiser est la somme des (wᵢ − aᵢ)², augmentée de
0,25 × HHI, de 0,50 × exposition aux paires brutes et de 0,50 × exposition
aux paires actives. Les deux expositions suivent la [même formule](../../src/alpharank/portfolio/risk/README.md)
avec un seuil positif de 0,60. Les mesures de concentration se font sur la
poche avant les variations du mois. Aucune transparisation des ETF.
Le plafond de 10 % par action donne 4 % du portefeuille en direct à l’entrée.

Le test porte sur les 184 mois clos d’août 2011 à novembre 2026, puis sur la
sous-période avant 2026 et sur les onze premiers mois de 2026, en EUR et USD.
Les critères principaux sont la concentration et les expositions par paires,
puis rendement, risque et rotation après 10 points de base par unité de
rotation. La cible de décembre reste hors performance.

## Résultats du portefeuille mixte en EUR

La limite seule conserve le meilleur rendement et le meilleur Sharpe parmi les
cinq nouvelles variantes. Elle évite les dépassements de 10 % par titre qui
concernaient 103 des 184 paniers initiaux. La règle combinée réduit davantage
la concentration et les expositions aux paires, avec un coût de rendement
supplémentaire. Aucune variante ne ramène la baisse maximale sous 30 %.

| Pondération de la poche active | Rendement annualisé | Volatilité | Sharpe | Baisse maximale | Janv.–nov. 2026 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Origine | 19,83 % | 21,24 % | 0,839 | −34,73 % | +59,95 % |
| Origine consolidée | 19,83 % | 21,24 % | 0,840 | −34,73 % | +59,95 % |
| Équipondération | 17,80 % | 20,48 % | 0,772 | −35,42 % | +45,78 % |
| Max Sharpe | 15,69 % | 19,41 % | 0,705 | −35,28 % | +33,30 % |
| Plafond seul | 19,29 % | 21,06 % | 0,821 | −34,73 % | +50,21 % |
| Plafond et HHI | 19,14 % | 20,96 % | 0,818 | −34,87 % | +51,49 % |
| Plafond et corrélation brute | 18,85 % | 20,89 % | 0,807 | −34,78 % | +49,14 % |
| Plafond et corrélation active | 19,13 % | 20,98 % | 0,817 | −34,74 % | +49,68 % |
| Plafond et trois pénalités | 18,66 % | 20,79 % | 0,801 | −34,92 % | +49,35 % |
| SPY seul | 15,95 % | 18,35 % | 0,760 | −33,61 % | +16,83 % |

Hors 2026, les Sharpe réalisés sont de 0,726 à l’origine, 0,727 sous le seul
plafond et 0,706 avec les trois pénalités, contre 0,745 pour SPY. Le classement
sur l’historique complet est donc sensible à la dernière année. En USD sur
tout l’historique, les trois variantes rapportent respectivement 17,74 %,
17,22 % et 16,60 % annualisés. Les rotations annualisées du portefeuille
mixte atteignent respectivement 213,11 %, 206,17 % et 205,71 %.

## Effet direct sur les poids de la poche active

Les trois premières mesures sont des moyennes des 184 décisions réalisées.
Les deux dernières sont les expositions quadratiques aux paires avant
coefficient, calculées sur les mêmes 181 mois disposant d’au moins 63
variations communes. Elles ne représentent ni une corrélation moyenne ni
une estimation de la perte maximale.

| Variante | Plus grand poids moyen | HHI moyen | Titres effectifs moyens | Paires brutes | Paires actives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Origine consolidée | 10,44 % | 0,07362 | 14,33 | 0,02233 | 0,01267 |
| Plafond seul | 9,29 % | 0,06918 | 15,03 | 0,02129 | 0,01222 |
| Plafond et HHI | 8,92 % | 0,06559 | 15,96 | 0,02020 | 0,01153 |
| Plafond et corrélation brute | 9,36 % | 0,06872 | 15,12 | 0,00975 | 0,00488 |
| Plafond et corrélation active | 9,33 % | 0,06874 | 15,12 | 0,01227 | 0,00579 |
| Plafond et trois pénalités | 9,08 % | 0,06594 | 15,86 | 0,00829 | 0,00376 |

Face aux poids d’origine, les trois termes diminuent de 10,44 %, 62,90 %
et 70,33 %. Face au plafond seul, les baisses sont de 4,69 %, 61,07 % et
69,23 %. Les paires sont construites sur les candidats, y compris si un
poids final est nul. Le score pénalise le budget total exposé aux deux titres.
Seuls deux des 3 473 poids historiques de la variante complète sont nuls.

Pour AlphaRank seul en EUR, l’origine réalise 28,40 % annualisés et une
baisse maximale de 37,01 %. Le plafond seul réalise 27,10 % avec une baisse
de 35,86 %. La variante combinée réalise 25,58 % avec une baisse de 36,12 %.
Le portefeuille mixte et la poche active ont des trajectoires différentes.

## Données et limites

- Même [rejeu source](data_refresh_replay_20261226.md) et candidat
  `5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678`.
  La sélection s’arrête au 30 novembre 2026, avec cours jusqu’au 1er décembre.
  Le dernier dépôt retenu date du 30 octobre. Les réserves sur le rejet SEC et
  la dérive des sélections entre versions demeurent. Aucune promotion.
- Les fenêtres des titres et de SPY utilisent les mêmes variations adjacentes
  en USD avant la séance du signal, au plus 252. Mars 2012, mars 2016 et
  juin 2024 appliquent le repli équipondéré commun aux cinq variantes, y
  compris le témoin plafonné. Les autres 181 décisions ont été optimisées.
- Convention historique `legacy_month_only`, valorisation quotidienne
  `last_observed_mark_v1`. Les 92 couples titre-séance manquants conservent
  le dernier cours connu du mois, dont huit fins de mois. La variante
  complète comporte 92 séances estimées. Aucune valeur quotidienne manquante.
  Écart mensuel maximal inférieur à 5 × 10⁻¹⁶.
- Les frais internes reposent sur la rotation après dérive. Les transferts
  entre poches, ordres sur ETF, frais de change et impôts restent exclus.
  Change BCE sans anticipation. Le ratio constaté est le rendement annualisé
  composé net moins 2 % divisé par la volatilité annualisée. La dernière
  colonne du tableau est un rendement cumulé sur onze mois.
- Les 16 cibles de décembre restent indicatives et hors performances. Le
  poids actif de MRNA passe de 13,33 % à 10 % et celui de FICO de 5 % à
  6,84 % dans la règle combinée. Aucun ordre réel.
- Les coefficients sont des hypothèses de recherche. Le découpage avant 2026
  est rétrospectif. La parité du rejeu ne résout pas les limites de sélection
  ou d’exécution du modèle amont.

## Reproduction et contrôle

Exécution depuis le dépôt avec un environnement installé et un dossier neuf.

```sh
export POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python scripts/experiments/portfolio/run_selection_sharpe.py --diversify \
  --models-receipt outputs/data_refresh_replay_20261226/runtime/outputs/december/models/verified_receipts/models_receipt.json \
  --portfolio-dir outputs/performance_reports/portefeuille_20261226 \
  --index-dir outputs/performance_reports/mix_indices_20261222 \
  --output-dir outputs/performance_reports/diversification_20261227
```

Le manifeste local répertorie les 19 entrées, 69 fichiers de code et 89
sorties dont les empreintes ont été vérifiées. `poids.csv` conserve les
candidats à poids nul, `risques_par_mois.csv` les observations et les
expositions, `attribution_usd.csv` les contributions. `comparaison.html`
présente les dix séries. `rapport/backtest_performance_report.html` conserve
aussi les neuf versions du rapport canonique. Les deux HTML ont été testés
hors connexion à 390 et 1 440 pixels sur les 12 combinaisons de filtres,
les 16 années et les 185 paniers, sans erreur ni appel réseau.

Sur les 287 tests ciblés réussis, trois avertissements concernent des
séries constantes et une dépréciation pandas. Ruff, contrôle de taille et
mypy ciblés passent. Le rejeu sur arbre indexé isolé, sans les changements
d’interface locaux, reproduit les 3 489 cibles, 31 266 positions, 1 840
lignes mensuelles, 154 280 valorisations, 1 480 lignes de risque, 185
décisions, 120 ensembles d’indicateurs et 640 résultats annuels à la
tolérance de 10⁻¹². Les 172 tests ciblés sur cet arbre passent également.
Les contrôles communs de `REPLAY-022` sont reproduits à la même tolérance.

| Fichier | SHA-256 |
| --- | --- |
| Cibles | `a86d11677979b49f600076e1947c7e5a2e900ad592fdd7f98a2405b79dcb87d0` |
| Mois réalisés | `8cb5773455dc3fc7a7314747bdb8a9dfb6dbd79d467a0c03dc9afc947105221c` |
| Risques | `4e03395107c4da3ee4e062648815c344b27eb7b380aa8f1d9b765d2fe12cb00e` |
| HTML complet | `49e2b6c06359656fe885976f5d5d731408339c32a43013341a7b432b64b69a21` |
| Manifeste | `b95800d93f64a5e65166efb3026e65e65c05f84f23cd9ff5a0cf03b5edfd7199` |
