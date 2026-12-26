# Pondération de l’union Legacy et Boosting

Protocole du 27 décembre 2026 pour `REPLAY-022`. Les sélections de recherche
du [rejeu du 26 décembre](data_refresh_replay_20261226.md) sont figées avant
le calcul des poids. Aucun réentraînement et aucune promotion.

## Protocole avant mesure

La poche active regroupe Legacy Fréquence et Boosting Top 10 natif. Elle
représente 40 % du portefeuille total, aux côtés de 40 % de SPY et 20 % de VGK.
Les méthodes de pondération à comparer sur les mêmes mois sont le partage
initial entre les deux poches, ses mêmes poids après compensation des ordres,
l’équipondération des titres distincts et le [Sharpe estimé](../common_portfolio_backtest_engine.md#allocation-sur-une-union-de-sélections-mensuelles-meth-026).
Le test principal porte sur les 184 mois clos d’août 2011 à novembre 2026.
Il isole aussi les mois antérieurs à 2026 et l’année 2026 jusqu’en novembre.

Fenêtre de 252 variations en USD arrêtée avant la séance du signal, minimum
63 observations communes, moyenne ramenée à 75 % vers la moyenne des titres,
covariance Ledoit-Wolf, taux sans risque annuel de 2 %, plafond individuel de
10 % et portefeuille intégralement investi. Les règles de repli sont fixées
avant mesure. Les frais valent 10 points de base par unité de rotation.
Le Sharpe journalier réalisé après ces frais, la volatilité, la baisse maximale,
le rendement composé et la rotation sont examinés en EUR et USD. La cible de
décembre est conservée à part.

## Résultat

La pondération par Sharpe estimé réduit la volatilité mais réduit encore
davantage le rendement. Le Sharpe réalisé baisse face aux deux témoins et la
perte maximale du portefeuille mixte dépasse 30 %. On conserve la référence
pour les comparaisons. Aucune allocation n’est promue.

### Portefeuille 40/40/20 en euros

La répartition entre les trois poches revient à sa cible chaque mois. La
référence investit 20 % du portefeuille dans chaque stratégie. Les trois
variantes réallouent uniquement ces 40 %. Le calcul utilise
[SPY](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)
avec dividendes réinvestis, [VGK](https://investor.vanguard.com/investment-products/etfs/profile/vgk)
pour les actions européennes et les taux de référence historiques de la BCE.
Les deux ETF restent en USD avant la conversion du portefeuille en EUR, sans
couverture. Les coûts des transferts entre poches, des ordres sur ETF, du
change et la fiscalité sont exclus.

| Pondération active | Rendement annualisé | Volatilité | Sharpe | Baisse maximale | Rotation annualisée | Janv.–nov. 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Origine | 19,83 % | 21,24 % | 0,839 | −34,73 % | 213,11 % | +59,95 % |
| Origine consolidée | 19,83 % | 21,24 % | 0,840 | −34,73 % | 206,94 % | +59,95 % |
| Équipondération | 17,80 % | 20,48 % | 0,772 | −35,42 % | 204,20 % | +45,78 % |
| Sharpe estimé | 15,69 % | 19,41 % | 0,705 | −35,28 % | 222,22 % | +33,30 % |
| SPY seul | 15,95 % | 18,35 % | 0,760 | −33,61 % | 0,00 % | +16,83 % |

L’ancrage est la clôture du 29 juillet 2011. Les 3 856 variations journalières
vont jusqu’au 30 novembre 2026. La dernière colonne est le rendement cumulé
sur onze mois. Les autres colonnes couvrent tout l’historique. La baisse
maximale des quatre portefeuilles et de SPY se situe entre le 19 février et
le 23 mars 2020. Pour les deux versions de l’origine, la différence de Sharpe
avant arrondi est seulement de 0,00035. La consolidation utilise le même
panier à l’entrée, avec une seule rotation calculée après dérive des poids.
L’économie de frais représente environ 0,62 point de base par an sur le total.

En arrêtant le test fin 2025, le Sharpe du mix optimisé vaut 0,642 contre
0,681 à poids égaux, 0,726 à l’origine et 0,745 pour SPY. L’avantage de
l’origine sur SPY en Sharpe sur tout l’historique dépend donc de 2026.
En USD sur les 184 mois, les mêmes ratios valent respectivement 0,628,
0,693, 0,763 et 0,694.

### Poche AlphaRank seule en euros

| Variante | Rendement annualisé | Volatilité | Sharpe | Baisse maximale | Janv.–nov. 2026 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Origine | 28,40 % | 29,40 % | 0,898 | −37,01 % | +149,17 % |
| Origine consolidée | 28,42 % | 29,40 % | 0,899 | −37,01 % | +149,18 % |
| Équipondération | 23,44 % | 26,86 % | 0,798 | −37,17 % | +101,78 % |
| Sharpe estimé | 18,05 % | 24,93 % | 0,644 | −36,51 % | +62,05 % |

Les 3 473 candidatures distinctes représentent 11 à 30 actions par mois.
L’optimisation investit sur 13,37 titres en moyenne parmi 18,88 candidats.
Elle attribue 1 013 poids nuls. Le plafond de 10 % porte sur les positions
directes de la poche active, soit 4 % du mix à l’entrée. Il ne couvre ni
la dérive en cours de mois ni l’exposition indirecte via les ETF. L’origine
peut atteindre 13,33 % dans la poche. La comparaison à poids égaux, qui
respecte aussi le plafond, isole mieux l’effet du choix des poids.

Sur 184 mois, le solveur trouve 176 solutions à prime estimée positive.
En octobre 2015, février 2016, janvier 2019, avril 2020 et avril 2023, aucune
solution sous contrainte ne dépasse le taux sans risque estimé. La règle
minimise alors la variance. Mars 2012, mars 2016 et juin 2024 ont respectivement
49, 37 et 44 observations communes et passent à poids égaux. L’objectif est
un Sharpe prévisionnel arithmétique en USD avant frais. Le ratio constaté
utilise le rendement annualisé composé net moins 2 %, divisé par la volatilité
annualisée, selon le moteur quotidien. Les frais ne sont pas une pénalité
dans l’objectif.

L’attribution mensuelle du moteur commun, en dollars, montre qu’en avril 2026
SNDK et MU étaient toutes deux candidates. Leur poids d’origine consolidé de
13,33 % chacune a rapporté respectivement 9,68 et 7,08 points dans la poche
active, avant les frais comptabilisés séparément. Les deux poids optimisés
étaient nuls. Ce sont des contributions de titres sur un mois. Les autres
lignes, les frais, le change et la capitalisation interviennent dans l’écart
de performance total. Avant 2026, NFLX, NVDA et PLTR présentent les plus
grands écarts défavorables de contribution logarithmique cumulée par symbole
face à l’origine consolidée.

La sélection du 30 novembre pour décembre compte 16 titres et 250 séances
communes jusqu’au 27 novembre. Elle est affichée sans rendement. FICO vient
uniquement de Boosting, avec un poids de 5,56 % dans la poche optimisée contre
5,00 % à l’origine. MRNA vient des deux sélections et passe de 13,33 % à
3,10 %. Ces cibles de recherche ne déclenchent aucun ordre.

## Données, contrôles et limites

- Le reçu commun de `REPLAY-021` identifie le candidat
  `5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678`.
  Prix disponibles au 1er décembre pour la décision du 30 novembre.
  Dernier dépôt SEC retenu le 30 octobre, cinq tables plus récentes refusées.
  Les réserves sur la dérive des versions d’octobre à décembre et sur l’univers
  historique du [rejeu source](data_refresh_replay_20261226.md) subsistent.
- Les prix servant à estimer les poids s’arrêtent avant la séance du signal.
  La convention historique `legacy_month_only` du moteur relie les mois t et
  t+1. La parité du rejeu ne démontre ni l’absence de biais dans les sélections
  héritées ni une exécution possible à la clôture du signal. Le découpage
  2026 sert de diagnostic rétrospectif. Il n’est pas un échantillon indépendant.
- L’écart absolu maximal de rendement net des deux stratégies sources est
  3,06 × 10⁻¹⁶ au plus. Les 1 104 fins de mois des cinq stratégies et de SPY
  concordent à 4,31 × 10⁻¹⁶ près. La valeur de l’ancien 40/40/20 en USD est
  reproduite chaque jour à 8,89 × 10⁻¹⁶ près en relatif.
- La règle historique `last_observed_mark_v1` maintient le dernier cours
  observé dans le mois pour 92 couples titre-séance, dont huit titres-mois
  avec une fin de mois estimée. Aucune valorisation ne manque. On compte
  76 séances estimées pour le mix optimisé, 92 pour l’origine et les poids
  égaux, aucune pour SPY. Les 3 857 dates de change sont connues au plus tard
  le jour de la valorisation. Le décalage atteint quatre jours calendaires.
- Le contrôle de deux exécutions retrouve exactement les cibles et les décisions.
  L’écart absolu maximal de rendement mensuel net est 1,39 × 10⁻¹⁷ au plus.
  L’ordre des additions en virgule flottante lors du calcul de la rotation peut
  faire varier les derniers chiffres et par conséquent le hash physique.

## Reproduction et livraison

Depuis le dépôt avec l’environnement installé, utiliser un répertoire
de sortie neuf. Les trois entrées sont les archives locales vérifiées.

```sh
export POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/experiments/portfolio/run_selection_sharpe.py \
  --models-receipt outputs/data_refresh_replay_20261226/runtime/outputs/december/models/verified_receipts/models_receipt.json \
  --portfolio-dir outputs/performance_reports/portefeuille_20261226 \
  --index-dir outputs/performance_reports/mix_indices_20261222 \
  --output-dir outputs/performance_reports/selection_legacy_boosting_20261227
```

Le dossier produit contient le rapport canonique complet sous
`rapport/backtest_performance_report.html`, une vue légère `comparaison.html`,
les poids par mois `poids.csv`, les choix du solveur `decisions.csv`,
les contributions par titre et mois `attribution_usd.csv`, les indicateurs
`indicateurs.csv`, les années `annees.csv`, les données du moteur commun et
le manifeste de fin. Les 19 fichiers sources, les 52 fichiers de code
critiques et les 88 sorties hachées ont été revérifiés. Le rendu conserve
les archives intégrées du rapport source même avec la version antérieure
du moteur HTML. L’ancienne analyse de décembre provisoire est isolée.

| Preuve de livraison | SHA-256 |
| --- | --- |
| Reçu modèles | `71e001347d7d526edec3e9a27fc226068a72f2fa13837d7d626bd6fd52af3654` |
| Cibles | `f1aed1d632a54b2dff64e26a4fe10a01c7ed57889033e63990deaa917d9790ab` |
| Mois réalisés | `7e6cb36d909243b073182fafcbb909f8297c27a8624e802898ed95b7e92f6384` |
| HTML complet | `1635f5cc15cd0c381a8f2155d43db63c0b184b519935f06876d78f7023ea8a5b` |
| Manifeste | `0b787b68b350645d91cb5bdf2525076707cd7079bb2bc0e1516211fb860df71e` |

Les 126 tests ciblés passent, avec un avertissement NumPy sur un cas
synthétique de volatilité nulle. Ruff, contrôle de taille et mypy ciblé
passent. Une copie isolée des fichiers à publier sans les modifications
d’interface déjà présentes dans le dépôt passe les 83 tests des nouveaux
modules. Elle reproduit à 10⁻¹² près les 3 489 cibles, 13 910 positions,
920 lignes mensuelles, 77 140 valeurs quotidiennes, 60 ensembles
d’indicateurs et 320 rendements par année de la livraison.

La vérification hors connexion des deux HTML à 1 440 et 390 pixels
a parcouru les 12 combinaisons de filtres, les 16 années, les 185 paniers
et les neuf versions du rapport complet sans erreur ni requête réseau.
Pour revenir à la référence, conserver les poids des poches sources.
Aucun pointeur de production ni portefeuille publié n’a été modifié.
