# Valorisation et analyse journalières

Responsabilité : reconstruire les valorisations quotidiennes des paniers scellés
et mesurer une fenêtre de dates libre dans le moteur financier commun.

Entrées : positions, rendements et coûts mensuels archivés, prix ajustés du même
snapshot et calendrier SPY explicite. Aucun pointeur mutable ni réseau.

Sorties : ledger quotidien, rapprochement mensuel, trous de couverture et KPI
calculés sur les dates demandées ; combinaisons rééquilibrées mensuellement.

Les modules `browser_*.mjs` calculent ces vues dans le rapport autonome à partir
des ledgers scellés. Les tests comparent les résultats, la couverture et les
dates effectives au moteur Python sur les mêmes entrées.

`loss_risk.py` et `browser_loss_risk.mjs` datent les épisodes de baisse en
capital et en richesse relative, les pires périodes et les rendements des
mois où le SPY baisse. Les [conventions communes](../../../../docs/common_portfolio_backtest_engine.md#risque-de-perte-face-au-spy)
précisent les effets des lacunes, des bornes partielles et de la fréquence.

`ledger.py` conserve le mode strict par défaut. La politique explicite
`last_observed_mark_v1` porte le dernier cours ajusté connu depuis l'ancre
du mois pour le seul titre sans clôture. Les dates/valeurs conservées, les
points estimés et les écarts aux rendements scellés sont auditables. Il s'agit
d'un scénario de valorisation, jamais d'une liquidation ou d'un prix observé.
Le capital et les combinaisons suivent ses rendements, sans saut vers l'archive.

`monthly_reference.py` adapte les rendements mensuels déjà scellés en une
grille distincte de fins de mois. Le même moteur mesure cette grille à 12
observations/an, sans créer de cours quotidien ; ses limites sont définies dans
le [contrat commun](../../../../docs/common_portfolio_backtest_engine.md#sealed-monthly-reference-report-028).

`browser_purchase.mjs` dimensionne les achats sur les liquidités simulées
et agrège les expositions des fonds et des lignes conservées. Il délègue
les rendements, risques et corrélations à `browser_statistics.mjs`.
Voir le [contrat Avant achat](../../../../docs/performance_reporting_standard.md#avant-achat).

Dossiers enfants : aucun.

Interdit ici : signal, classement, entraînement, remplissage silencieux de prix,
réécriture de snapshot et promotion implicite d'une reconstitution historique.
