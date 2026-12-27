# Optimisation des poids par titre

`allocate_union` reçoit des sélections mensuelles nommées, des cours ajustés,
le calendrier complet du marché et une politique. Chaque source fournit une
ligne par titre retenu, identifiée par `decision_month`, `holding_month` et
`ticker`. Une source peut elle-même être une sortie `targets` du même contrat.

La sortie contient les cibles investies, les candidats avec leurs sources et
le journal de décision. `realize_targets` rattache les observations aux cibles
des mois échus avant la simulation commune. La [méthode et ses contrôles](../../../../docs/common_portfolio_backtest_engine.md#allocation-sur-une-union-de-sélections-mensuelles-meth-026)
précisent les conventions de dates et de risque.

Aucun sous-dossier. Aucun accès aux modèles, aux cours en ligne ou aux ordres.

## Règles interchangeables (METH-027)

`allocate_union(..., rule=...)` accepte une implémentation de `WeightRule`.
La règle déclare son plafond et, au besoin, le ticker de sa référence.
Elle reçoit un `AllocationSample` par décision, dans l’ordre des titres, et
renvoie un `WeightDecision` avec poids et statut. Les rendements de référence
sont extraits sur les mêmes séances et les mêmes variations adjacentes que
ceux des candidats. L’absence de règle explicite conserve `SharpeRule`.
Le moteur vérifie dimensions, valeurs finies, budget, bornes et statut.
La règle de repli pour historique court reste commune aux politiques.
