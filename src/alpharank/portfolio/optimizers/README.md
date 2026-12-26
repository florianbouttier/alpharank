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
