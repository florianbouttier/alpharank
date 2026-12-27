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

## Pondération de référence (METH-028)

Par défaut seules les nominations sont utilisées. Pour conserver la force des
convictions, `SelectionPolicy(source_weights=...)` accepte un budget positif
par source, totalisant un. Chaque source fournit alors des `target_weight`
financés à 100 % à chaque décision. La fonction `source_anchor` additionne
les poids budgétés des titres communs. La règle reçoit cette référence
dans `sample.anchor`. Un jeu de sources ou de mois incomplet est refusé.

Le moteur de rejeu et l’analyse acceptent le même mélange explicite avec
ses séries de référence. Le lecteur de l’expérience de décembre continue de
vérifier les deux sources de son reçu et le mix par défaut reste 50/50.

## Diversification autour de l’ancre (METH-033)

`DiversificationRule` minimise la distance euclidienne au carré à l’ancre
plus les trois [pénalités de risque](../risk/README.md). La projection
longue sans levier conserve un budget de 100 %. Elle ne prévoit pas les
rendements moyens. Le solveur vérifie le budget et les bornes à 10⁻¹²
près, puis borne l’écart à l’optimum par la minimisation du gradient
sur le simplexe plafonné (tolérance 10⁻⁶). Un échec arrête la décision.

Le protocole expérimental retient avant mesure une limite de 10 % par
titre, un seuil de corrélation positive de 0,60, des coefficients de 0,25
sur le HHI, 0,50 sur les corrélations brutes et 0,50 sur les corrélations
actives contre SPY. Les 252 variations précédant la séance du signal
sont éligibles. Moins de 63 observations communes entraînent le repli
équipondéré de toutes les variantes. Les coûts sont mesurés après décision.

`diagnostics.py` compare les cibles sur la fenêtre historique de chaque
décision. Les expositions aux paires sont indisponibles lorsque le minimum
d’observations n’est pas atteint. Les poids restent mesurables.
