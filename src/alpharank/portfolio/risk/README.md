# Risque de portefeuille

Mesures partagées entre les décisions et les diagnostics. Les appelants
alignent les observations et fixent la date de connaissance. Ce dossier
ne charge aucun modèle, ne sélectionne aucun titre et ne lit aucun rendement
futur. Aucun sous-dossier.

`correlations.py` reçoit les rendements par colonne et une série de référence
explicite. Il restitue les matrices brutes et actives dans le même ordre.
Une série constante ou incomplète donne une corrélation indéfinie.

## Concentration par titre (METH-030)

`concentration.py` calcule le HHI sur les poids consolidés, soit la somme des
carrés des poids. Son inverse est le nombre effectif de positions équipondérées.
La pénalité associée est une matrice identité multipliée par un coefficient
positif ou nul. Les poids négatifs, non finis ou mal financés sont refusés.

## Redondance des paires (METH-031)

Pour une paire i < j, `redundancy.py` multiplie (wᵢ + wⱼ)² par
[max(0, ρᵢⱼ − s) / (1 − s)]². Le seuil s appartient à [0, 1[.
Chaque paire intervient une fois. Les corrélations négatives sont exclues
de la pénalité. Une corrélation indéfinie bloque le calcul. Un titre relié
à plusieurs voisins peut être pénalisé plusieurs fois.

## Pénalités indépendantes (METH-032)

`diversification.py` additionne les matrices du HHI, des corrélations entre
actions et des corrélations entre excès de rendement par rapport à la même
référence. Chaque coefficient peut être mis à zéro séparément. Le mode
actif exige les rendements de la référence sur les mêmes observations.
Les rendements actifs sont de simples différences, sans ajustement du bêta.
