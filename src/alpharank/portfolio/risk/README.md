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
