# Risque de portefeuille

Mesures partagées entre les décisions et les diagnostics. Les appelants
alignent les observations et fixent la date de connaissance. Ce dossier
ne charge aucun modèle, ne sélectionne aucun titre et ne lit aucun rendement
futur. Aucun sous-dossier.

`correlations.py` reçoit les rendements par colonne et une série de référence
explicite. Il restitue les matrices brutes et actives dans le même ordre.
Une série constante ou incomplète donne une corrélation indéfinie.
