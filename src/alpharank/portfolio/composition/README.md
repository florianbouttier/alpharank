# Composition des poches

Ce package intervient après la simulation des titres. Les frais internes
sont inclus dans les rendements des poches. Aucun ordre supplémentaire ni
compensation par titre ne sont supposés ici.

| Module | Entrée | Sortie |
| --- | --- | --- |
| `monthly.py` | Séries mensuelles nettes | Grille des mélanges équipondérés et diagnostics par fenêtre |
| `sleeves.py` | Trajectoires alignées et poids de départ | Valorisation du mélange et diagnostics des poches |
| `frontiers.py` | Contraintes et séries mensuelles | Grille de poids et profils de frontière |

L’adaptateur `daily/frontiers.py` évalue la grille sur des dates libres.
Les anciens chemins `portfolio.combinations`, `portfolio.daily.combinations`
et `portfolio.frontiers` conservent leurs exports publics. Aucun sous-dossier.
Les signaux, les choix de titres et le calcul des ordres restent en amont.
