# Expériences portefeuille

Responsabilité : assemblages de scores expérimentaux au niveau portefeuille.

Entrées : prédictions et rendements de recherche.

Sorties : courbes et comparaisons non promues.

Commandes : `run_sector_champion_allocation.py` produit le Top 5 Boosting
causal limité à une action par secteur, son journal de couverture et ses hashes.
`run_sector_champion_backtest.py` compare les variantes native et tendance à
leurs références, Legacy et SPY sur le calendrier réalisé commun.
`run_legacy_rank_match.py` compare les choix de titres en conservant les
places et poids de Legacy par secteur.
`run_sequence_research.py` entraîne les trois modèles et fige leurs ordres
avant le passage par le simulateur commun. L'extra Python `sequence-research`
installe PyTorch pour le CNN et le LSTM.
`run_sequence_cash_replay.py` vérifie les ordres scellés et les rejoue dans
la mart R&D de cash et de contreparties terminales. Il livre le rapport
mensuel canonique de ce scénario.
`run_sequence_profitability.py` contrôle les faits SEC annuels, leur
disponibilité à la décision et la couverture de la grille de recherche.

`run_selection_sharpe.py` reproduit le [test des pondérations](../../../docs/research/selection_sharpe_20261227.md)
sur les sélections Legacy et Boosting et écrit un rapport distinct.
L’option `--diversify` ajoute [cinq variantes de risque](../../../docs/research/diversification_20261227.md)
et les expositions par mois. La commande par défaut conserve le protocole initial.
L’option `--max-weight 0.12` fixe le plafond à 12 % par action dans la poche
active pour Sharpe et les variantes demandées. Sans option, il reste à 10 %.
Les poids d’origine et le témoin équipondéré restent inchangés. Un plafond
incompatible avec le plein investissement interrompt le calcul.

Dossiers enfants : aucun.

Interdit ici : moteur KPI local et ordre réel.
