# Moteur de portefeuille partagé

Unique source de vérité après génération des signaux.

## Dossiers enfants

- [`risk/`](risk/README.md) mesure les dépendances entre séries de rendements alignées.
- [`optimizers/`](optimizers/README.md) réunit les titres de plusieurs sélections
  mensuelles et estime leurs poids avant de rattacher les rendements.
- `adapters/` : conversion des sorties Legacy et Boosting vers le contrat
  commun.
- [`composition/`](composition/README.md) combine des poches déjà valorisées
  et calcule les frontières d’allocation entre stratégies.
- [`daily/`](daily/README.md) reconstruit les valorisations et mesure une
  fenêtre en respectant la fréquence et la politique de cours déclarées.

Les modules racine définissent holdings, allocation, simulation, benchmark SPY,
KPI, comparaison, attribution exacte du CAGR, lignée et artefacts.
`valuation.py` mesure les paniers figés sur des fenêtres close-to-close exactes,
avec dérive des poids, calendrier complet commun à SPY et rejet des prix
manquants ; il ne génère aucun signal et ne facture aucun ordre fictif.
Ses courbes quotidiennes conservent la clôture initiale, le drawdown canonique
et la richesse relative au SPY, sans annualiser les observations quotidiennes.
`comparison.py` centralise aussi les grilles par sous-période et les comparaisons
par année de départ utilisées par les commandes de reporting. `composition/monthly.py`
pré-calcule les rendements et KPI de toutes les combinaisons équipondérées d'au
plus dix poches ainsi que leurs corrélations mensuelles par fenêtre, sans ajouter
de coût entre poches aux frais déjà contenus dans leurs rendements nets. Toute
nouvelle implémentation locale de CAGR, Sharpe, drawdown, turnover ou rendement
annuel est interdite. Voir `../../../docs/common_portfolio_backtest_engine.md`.

Le chargeur du registre terminal valide chaque base étendue avant fusion, puis
valide le registre complet remis au moteur.
