# Évolution technique d’AlphaRank

Ces jalons expliquent les anciens chemins et les changements de responsabilité.
Les dates sont celles des commits. Pour intervenir aujourd’hui, consulter la
[carte du dépôt](repository_map.md) et les [priorités actives](../../ROADMAP.md).

## 2026

**7 et 8 mars · Données locales.** Les manifestes de provenance apparaissent
(`27bc1d6`), puis les artefacts locaux sortent de Git (`c773539`). Un clone
permet d’inspecter le code et les contrats. Reproduire un calcul exige aussi
les fichiers identifiés par son manifeste.

**10 mai et 20 juin · Traçabilité.** Le contrat des fondamentaux SEC précise
l’origine des valeurs (`57e6000`). Les paquets de rejeu Legacy rassemblent
ensuite les preuves d’une exécution (`1e0a843`). Le [cycle des
données](data_lifecycle.md) distingue les entrées figées du résultat produit.

**25 juillet, 9 et 17 août · Deux producteurs de signaux.** Boosting rejoint
la recherche (`a436767`). Le [moteur de portefeuille](../common_portfolio_backtest_engine.md)
devient commun (`db80c96`). Un correctif distinct impose la sélection Boosting
avant lecture des rendements réalisés (`36ec9be`). La mutualisation du calcul
laisse à chaque stratégie la responsabilité de ses signaux.

**20 août · Entrées et exécution.** Legacy résout ses entrées depuis le MART
(DATA-006, `04cc0b9`). Le snapshot référence les fichiers validés (DATA-007,
`432f007`). L’[inventaire des lecteurs](data_reader_migration_v1.json) explique
quels anciens chemins subsistent (DATA-009, `9458b9e`). La commande
`scripts/run_legacy.py` délègue désormais le calcul au
[pipeline de production](../../src/alpharank/production/legacy_pipeline.py)
(CODE-004, `1917048`).

**24 août, 9 octobre et 28 novembre · Publication.** Le rapprochement des
portefeuilles bloque les écarts historiques inexpliqués (REPLAY-001, `0f91dcf`),
puis expose les clés qui diffèrent entre versions (REPLAY-011, `3b98a6f`).
Pour changer de composition, la publication exige ensuite une
[preuve de rejeu](../data_refresh_replay_contract.md) liée aux deux snapshots
et à la date de comparaison (REPLAY-016, `44d81c7`).

**22 novembre et 27 décembre · Rapports.** Le catalogue fige les versions
économiques indépendamment des rendus (REPORT-030, `7a3357d`). Le
[HTML autonome](../performance_reporting_standard.md) embarque ensuite les
données permettant de recalculer les vues hors ligne (REPORT-035, `f2aedde`).

**27 décembre · Allocation et composition.** Le regroupement des calculs de
[composition](../../src/alpharank/portfolio/composition/README.md) conserve les
anciens imports (CODE-024, `1de718d`). L’[allocateur de titres](../../src/alpharank/portfolio/optimizers/README.md)
accepte plusieurs sélections puis des règles de pondération interchangeables
(METH-026, `8f4036f` et METH-027, `f84eab0`). Les règles de diversification
séparent ensuite le risque brut du risque relatif au marché (METH-032,
`6dd246e`). Le plafond par titre devient un paramètre du comparatif
(CODE-026, `06743f0`).

**27 décembre · Transmission.** Le [standard Git](../standards/git.md)
explicite le mandat de publication par tâche (GIT-003, `3d92939`). Le contrôle
`--handoff` interroge le serveur et signale les fichiers locaux restants
(GIT-006, `63e1421`). Le contrôle lit les deux formats de suivi (GIT-007,
`75f4638`). Les tâches terminées rejoignent le [journal d’activité](../activity.md)
pour garder les priorités ouvertes lisibles (DOC-025, `d0d4782`).

## Retrouver un ancien changement

Le journal reprend le tableau principal. Des tâches anciennes telles que
`DATA-006` figuraient seulement dans les sections détaillées de la
[roadmap archivée](../archive/roadmap_20261227.md). Rechercher aussi le sujet
dans Git pour retrouver le code, puis consulter le
[catalogue des preuves](../research/README.md) pour les exécutions.

```bash
git log --oneline --fixed-strings --grep='(DATA-006):'
git show --stat 04cc0b9
```
