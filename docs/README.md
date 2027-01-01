# Documentation AlphaRank

Cet index indique quel document fait autorité pour chaque sujet. Pour une
première visite, suivre le [parcours de 15 minutes](../README.md#reprendre-le-projet-en-15-minutes).
Pour une tâche précise, aller directement au contrat concerné.

- **Comprendre le système** avec la [carte du dépôt](architecture/repository_map.md),
  les [décisions](architecture/decisions.md) et l’[évolution](architecture/evolution.md).
- **Préparer le poste ou une opération** avec les [procédures](runbooks/README.md).
- **Retrouver une réalisation** dans le [journal](activity.md), puis dans la
  [recherche](research/README.md) pour les résultats datés.

## Pilotage du dépôt

| Document | Rôle |
| --- | --- |
| [`README.md`](../README.md) | onboarding court |
| [`ROADMAP.md`](../ROADMAP.md) | priorités et dépendances des tâches ouvertes |
| [Journal d’activité](activity.md) | tâches terminées, commits et preuves |
| [Historique des recommandations](research/recommendations.md) | décisions communiquées et corrections, selon la [procédure](performance_reporting_standard.md#journaliser-une-recommandation) |
| [Roadmap du 27 décembre 2026](archive/roadmap_20261227.md) | critères et preuves détaillés avant la séparation des tâches |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | normes de développement actives |
| [`METHODOLOGY_AUDIT_ROADMAP.md`](../METHODOLOGY_AUDIT_ROADMAP.md) | registre détaillé et historique des remédiations méthodologiques |
| [`AGENTS.md`](../AGENTS.md) | contraintes normatives pour les agents |

## Architecture

Le dossier [`architecture/`](architecture/) explique l'organisation sans
dupliquer les contrats métier :

- [`architecture/repository_map.md`](architecture/repository_map.md) : réalité
  actuelle, cible et responsabilités ;
- [Décisions d’architecture](architecture/decisions.md) pour identifier le
  composant à modifier et les propriétés à préserver.
- [Évolution technique](architecture/evolution.md) pour retracer les migrations
  du code, des données et des rapports.
- [`architecture/data_lifecycle.md`](architecture/data_lifecycle.md) : sens de
  `raw`, `stg`, `def`, `mart`, `snapshot` et `run`.
- [`architecture/data_location_inventory_v1.json`](architecture/data_location_inventory_v1.json) :
  carte machine-lisible des emplacements actuels et de leurs lecteurs.
- [`architecture/data_reader_migration_v1.json`](architecture/data_reader_migration_v1.json) :
  comparaison ancien/MART et décision de migration de chaque lecteur Legacy.
- [`architecture/legacy_data_archive_policy_v1.json`](architecture/legacy_data_archive_policy_v1.json) :
  gel, archivage par référence et procédure de retour arrière des anciennes racines.
- [`architecture/run_root_inventory_v1.json`](architecture/run_root_inventory_v1.json) :
  registre consultable des anciennes racines de résultats.
- [`architecture/run_retention_report_v1.json`](architecture/run_retention_report_v1.json) :
  espace dupliqué exact et proposition de rétention réversible.

## Standards de développement

[`standards/`](standards/) contient les règles détaillées applicables au nouveau
code et aux nouvelles données :

- [`standards/python.md`](standards/python.md) : style et qualité Python ;
- [`standards/data.md`](standards/data.md) : modélisation et ingénierie data ;
- [`standards/repository.md`](standards/repository.md) : organisation et
  dépendances entre dossiers ;
- [`standards/git.md`](standards/git.md) : une tâche de roadmap, un commit et ses
  preuves.

## Contrats et procédures courants

Commencer par la [reprise sur un clone ou un poste configuré](runbooks/reprise.md).
L’[index des procédures](runbooks/README.md) oriente ensuite vers le contrat
à suivre pour chaque opération.

| Sujet | Source de vérité |
| --- | --- |
| Production mensuelle | [`monthly_portfolio_runbook.md`](monthly_portfolio_runbook.md) |
| Méthodes Legacy et Boosting | [`legacy_boosting_methodology.md`](legacy_boosting_methodology.md) |
| Projection méthodologique du site Portfolio | [`site_repository_guide.md`](site_repository_guide.md) |
| Simulation, KPI et comparaison | [`common_portfolio_backtest_engine.md`](common_portfolio_backtest_engine.md) |
| Rapport de performance interactif | [`performance_reporting_standard.md`](performance_reporting_standard.md) |
| Objectif de surperformance face au SPY, risque de perte et gouvernance des résultats | [`research_governance.md`](research_governance.md#objectif-économique) |
| Organisation des chemins de runs | [`run_organization.md`](run_organization.md) |
| Référence des features | [`backtest_feature_reference.md`](backtest_feature_reference.md) |
| Ingestion open source | [`open_source_ingestion_architecture.md`](open_source_ingestion_architecture.md) |
| Refresh et reproductibilité des portefeuilles | [`data_refresh_replay_contract.md`](data_refresh_replay_contract.md) |
| Fondamentaux SEC | [`sec_fundamentals_contract.md`](sec_fundamentals_contract.md) |
| Robustesse et migrations SEC | [`sec_data_robustness_plan.md`](sec_data_robustness_plan.md) |

Les tests découvrent ces contrats par leur contenu normatif et ne verrouillent
plus leur emplacement. Ils restent directement sous `docs/` pour conserver les
liens humains et publics actuels ; un classement ultérieur devra inventorier
ces lecteurs dans une tâche distincte.

## Recherche

[`research/`](research/) contient les expériences reproductibles. La
[`synthèse Boosting`](research/boosting_signal_copy_model_catalog.md) expose les
conclusions durables et renvoie vers quatre journaux chronologiques datés. Les
entrées historiques restent intactes sans alourdir le parcours courant.

## Archives

La [couverture SEC du 16 août 2026](sec_open_source_status.md) est une preuve
datée. Pour la version publiée, suivre la [procédure Legacy](monthly_portfolio_runbook.md#official-monthly-command).

[`archive/`](archive/) contient :

- les audits et rapports datés sous [`archive/reports/`](archive/reports/) ;
- l'ancien journal [`archive/CODEX_HANDOFF.md`](archive/CODEX_HANDOFF.md) ;
- les anciennes pages d'onboarding et instructions agents.

Un document archivé peut expliquer une décision passée, mais ne doit jamais être
utilisé seul pour annoncer l'état ou les performances courantes.

## Règles d'entretien

- Une seule source canonique par sujet.
- Toute modification significative respecte le standard Python, data ou dépôt
  correspondant ; la dette historique est traitée séparément.
- Une modification de workflow met à jour le contrat courant dans le même
  changement.
- Une expérience datée reste dans `research/` ou `archive/`, jamais mélangée à
  l'onboarding.
- Un chiffre de performance indique run, snapshot, période, calendrier, frais et
  benchmark.
- Chaque dossier maintenu garde un README local court ; les dossiers générés
  sont expliqués par leur parent.
- Après toute modification de structure ou de liens, exécuter
  `../scripts/validate_documentation.py`.
