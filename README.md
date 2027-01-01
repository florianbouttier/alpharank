# AlphaRank

AlphaRank construit et étudie des portefeuilles d’actions. **Legacy** est
la méthode de production mensuelle. **Boosting** est un challenger de recherche.
Les deux génèrent leurs signaux séparément. Les positions réellement détenues
et le suivi du courtier relèvent du dépôt Portfolio.

**Notre objectif est de surperformer le SPY dividendes réinvestis, après frais.**
Pour juger le risque pris en plus, examiner d’abord le drawdown maximal, le
pire mois, la pire année et la corrélation au SPY. La volatilité et le Sharpe
sont secondaires. Lire les [critères de décision](docs/research_governance.md#objectif-économique)
avant de comparer des stratégies ou de choisir des poids.

## Reprendre le projet en 15 minutes

| Temps | Question | Où regarder |
| --- | --- | --- |
| 0 à 3 min | Quel travail reprendre ? | Repérer la demande dans la [roadmap](ROADMAP.md) et la dernière réalisation liée dans le [journal](docs/activity.md). |
| 3 à 6 min | Quelles règles suivre ? | Lire [Contribuer](CONTRIBUTING.md) et le [standard Git](docs/standards/git.md). Pour un agent, suivre aussi [AGENTS.md](AGENTS.md). |
| 6 à 11 min | Où intervenir et pourquoi ? | Trouver le module dans la [carte du dépôt](docs/architecture/repository_map.md), puis lire la [décision concernée](docs/architecture/decisions.md). L’[évolution technique](docs/architecture/evolution.md) explique les anciennes références. |
| 11 à 15 min | Que vérifier avant de commencer ? | Choisir le contrat dans l’[index](docs/README.md) et suivre la [procédure de reprise](docs/runbooks/reprise.md) pour le poste et les tests. |

Les 15 minutes couvrent la lecture, hors installation et calculs. Un clone
de `main` suffit pour lire le code et tester les contrats sur des exemples
synthétiques. Rejouer un résultat exige ses fichiers locaux.

**Pour reprendre les recommandations**, lire le [journal des cibles communiquées](docs/research/recommendations.md)
et la [procédure de décision et de correction](docs/performance_reporting_standard.md#journaliser-une-recommandation).
Chaque fiche conserve les poids, les raisons du choix, les sources et les
limites à sa date. Le portefeuille réel reste dans Portfolio.

## Comment fonctionne AlphaRank

1. Les données passent de `raw` à `stg`, puis `def` et `mart`. Une publication
   désigne les entrées immuables d’une exécution.
2. [Legacy](src/alpharank/strategy/README.md) et [Boosting](src/alpharank/multihorizon/README.md)
   sélectionnent les titres avec l’information disponible à la décision.
3. Le [moteur de portefeuille](src/alpharank/portfolio/README.md) simule
   les positions, les frais et les rendements. L’allocation par titre précède
   la simulation. La composition de poches utilise leurs trajectoires simulées.
4. Le [rapport](src/alpharank/reporting/README.md) présente les résultats
   et permet de changer de fenêtre hors ligne à partir des données scellées.

## Carte du dépôt

```text
configs/          décisions versionnées de qualité et de recherche
data/             données locales, transformations et snapshots
docs/             contrats courants, recherche et archives
scripts/          commandes et orchestration
src/alpharank/    logique Python réutilisable
tests/            tests unitaires, intégration et replay
outputs/          résultats de runs, ignorés par Git
logs/             journaux d'exécution, ignorés par Git
```

Les responsabilités détaillées sont dans les README locaux :
[`src/alpharank/README.md`](src/alpharank/README.md),
[`scripts/README.md`](scripts/README.md), [`data/README.md`](data/README.md) et
[`tests/README.md`](tests/README.md).

## Donnée de production courante

La commande mensuelle lit `data/model_inputs/manifests/latest.json`. Ce
pointeur peut évoluer. Il désigne un snapshot immuable qui référence le MART
sous `data/warehouse/mart/`. Legacy vérifie la publication, la composition et
les empreintes des fichiers, puis calcule sur sa copie `input_snapshot/`.

Si le pointeur manque, arrêter la production. Aucun répertoire trouvé dans
`data/` ou `outputs/` ne peut le remplacer. Lire le [cycle de vie](docs/architecture/data_lifecycle.md)
et la [procédure mensuelle](docs/monthly_portfolio_runbook.md#official-monthly-command)
avant toute exécution. Les dérogations de source servent aux rejeux documentés.

## Points d’entrée

Les chemins ci-dessous identifient les scripts. Les paramètres et prérequis
figurent dans les [procédures](docs/runbooks/README.md).

| Besoin | Commande |
| --- | --- |
| portefeuille Legacy mensuel | `scripts/run_legacy.py` |
| recherche Boosting générique, en walk-forward | `scripts/run_backtest.py` |
| apprentissage du challenger Boosting H6 | `scripts/experiments/run_multihorizon_boosting.py --latest-common-comparison-profile` |
| comparaison commune | `scripts/build_common_legacy_boosting_replay.py` |
| rapport journalier depuis un rapport scellé | `scripts/research/build_daily_performance_report.py` |
| consultation du rapport avec dates libres | ouvrir le `backtest_performance_report.html` généré |
| API locale de vérification du rapport | `scripts/research/serve_performance_report.py` |
| validation stricte Legacy | `scripts/validate_legacy_replay_package.py` |
| ingestion open source | `scripts/open_source/ingestion/run_ingestion.py` |
| composition du snapshot | `scripts/open_source/publication/build_composed_model_snapshot.py` |
| validation documentaire | `scripts/validate_documentation.py` |

## Installation et premier contrôle

Sur un nouveau clone sous Unix, lancer ces commandes depuis la racine avec Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/validate_documentation.py
python scripts/validate_markdown_links.py .
python -m pytest -q tests/unit/quality/test_documentation_structure.py
```

Pour un poste existant, les hooks Git et les tests sans données, suivre le
[guide de reprise](docs/runbooks/reprise.md). L’option Conda utilise
`bash scripts/setup_conda_env.sh alpharank` puis `conda activate alpharank`.
Les dépendances sont déclarées dans [pyproject.toml](pyproject.toml).
`requirements.txt` en est la vue d’exécution générée et `environment.yml`
installe l’extra `dev`.

## Contribuer et retrouver les preuves

- Inscrire le travail demandé dans la [roadmap](ROADMAP.md). Une tâche
  validée donne un commit avec sa ligne de [journal](docs/activity.md) et
  un push immédiat sur `main`, sauf consigne contraire. Vérifier la publication
  selon le [standard Git](docs/standards/git.md).
- Placer la logique réutilisable dans `src/alpharank/`. Avant un déplacement,
  inventorier les lecteurs et vérifier la parité. Préserver les données brutes,
  les snapshots et les résultats historiques.
- Pour toute comparaison, vérifier le snapshot, le calendrier, les exclusions,
  le moteur, les frais et la référence SPY commune. Lire les [méthodes](docs/legacy_boosting_methodology.md)
  et le [contrat de simulation](docs/common_portfolio_backtest_engine.md).
- Les [expériences](docs/research/README.md), les [archives](docs/archive/README.md)
  et le [registre des audits](METHODOLOGY_AUDIT_ROADMAP.md) expliquent les
  résultats passés. La roadmap seule ordonne les priorités.
