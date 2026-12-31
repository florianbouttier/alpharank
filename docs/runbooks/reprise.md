# Reprendre AlphaRank sur un poste de développement

Un clone de `main` suffit pour étudier le code, la documentation et les tests
sur données synthétiques. Cette procédure ne lance aucun modèle, ne contacte
aucun fournisseur de données et ne publie aucun portefeuille.

## 1. Identifier le point de départ

Depuis la racine du dépôt, relever la branche, les modifications et le dernier commit.

```bash
git status --short --branch
git log -1 --oneline
```

Avec accès à GitHub, exécuter `git fetch origin --prune` puis
`git rev-list --left-right --count origin/main...main`. Le premier nombre
compte les commits distants absents en local, le second les commits locaux
absents du serveur. Si l’un des deux est non nul, examiner l’écart avant de
publier. Préserver les modifications déjà présentes.

Suivre l’ordre de lecture des [instructions agents](../../AGENTS.md).
La [roadmap](../../ROADMAP.md) porte les priorités. Rechercher la dernière
réalisation du domaine dans le [journal](../activity.md). La
[carte du dépôt](../architecture/repository_map.md) indique où intervenir.

Pour reprendre une recommandation sans le chat, ouvrir le
[journal des recommandations](../research/recommendations.md) et suivre
les fiches liées jusqu’à la dernière décision applicable. Lire ensuite la
[procédure de journalisation](../performance_reporting_standard.md#journaliser-une-recommandation).
Les poids et motifs se lisent sur un clone neuf. Les données, modèles et
reçus locaux sont nécessaires pour refaire le calcul.

## 2. Sélectionner l’environnement

**Poste existant.** Activer son environnement, par exemple
`source .venv/bin/activate` ou `conda activate alpharank`. Vérifier que
`python -c "import alpharank; print(alpharank.__file__)"` pointe sur le
`src/alpharank/` du clone courant. Si une autre copie apparaît, vérifier
l’interpréteur et l’installation éditable avant toute modification.

**Nouveau clone.** Python 3.11 est utilisé en CI. Avec Git et Python 3.11 installés,
exécuter dans un terminal Unix les commandes suivantes. L’installation
nécessite l’accès aux dépendances de [pyproject.toml](../../pyproject.toml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -c "import alpharank; print(alpharank.__file__)"
```

Les hooks sont versionnés, leur activation est locale à chaque clone.
Vérifier `git config --show-origin --get core.hooksPath` et les hooks existants.
Sans valeur configurée, Git utilise par défaut le répertoire indiqué par
`git rev-parse --git-path hooks`.
Si le chemin est libre, appliquer `git config --local core.hooksPath scripts/quality/hooks`
selon le [standard Git](../standards/git.md). Préserver tout dispositif préexistant.

## 3. Vérifier le clone sans données de marché

```bash
python scripts/validate_documentation.py
python scripts/validate_markdown_links.py .
python -m pytest -q -p no:cacheprovider \
  tests/unit/quality/test_documentation_structure.py \
  tests/unit/quality/test_code_inventory.py \
  tests/unit/quality/test_roadmap_commits.py \
  tests/unit/legacy/test_legacy_pipeline_ownership.py
```

Les deux validateurs doivent réussir et pytest ne doit signaler aucun échec.
Pour les contrôles généraux du dépôt, lancer
`python scripts/quality/run_ci_checks.py --group ci`. Le [guide des contrôles GitHub](../../.github/workflows/README.md)
distingue la publication Git, les tests AlphaRank et l’intégration Portfolio.
Les [autres suites](../../tests/README.md) peuvent nécessiter des artefacts locaux.

**Interface du rapport.** Le bundle est versionné. Node et npm servent à
modifier ou reconstruire l’interface. Dans le
[dossier React](../../src/alpharank/reporting/analysis_ui/README.md), suivre
la procédure `npm ci`, `npm test`, `npm run format:check`, puis `npm run build`.
Vérifier le diff du bundle avant de le joindre à une tâche d’interface.

## 4. Déterminer ce qui manque pour une demande précise

| Demande | Éléments à vérifier |
| --- | --- |
| Développer une correction | Tâche dans la roadmap, module propriétaire, contrat et test ciblé. |
| Examiner un ancien rapport | HTML, version, manifeste et empreintes de l’expérience. Suivre le [catalogue](../research/README.md). |
| Reproduire un calcul | Entrées scellées, configuration, reçu du run et dépendances de la version concernée. Voir [l’organisation des runs](../run_organization.md). |
| Préparer une production mensuelle | Lire la [procédure Legacy](../monthly_portfolio_runbook.md) et vérifier le pointeur local `data/model_inputs/manifests/latest.json`, le manifeste de publication, le MART et ses sources. |

Le [fichier d’exclusions Git](../../.gitignore) écarte notamment `.env`,
les données volumineuses, les pointeurs JSON sous `data/`, les sorties et les
journaux. Pour les récupérer, utiliser le poste de référence ou une sauvegarde
autorisée en conservant les chemins des manifestes et les fichiers immuables.
Certaines références sont absolues. Si elles ne se résolvent plus, signaler le
chemin manquant et arrêter la partie dépendante. Ne pas éditer les manifestes
ni substituer un dossier trouvé dans `outputs/`. Ne jamais copier de secrets
dans Git ou dans le compte rendu.

Une demande explicite de réalisation implique le suivi et la publication du
travail dans son périmètre, sauf consigne contraire. Une consultation reste
en lecture seule. Après une publication, vérifier les identifiants du lot avec
`python scripts/quality/check_roadmap.py --handoff TASK-ID`, en remplaçant
`TASK-ID` par les identifiants réels séparés par des espaces.
