# Lire les contrôles GitHub

Le [workflow de validation](methodology-validation.yml) reçoit les commits
d’un push ou d’une proposition de changement. Il peut aussi être lancé
manuellement. Pour comprendre un échec, vérifier le commit évalué puis
ouvrir la première étape en erreur dans chacun des deux jobs.

| Contrôle | Ce qu’il vérifie | Où reprendre |
| --- | --- | --- |
| `alpharank`, étape de suivi des tâches | Correspondance entre chaque commit et sa clôture | [Standard Git](../../docs/standards/git.md), sections 16 à 18 |
| `alpharank`, étape de qualité | Contrôles de code, typage, documentation et tests ciblés | Depuis la racine, lancer `python scripts/quality/run_ci_checks.py --group ci` et comparer les versions Python et dépendances au journal distant |
| `Portfolio cross-repository integration` | Tests et documentation du dépôt Portfolio, puis construction de son interface | Relever la révision de Portfolio obtenue lors du checkout et la première étape en échec |

La [vérification de publication](../../scripts/quality/README.md) confirme
la présence des commits sur le serveur. Vérifier séparément les résultats
des deux jobs. Un résultat local utilise les dépendances du poste. GitHub
réinstalle les dépendances sur Linux à partir de `pyproject.toml`.

Aucun sous-dossier. Conserver ici les définitions de workflows. Laisser les
secrets, journaux de calcul et résultats de production hors du dépôt.
