# Contrôles Git du dépôt

Le hook `commit-msg` transmet le message et l’index courant au
[validateur](../check_roadmap.py). Il utilise le Python de `.venv` si présent,
sinon `python3` de l’environnement actif. AlphaRank doit être installé en mode éditable.

[Activation et portée](../../../docs/standards/git.md). Aucune indexation,
création de commit ou publication automatique. Aucun sous-dossier.

Le hook `pre-push` relit chaque commit proposé pour `main` avec les bornes
communiquées par Git. Il signale les fichiers locaux hors du push sans
bloquer la publication d’une tâche distincte ni modifier de référence.
