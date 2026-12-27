# Tests unitaires qualité du dépôt

Validateurs de structure, documentation, configuration, inventaires, collecte
Pytest, règles Ruff et indépendance des commandes.

`test_roadmap_commits.py` vérifie les messages, l’index et les changements
de statut dans des dépôts Git temporaires, sans réseau. Les cas de migration
couvrent le tableau unique, le journal séparé et la vérification après push.
