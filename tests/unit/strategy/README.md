# Tests unitaires des stratégies

Les tables synthétiques de `test_legacy_valuation.py` exercent les filtres de
valorisation, de prix et d’appartenance à l’univers. Elles vérifient les titres
admissibles à la date de décision et la transmission de cet univers aux scores.
Voir le [module Legacy](../../../src/alpharank/strategy/README.md).

Aucun sous-dossier. Garder ces tests indépendants du réseau et des snapshots
locaux. Les tests de simulation commune vivent dans [portfolio](../portfolio/README.md).
