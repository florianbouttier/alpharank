# Replays de recherche

Responsabilité — appliquer une règle expérimentale à un replay scellé.

Entrées — scores, positions, rendements, sources et manifestes archivés.

Sorties — portefeuilles appariés, écarts et preuves de reproduction.

Dossier enfant — [modèles séquentiels](sequence_research/README.md).
Les calculs communs restent dans `portfolio/`.
Les promotions de données et les ordres réels sont hors périmètre.

La famille `selection_*` vérifie les sources du rejeu classique, applique
les pondérations à la même union, mesure la poche et le portefeuille mixte
puis scelle les sorties. Le choix des poids appartient à
[l’allocateur générique](../../portfolio/optimizers/README.md).
