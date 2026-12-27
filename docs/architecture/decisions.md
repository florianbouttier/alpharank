# Décisions d’architecture

Ces choix expliquent où intervenir et quelle propriété préserver. Les liens
renvoient aux contrats et au code en vigueur. L’[évolution](evolution.md)
permet de retrouver les changements dans Git.

## Quel dépôt corriger ?

La [répartition des rôles](../../AGENTS.md) distingue les portefeuilles
théoriques produits par AlphaRank des positions effectivement détenues
et suivies dans Portfolio. Pour une erreur de sélection, remonter aux entrées et
au calcul dans AlphaRank. Pour un écart de détention chez le courtier,
examiner le suivi dans Portfolio. Les validations des deux dépôts sont
[séparées](../../.github/workflows/methodology-validation.yml)
afin de pouvoir vérifier AlphaRank même sans accès
à Portfolio (QUAL-008, `f4f99fc`).

## Quelle donnée utiliser pour un calcul mensuel ?

Le contenu d’un dossier local varie avec les téléchargements. Choisir le
Parquet le plus récent rendrait le calcul dépendant de la machine.
Par défaut, `scripts/run_legacy.py` résout `data/model_inputs/manifests/latest.json` au
démarrage, vérifie les empreintes du MART et fige les entrées du run.
Si la cible manque, suivre le [runbook mensuel](../monthly_portfolio_runbook.md).
Le [cycle des données](data_lifecycle.md) explique la séparation entre le
pointeur mobile et sa cible immuable.

Les [règles de données](../standards/data.md) distinguent la source de la
valeur et les sources de contrôle. En production, les fondamentaux viennent
de SEC/GAAP. Conserver les cours historiques EODHD des titres inactifs lors
d’un rafraîchissement pour ne pas effacer leur historique.

## Pourquoi conserver plusieurs identités pour un symbole ?

Une jointure sur le seul ticker raccordait les historiques de deux cotations
SNDK distinctes (METH-002, `3e36275`). Pour relier cours, univers et
fondamentaux, résoudre le titre et l’émetteur à la date de l’observation.
Toute correction doit préserver les intervalles historiques. Vérifier le
[registre](../../src/alpharank/data/open_source/reference/security_identity_registry.csv)
et les [tests d’identité](../../tests/unit/data/test_security_identity.py).

## Où placer une nouvelle stratégie ?

Les signaux Legacy vivent dans [strategy](../../src/alpharank/strategy/README.md)
et ceux du Boosting actuel dans [multihorizon](../../src/alpharank/multihorizon/README.md).
Chaque stratégie construit sa sélection avec l’information connue à la
décision. Filtrer les titres selon les rendements disponibles le mois suivant
introduirait de l’information future. Le [moteur commun](../common_portfolio_backtest_engine.md)
applique ensuite l’exécution, les frais et les indicateurs. Un rendement
sélectionné manquant bloque une nouvelle simulation. Legacy reste la commande
mensuelle de production et Boosting relève de la recherche.

## Faut-il mélanger des poches ou recalculer les poids des titres ?

- Pour répartir un budget entre trajectoires déjà simulées, utiliser
  [`portfolio/composition`](../../src/alpharank/portfolio/composition/README.md).
  Les frais internes sont déjà inclus. Cette opération ne simule aucun
  ordre de compensation entre poches.
- Pour plafonner une action commune à plusieurs sélections, consolider les
  nominations **avant** simulation dans
  [`portfolio/optimizers`](../../src/alpharank/portfolio/optimizers/README.md).
  `allocate_union` fournit alors une seule ligne par titre à la règle, qui peut
  appliquer un plafond global réglable. Les [mesures de risque](../../src/alpharank/portfolio/risk/README.md)
  distinguent concentration, corrélation des rendements et corrélation des
  écarts à une même référence.

## Pourquoi fixer une référence commune ?

Comparer les méthodes sur le même snapshot, les mêmes exclusions, les mêmes
dates et les mêmes coûts. Le partage du simulateur ne suffit pas à aligner
les univers d’origine. Utiliser SPY en rendement total depuis `adjusted_close`.
Un indice de prix seul ignore les distributions et modifie les écarts mesurés.

## Quand peut-on remplacer le snapshot publié ?

Des fichiers cohérents peuvent modifier les portefeuilles historiques.
Comparer les deux versions à date commune, rejouer Legacy et Boosting,
puis contrôler aussi la dernière décision déjà formée. Un écart inexpliqué
bloque la promotion. Pour changer de composition, le
[contrôle de publication](../../src/alpharank/data/publishing/promotion_evidence.py)
exige la preuve associée à ces entrées selon le
[contrat de rejeu](../data_refresh_replay_contract.md).

## Où corriger un indicateur du rapport ?

Le [contrat des indicateurs](../common_portfolio_backtest_engine.md) et le
moteur Python font référence. Pour fonctionner hors ligne, le navigateur
recalcule les vues depuis les données embarquées. Vérifier leur parité sur
la même version et les mêmes dates avant de livrer le
[rapport complet](../performance_reporting_standard.md).
