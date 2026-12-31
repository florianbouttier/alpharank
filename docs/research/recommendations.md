# Historique des recommandations AlphaRank

Chaque fiche conserve la cible communiquée à sa date. Lire aussi les entrées
suivantes pour retrouver les corrections et les retraits. La
[procédure](../performance_reporting_standard.md#journaliser-une-recommandation)
explique comment reprendre le dossier et ajouter une fiche.

## RECO-001

- **Diffusion** 2026-12-28
- **Signal** Clôture du 24 décembre 2026 à 18 h UTC, fin de mois simulée pour janvier 2027.
- **Statut** Recherche anticipée, sans promotion ni rendement réalisé de janvier.
- **Filiation** origine
- **Motif** Préparer une entrée avant la fin du mois avec les dernières clôtures disponibles. Conserver les poids d’origine du mix 40/40/20 étudié le 27 décembre.
- **Méthode** `source_anchor` additionne 20 % de Legacy Fréquence et 20 % de Boosting H6 Top 10 natif. Les deux autres poches sont le S&P 500 à 40 % et l’Europe à 20 %.
- **Cible** 13 actions distinctes et 2 ETF, 100 % investis avant arrondis. Détail ci-dessous.
- **Sources** [Sélection REPLAY-024](data_refresh_replay_20261226.md#clôture-anticipée-du-24-décembre-2026), [expositions REPORT-036](data_refresh_replay_20261226.md#lecture-avant-achat-du-28-décembre-2026) et [archives REPORT-037](data_refresh_replay_20261226.md#accueil-alpharank-du-28-décembre-2026).
- **Empreinte** `de21bc5315a7d409b81f97857cacabf1325ab7366a85806fa68a745337aa1f23`
- **Limites** Les cours ont été reçus les 27 et 28 décembre. Disponibilité au 24 non certifiée, écarts entre millésimes non résolus et actualisation SEC refusée. Le 31 décembre reste une décision distincte.

### Origine des poids

Chaque voix Legacy apporte 20 % divisés par 24 et chaque rang Boosting
apporte 2 % du portefeuille. Cinq titres relèvent des deux stratégies.
Le rang indique l’ordre du score, sans effet sur le poids. Les fractions
donnent les poids exacts. Les pourcentages sont arrondis à quatre décimales.

| Ligne | Voix Legacy | Rang Boosting | Poids exact | Poids du portefeuille |
| --- | ---: | ---: | ---: | ---: |
| MRNA | 4 | 1 | 32/600 | 5,3333 % |
| SN | 4 | 2 | 32/600 | 5,3333 % |
| OKTA | 4 | 5 | 32/600 | 5,3333 % |
| PANW | 4 | 7 | 32/600 | 5,3333 % |
| BIIB | 4 | — | 20/600 | 3,3333 % |
| CRWD | 1 | 9 | 17/600 | 2,8333 % |
| FIS | — | 3 | 12/600 | 2,0000 % |
| FICO | — | 4 | 12/600 | 2,0000 % |
| DELL | — | 6 | 12/600 | 2,0000 % |
| COIN | — | 8 | 12/600 | 2,0000 % |
| CHTR | — | 10 | 12/600 | 2,0000 % |
| CRL | 2 | — | 10/600 | 1,6667 % |
| ROIV | 1 | — | 5/600 | 0,8333 % |
| CSPX.AS | — | — | 240/600 | 40,0000 % |
| IMEU.AS | — | — | 120/600 | 20,0000 % |
| **Total** | **24** | | **600/600** | **100 %** |

SPY et VGK servent de références historiques aux deux ETF UCITS.
La comparaison en EUR utilise SPY dividendes réinvestis comme référence et
10 points de base par unité de rotation des stratégies. Elle exclut les
frais d’ordres sur ETF, de transfert et de change ainsi que la fiscalité personnelle.
Les poids portent sur la cible théorique, avant courtage, change et arrondis.
Les achats effectifs et les positions préexistantes relèvent de Portfolio.

### Pourquoi cette version

Le [test Max Sharpe](selection_sharpe_20261227.md#résultat) a réduit la
volatilité et le Sharpe réalisé. Les [tests de diversification](diversification_20261227.md)
ont étudié le plafond par titre, la concentration et les corrélations des
rendements bruts et relatifs à SPY. Ils restent expérimentaux. La cible
conserve donc ses poids initiaux, sans plafond supplémentaire ni variante
tendance. PANW, CRWD et OKTA pèsent ensemble 13,5 % avant exposition via ETF.
Sur les 252 variations précédant le signal, la corrélation PANW–CRWD vaut
0,863 en brut et 0,847 après déduction des rendements de SPY.

### Preuves de la reprise du 31 décembre

Le reçu local `outputs/anticipation_20261224/receipt.json` a été vérifié le
28 décembre à 01 h 10 UTC. Son SHA-256 figure dans le champ Empreinte.
Le code de calcul était `2af20c1e0eb5b22a6212eeba185decc774f4fe8b`.
Le [candidat scellé](data_refresh_replay_20261206.md#contrôle-inter-vintages)
`5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678`
a été prolongé pour cette étude sur 502 titres admissibles après exclusion de
`SW.US`. Legacy réutilise les calibrations du run
`20261226_134310` et Boosting le pli 16 figé de `classification_h06`.

La fiche a été reconstituée le 31 décembre à partir des pièces du 28.
Les fichiers `01-cible/legacy.csv` et `01-cible/boost.csv` du ZIP
`donnees-01c61c525d2beb3c.zip` permettent de contrôler les voix et les rangs.
Son SHA-256 est `01c61c525d2beb3ca8fcfce5a253a7ca320e2e3344d7d100a97703f2afcb8175`.
Les mois simulés de l’archive, dont décembre formé le 30 novembre, restent
distincts des propositions effectivement communiquées.
Les pilotes d’anticipation `legacy.py`, `boost.py` et `verify.py` se trouvent
dans le répertoire local du reçu, hors Git. Pour rejouer cette étude, il faut
aussi récupérer ces fichiers et les entrées scellées, contrôler leurs empreintes
et isoler les sorties dans un nouvel emplacement.
