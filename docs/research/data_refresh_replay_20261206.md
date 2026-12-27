# AlphaRank au 6 décembre 2026

## DATA-076 — Sources et bornes

Le nocturne `20261205_011506` avait terminé les tentatives déclarées. Le contrôle final a refusé la publication sur `sp500_constituents.max_membership_month`. Son RAW vendredi contenait des ouvertures sans clôtures ajustées, y compris pour SPY. La reprise isolée des 3 et 4 décembre a fourni une clôture valide pour les 503 membres admissibles le lundi et SPY. La cotation brute de clôture SPY du vendredi est 728,080017 USD.

Le registre candidat applique AES → SN à l'ouverture du 2 décembre et TECH → RKT à l'ouverture du 4 décembre. L'univers du 1er décembre garde AES et TECH. La composition applicable à l'ouverture du lundi compte SN et RKT. Le fichier mensuel d'origine reste intact, et la projection aux heures effectives porte le SHA-256 `6374eebced557791135fc9b975b1def0b73eaee5dbf0249374e87082c7b7378b`. [Annonce S&P du 23 novembre](https://press.spglobal.com/2026-11-23-SharkNinja-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600) · [Annonce S&P du 1er décembre](https://press.spglobal.com/2026-12-01-Rocket-Companies-Set-to-Join-S-P-500).

| Première composition candidate | Portée | Composition | SHA-256 du manifeste |
| --- | --- | --- | --- |
| `monthly_candidate_causal_dec1` | Apprentissage mensuel jusqu'à la clôture du 30 novembre, entrée classique du 1er décembre observée | `ec28cdeb01756ed93e45c39da0f850ae31f21385a4fbe4bd07a7d9ee910adfd3` | `83a0e9ef9463c7e94c12f6cdbba27d338f48e65e2e3335e4ca582c7aa82ba5e9` |
| `friday_candidate_reviewed_rkt_20261206` | Marché jusqu'au 4 décembre | `e3abee6a46bf16404d59861de043b4e4d32c0b1087f5a9489228d5601ad2a313` | `8144feb7e7d991dffca283acb6212e4d9738949703c79ec48bdb369d5eba2f8e` |

Les deux premières compositions ont passé le validateur sur neuf fichiers. Le rapprochement au 30 novembre conserve exactement 3 772 011 observations actions, 5 512 observations SPY et 228 195 lignes canoniques de composition antérieures à décembre. Les 2 425 lignes historiques ajoutées concernent SN et RKT. Aucun des deux symboles ne figure dans l'univers avant décembre. La variation de prix RKT du 2 mars 2021 est admise par une revue isolée liée à la cotation exacte et au document judiciaire. [Document judiciaire](https://www.govinfo.gov/content/pkg/USCOURTS-mied-1_21-cv-11528/pdf/USCOURTS-mied-1_21-cv-11528-5.pdf#page=28).

L'export SEC récent a été exécuté et rejeté sur cinq tables historiques. Le SHA-256 du garde est `d1eca67b658c4e2e1f667a3c8fe89b0a83852b5e82709f5cafbd4d14cad46f0d`. Les candidats consomment le paquet SEC-only validé d'octobre, dont le dernier dépôt date du 30 octobre, dans le délai de fraîcheur de 45 jours pour le cutoff courant. Le Legacy classique utilise `no_sec_fundamentals_v1` et le profil Boosting commun retient les EMA prix relatives.

Le panneau de cotations nominales du vendredi est un reçu indépendant. Son manifeste porte le SHA-256 `255480f0c986c7053a33d7ba6468073faec62395142320b1f8287734d953324a` et sa table de cotations le SHA-256 `6c59ef690871051a3bc2ca385e7f857b094a1974c9e8546e2b8f4b07d4959ac9`. Le pointeur de production a conservé le SHA-256 `5c2d0ec0a6cd716543e03b3caa5662d8c0f096d048c371b1c29ef2ad411642e4`.

## Restauration de la continuité des cours

Le premier candidat mensuel `ec28cdeb…fd3` avait passé le validateur de
composition mais perdait 266 clés présentes dans l’archive d’octobre
`e0e6045a…ef95a`. Le moteur commun a ensuite refusé six positions TTD détenues
en septembre. La passerelle de maturité des sortants de
[`DATA-039`](../archive/roadmap_20261227.md#détail-de-data-039) limite le retéléchargement aux
retraits récents. Pour conserver les cours validés après cette fenêtre, la
composition suivante reprend la lignée prix exacte de l’archive d’octobre.

| Titre | Cotations archivées rétablies |
| --- | ---: |
| TTD, BLDR, CTVA, TAP | 51 chacune |
| KVUE | 50 |
| PSKY | 11 |
| WBD | 0 |

La cotation WBD archivée du 5 octobre reste en quarantaine séparée, avec
ouverture nulle et volume de 40. Le règlement en cash du 6 octobre n’est pas
une cotation d’ouverture. Pour PSKY, neuf cotations d’archive après le
changement d’inscription concordent avec SKYD, titre de même classe. Elles
documentent la continuité du prix historique. [Pièce SEC WBD](https://www.sec.gov/Archives/edgar/data/2041610/000110465926113913/tm2626659d7_ex99-1.htm) ·
[Pièce SEC du transfert PSKY](https://www.sec.gov/Archives/edgar/data/2041610/000110465926113913/tm2626659d7_8k.htm).

Le 30 octobre, le prix brut de KVUE vaut 19,31 USD dans les deux acquisitions.
La marque ajustée cohérente avec l’archive et l’ancre du 19 août
(`1.0119317523`) vaut 19,5404015967522 USD. La reprise simultanée de la série
d’octobre et de cette clé garde un rendement du 29 au 30 octobre de −1,28 %.
La greffe de la série d’octobre sur le seul dernier prix brut aurait créé une
baisse artificielle de −2,44 %. Le 30 octobre était la dernière séance
ordinaire avant la fusion du 2 novembre. [Pièce SEC KVUE](https://www.sec.gov/Archives/edgar/data/55785/000110465926120990/tm2628636d1_8k.htm).

Le candidat du rejeu se trouve sous
`outputs/data_refresh_replay_20261206/monthly_candidate_repaired_dec1_sealed/composed_history/alpharank_input_20261206_003915_5d388a9cc4ae`.
La recomposition conserve exactement 3 772 513 barres du premier candidat,
ajoute 265 barres d’archive et révise la seule clé KVUE citée. Le benchmark et
le calendrier S&P sont identiques octet pour octet. Le validateur strict
vérifie les neuf fichiers, les clés, la fraîcheur des 503 membres et la
série économique du nouveau candidat. Les neuf hashes par fichier de
l’archive d’octobre correspondent à son manifeste. Son empreinte logique de
série économique varie avec la sérialisation actuelle. L’archive sert de
source aux lignes identifiées avec leur lignée d’origine.

| Preuve sous `outputs/data_refresh_replay_20261206` | Identifiant complet ou SHA-256 |
| --- | --- |
| Composition mensuelle réparée `5d388a9c…8678` | `5d388a9cc4ae4f4cacb713a23619a9c219e63d3162d20b7f3bb4928efc1b8678` |
| Manifeste du snapshot réparé | `daf9d63ceea0b2ccb2b4d75eb15b31ff0785395e2f26d2c0676109a41b02fe00` |
| `monthly_candidate_repaired_dec1_sealed/candidate_validation.json` | `6ae9002ff6c44ce9a76a41dc75b2ad0d069a99ba710d89f8907d79d9b554f75c` |
| `monthly_candidate_repaired_dec1_sealed/reconstruction_receipt.json` | `cd63bc37aec96d3d1cece241657fd02385e3bc79eb9d07576c0a03750fe0053b` |
| `monthly_candidate_repaired_dec1_sealed/restored_exact_october_rows.parquet` | `8b947fc3d8adf5c2a2b3533e623f6d6958b2892742beeda404e10dde31937042` |
| `monthly_candidate_repaired_dec1_sealed/quarantined_wbd_mark.parquet` | `5a162ffe62ed12bcc31fb08733cb535ca947b8453406bcd1e15449e7988860c3` |

La composition du vendredi et son reçu de 504 cotations restent des sources
séparées pour évaluer la session du 4 décembre et préparer l’entrée de lundi.
Le snapshot réparé seul fournit l’historique des modèles. Les fichiers RAW
et la composition désignée par le pointeur de production conservent leurs
hashes.

## REPLAY-020 — Rejeu classique et panier du 7 décembre

### Premier essai du rejeu

Le premier Legacy a exécuté ses quatre passes Optuna de 17 fenêtres, 30 essais
par fenêtre, avec seed et nombre de workers habituels. Son paquet passe le
validateur en mode strict. Boosting H6 a ensuite produit 502 scores du 30
novembre sur le même snapshot. Les deux allocations Top 5 sectorielles ont
produit 185 décisions chacune. Ces décisions incluent le panier de décembre,
dont le rendement reste immature.

Le moteur commun a arrêté la simulation de ce candidat sur six positions TTD
de septembre, détenues après le signal du 31 août. Le snapshot d’octobre conserve les cotations
validées de la position. Le rendement du titre sur ce mois est de −11,2974 % à
partir des clôtures ajustées de 13,72 USD et 12,17 USD du
31 août et du 30 septembre. La sortie de TTD de l’indice est effective le
21 septembre avec annonce du 4 septembre, après la décision. Le refus ne
déclenche ni exclusion rétrospective, ni changement d’allocation, ni retour
imputé. Le reçu `models_classiques/common_blocked_receipt.json` conserve le
rejet et les hashes.

Une anti-jointure des clés de cotation a révélé le même défaut sur d’autres
titres sortis de l’univers. Le rebuild de décembre démarrait de la référence
EODHD/août et de l’univers courant. La passerelle de maturité des sortants
ne retélécharge que les retraits récents. Sans reprise de l’historique
validé d’octobre, certaines clés précédemment reçues sont ainsi devenues
inaccessibles alors que les anciennes positions en ont besoin. La correction
opérationnelle s’appuie sur la composition d’octobre scellée et conserve
la preuve du premier refus.

Le rejeu repart du snapshot réparé `5d388a9c…8678` et du code
`df68b8d881a0ba622649776b0eca42c512973f3f`. Legacy relance ses quatre passes
Optuna réelles (17 fenêtres, 30 essais par fenêtre, un worker). Le validateur
`validate_legacy_replay_package.py --strict-code` accepte le paquet
`20261206_013931`. Le profil de comparaison H6 recalcule Boosting et produit
502 scores de novembre, dont le rendement de détention de décembre reste en
attente. Les deux allocations sectorielles comptent 185 décisions chacune,
dont 184 mois valorisés et un panier en attente.

Le moteur commun produit 184 mois réalisés d’août 2011 à novembre 2026 après
réintégration de TTD au rendement ajusté de −11,2974 % dans les six bras
auparavant bloqués. Les 5 706 lignes de titres et poids Legacy Frequency/Equal
du rejeu réparé sont identiques au premier essai. Les 502 scores Boosting de la
décision du 30 novembre sont également identiques après réapprentissage. Les
douze paniers du lundi conservent exactement leurs 130 cibles provisoires.

La convention classique utilise les clôtures ajustées de référence et 10 pb
multipliés par le turnover pour les stratégies. Le benchmark est SPY total
return. Les paniers d’octobre et de novembre ont tous des titres ou poids
différents, issus des décisions des 30 septembre et 30 octobre. La valeur
finale base 100 ci-dessous compose les deux rendements mensuels nets.

| Stratégie | Octobre | Novembre | Fin novembre, base 100 |
| --- | ---: | ---: | ---: |
| Legacy · Frequency | −12,82 % | −9,59 % | 78,83 |
| Legacy · Equal | −14,89 % | −10,97 % | 75,77 |
| Boosting · Top 5 | +6,19 % | +6,21 % | 112,79 |
| Boosting · Top 10 | +6,12 % | +10,97 % | 117,76 |
| Boosting · Top 15 | −1,55 % | +3,72 % | 102,11 |
| Boosting · Top 20 | +0,65 % | −0,58 % | 100,07 |
| Boosting tendance · Top 5 | −8,44 % | −15,98 % | 76,93 |
| Boosting tendance · Top 10 | −10,82 % | −13,06 % | 77,54 |
| Boosting tendance · Top 15 | −12,73 % | −14,18 % | 74,89 |
| Boosting tendance · Top 20 | −9,40 % | −12,81 % | 78,99 |
| Boosting · Top 5 sectoriel | +3,33 % | +3,13 % | 106,56 |
| Boosting tendance · Top 5 sectoriel | +2,40 % | −9,78 % | 92,39 |
| SPY · Total return | −0,91 % | −3,02 % | 96,10 |

### Rapport et entrée hypothétique du lundi

Livraison locale sous `outputs/performance_reports/classiques_20261206_candidate/`.
Le rapport canonique couvre les douze stratégies et SPY avec historiques,
portefeuilles, méthodes, filtres et sept vues versionnées. Il contient la
version quotidienne stricte, la version quotidienne
`last_observed_mark_v1` et cinq anciennes vues conservées. La version estimée
comptabilise 697 valorisations quotidiennes estimées sur d’anciens trous de
prix. Le registre publie les dates et titres manquants et rapproche les
valorisations de la référence mensuelle. La vue quotidienne stricte reste
accessible par le sélecteur. Le suivi du panier figé du 1er au 4 décembre est
identifié séparément de la performance réalisée.

Les paniers de décembre sont issus du signal du 30 novembre. Le lundi
7 décembre est le scénario d’entrée tardive. La dernière clôture disponible
à la date du 6 décembre est celle du 4 décembre, qui sert uniquement de prix
de référence. Les douze paniers totalisent chacun 100 % et comprennent 130
lignes, toutes cotées au 4 décembre et admissibles dans l’univers du lundi.
Le registre ne signale aucun événement terminal dans ces paniers.

| Reçu ou artefact | SHA-256 |
| --- | --- |
| `models_classiques/common_blocked_receipt.json` | `4d11ce8f558d320b952eeead10f3a0da0c7aecc87c0bcca89f5f8511fdff99ea` |
| `models_classiques_repaired/models_receipt.json` | `2d1f954be361a14029bbf0104a417c70e6a0d135702c2c162797af41abe5e198` |
| `models_classiques_repaired/common/manifest.json` | `a60640063faa0389b961a37d2896b032612507647654193d5b0358e08fe7ce95` |
| `canonical/backtest_performance_report.html` | `595c7bd8c37f49e4a6adfe12eb1641b9590cec22a930ab18553178c797a1a1ac` |
| `canonical/analysis_manifest.json` | `49279e7d7aee2b4dd37fed34ab99aea3e592a2666c525b2e68cf4c7c3a6de8fd` |
| `canonical/versions_catalog.json` | `16151a06cefaed239da40ca00b2a499719eb2050cd877a1ac5e4ddbcf8c82e4b` |
| `monday/panier_lundi_20261207.md` | `cf3ea57ac90324a03795c006ce03cfa83399d5b82f23f7974587da4e8856049b` |
| `monday/positions.parquet` | `c31afadc56d169070b5ea97956f532d680d912e17506ff86e72a704978911d59` |
| `monday/receipt.json` | `1ee8ba4470cd2f8b95e33e681e90408dfe3e9c6854072ab7380e6830b6ee9499` |
| `refresh_audit/classical_last_formed_october.json` | `29876f508efc15fe6bad4753055149cc7f7dada13e3c83a00f6a09301d442c7f` |
| `refresh_audit/classical_last_formed_october.html` | `6cae52522dd3d5e149b72a533961be9bf0da03f8b550579eadb2344601c2b3c0` |

### Contrôle inter-vintages

Le dernier panier formé dans l’archive est celui d’octobre, décidé le
30 septembre. Le rapprochement compare ses 126 positions aux 126 positions
d’octobre recalculées. Huit stratégies ont au total 14 substitutions.
Les poids des titres communs sont identiques. Les deux Legacy, le Top 5
tendance et le Top 5 sectoriel natif conservent leurs titres et leurs poids.

Le CLI standard `scripts/validation/audit_refresh_replay.py` produit le
verdict `code_config_runtime_drift` et un code retour 2, sous
`outputs/data_refresh_replay_20261206/vintage_audit_canonical/`.
Son reçu JSON porte le SHA-256 `f6dc1473dcd002074203068bbc8ec2814f430bc063840fb7353e56583f4ccdcd`.
L’audit historique relève 2 383 clés ajoutées, toutes OKTA, et 17 745 clés
prix communes modifiées sur 175 titres, sans retrait de clé au cutoff du
30 septembre. Les lignes VMRK, FERG et SKYD concentrent 12 761 différences.
Dans le Top 5 natif d’octobre, ZTS passe du rang 6 au rang 5 et remplace
INTU, dont le rang passe de 5 à 7, sur une cible de 20 %. Les hyperparamètres
H6 sont identiques et son horizon de scoring s’étend de septembre à
novembre. Le registre terminal Legacy, des modules du moteur et l’inventaire
du runtime diffèrent entre les deux runs.
La jointure de positions du replay commun produit 1 375 ajouts, 1 215 retraits
et 141 variations de poids. Le CLI cherche les anciens titres uniquement
dans les paniers Boosting encore immatures du nouveau run. Pour la décision
de septembre, faire référence au rapprochement exact des douze stratégies,
qui lit les positions d’octobre désormais réalisées. L’attribution causale
exhaustive des écarts historiques reste ouverte et la promotion est bloquée.

### Validations exécutées

54 tests ciblés de composition, calendrier, replay commun, sectoriel,
reporting et comparaison inter-vintages. La validation stricte Legacy,
les gates de lignée du moteur commun et les deux replays sectoriels passent.
Le serveur local charge les sept vues et répond pour les fenêtres quotidienne
et mensuelle du 1er octobre au 30 novembre, ancrées à la clôture du 30
septembre. Le rendu Chrome monte les graphiques sur ordinateur et mobile.
Les manifestes lient le backtest du 30 novembre et les cibles de décembre aux
sources respectives. Leur champ `model_replay=not_rerun` qualifie la seule
étape de rendu quotidien, construite à partir du nouveau rejeu scellé.

## REPORT-035 — Rapport complet hors ligne

Le HTML autonome est généré depuis les sept versions scellées sous
`outputs/performance_reports/classiques_20261206_hors_ligne/`. Les sept
identités économiques et les 17 ledgers de la collection conservent leurs
empreintes. Le rapport ouvre les 13 séries actuelles sur l'historique complet
et affiche les 130 positions du panier courant dans l'onglet Portefeuilles.

Le bloc de données de la version courante contient 50 141 lignes historiques,
2 405 lignes de référence mensuelle et 52 lignes de suivi. Il pèse 1 108 279
octets en gzip. Le HTML complet pèse 88 479 773 octets. L'essentiel de la
taille provient des tableaux de statistiques et de compositions conservés
dans les sept archives, décompressées au moment de la consultation.

| Artefact | SHA-256 |
| --- | --- |
| `backtest_performance_report.html` | `bac86b399e58fa1b2a7bc6a1068ffe1302be5f5a3141ff0cfccd7a6e4dec1657` |
| `analysis_manifest.json` | `6bdec1429feeea9a16397f936b9ce3b6f139517a8f7e347186bf0352aaf9a327` |
| `versions_catalog.json` | `c85d4830bd3e0f56aad737aa13e8c201f362aeb4972572a42458420fc55e1d6f` |

La parité avec Python couvre 18 fenêtres réelles quotidiennes, mensuelles ou
de suivi, ainsi que compositions, corrélations, frontières et diagnostics,
au seuil absolu de `1e-10`. Les 145 tests Python et 21 tests JavaScript
passent. Chromium a ouvert une copie seule du HTML en mode hors connexion,
aux formats ordinateur et mobile. Les 13 séries, les dates libres du
1er octobre au 30 novembre, les compositions, frontières, positions, sept
versions et le suivi de décembre ont été contrôlés sans requête HTTP(S).
Le comparateur quotidien et mensuel a été vérifié avec les refus explicites
des mois incomplets et des dates hors couverture.

Le 27 décembre 2026, l'intégration sur `06743f0` a été revérifiée avec
268 tests Python portefeuille/reporting et 23 tests JavaScript réussis,
le build React et les contrôles de format. La parité Python/navigateur
à `1e-10` a également été rejouée sur cinq fenêtres réelles (historique
complet, dates libres, octobre-novembre, référence mensuelle et suivi),
avec les compositions et corrélations, ainsi que 168 points de frontière
pour chaque fenêtre historique ou mensuelle. Les sept identités économiques
et les empreintes des 17 ledgers historiques correspondent aux archives
du 6 décembre, dont le HTML et les manifestes restent conservés.
Le groupe CI a également validé ses 49 tests et le typage de 59 fichiers.
Les inventaires enregistrent 931 scénarios et les 17 tests du rapport
remesurés. Un wheel construit depuis l'index a été inspecté puis importé
depuis son contenu extrait, avec les cinq modules JavaScript de calcul
et leurs empreintes, le bundle et le fichier de dépendances verrouillées.
