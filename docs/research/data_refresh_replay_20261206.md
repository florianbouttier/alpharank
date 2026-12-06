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
[`DATA-039`](../../ROADMAP.md#détail-de-data-039) limite le retéléchargement aux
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
