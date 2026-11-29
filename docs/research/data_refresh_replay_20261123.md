# Refresh et portefeuilles du 23 novembre 2026

**Rôle : preuve datée du refresh, des apprentissages et des contrôles ; aucun
résultat non exécuté n'est présenté comme acquis.**

## Demande et bornes

Le propriétaire demande un téléchargement frais, les apprentissages classiques
et tous les paniers pour un achat le mardi 24 novembre. Les prix de référence
sont ceux du vendredi 20 novembre. En méthode mensuelle classique, le signal
vient du dernier mois clôturé, octobre, pour les paniers de novembre. Un éventuel
scénario traitant le 20 novembre comme une fin de mois doit rester distinct.
Le propriétaire confirme le 24 novembre les paniers mensuels classiques :
aucun scénario de fausse fin de mois n'est demandé.

Le dernier HTML `REPORT-032` n'était pas un nouvel apprentissage : ses 126
positions provenaient de la décision de septembre pour octobre ; leur suivi
prix atteignait le 20 novembre. Le pointeur de production référence encore la
composition `9a2058c9…425ad` du 20 août, alors que ce rapport utilise le candidat
`e0e6045a…ef95a` du 31 octobre. Ces deux références doivent rester distinguées
dans l'audit, sans promotion implicite de l'une ou de l'autre.

## Univers officiel de novembre (`DATA-049`)

L'[annonce primaire S&P du 30 octobre](https://press.spglobal.com/2026-10-30-Okta-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600)
annonce OKTA en remplacement de KVUE avant l'ouverture du 4 novembre. Le registre
reçoit uniquement cet événement additionnel ; les événements déjà enregistrés
restent identiques. La date de connaissance conservatrice est le 30 octobre
à 23:59:59 America/New_York (UTC−4), l'effet le 4 novembre à 00:00 (UTC−5).
Cette date d'effet n'est ni un prix ni une contrepartie actionnaire KVUE.

La régression exige que KVUE reste membre aux décisions du 30 octobre et du
3 novembre, puis qu'OKTA le remplace au 20 novembre ; la reconstruction mensuelle
conserve octobre et ajoute novembre. L'heure d'effet du registre est
conservatrice à l'intérieur de la date officielle ; elle ne prétend pas dater
une transaction de bourse.

Validation : huit tests d'ingestion/membership verts (la nouvelle régression
échouait avant l'ajout), 27 configurations validées. Les 228 559 lignes jusqu'à
octobre sont exactement égales avant/après, les anciens événements sont
inchangés et novembre conserve 503 membres. Registre SHA-256
`e5db75f0bde24085f4d09aea722d5f01a9390a0c00e7ddbb13cf58df59d5c095`.
Audit préalable en lecture seule sous
`outputs/data_refresh_replay_20261123/constituents/` ; le fichier de membership
actif n'a pas été modifié pendant cette validation.

## Préflight d'acquisition (`DATA-050`)

- Worktree initial propre, branche `main`, commit `d566c949…7fae0`.
- Espace libre observé : environ 2,1 Gio ; aucun fichier utilisateur supprimé.
- Le verrou `20261122_011505` référence le PID 62657, absent ; il ne représente
  pas une acquisition actuellement en cours.
- La transaction interrompue conserve exactement les mêmes 140 enfants de
  `history/output` qu'à son ouverture : aucun ajout tiers n'est exposé au
  rollback à cet instant. À revérifier avant la reprise automatique.
- Onze des treize fichiers raw sont identiques aux sauvegardes ; seules deux
  tables de référence générale, neuf lignes, ont été modifiées. Aucun prix ou
  fondamental frais du 22 novembre n'est revendiqué ; cause d'arrêt inconnue.
- Le lot comparable du 31 octobre a acquis les sources en environ 51 minutes.
  Ses nouveaux fichiers, hors clones COW, représentent environ 518 Mio. Une
  enveloppe de 1–1,5 Gio paraît plausible, sans garantie du pic de temporaires
  ou du système : la marge doit être surveillée avant chaque phase.

## Première tentative d'acquisition, incomplète

Le registre a été committé et poussé avant l'acquisition (`DATA-049`). La
reconstruction mensuelle réelle `20261123_011622` conserve les 228 559 lignes
antérieures et ajoute les 503 membres de novembre. L'ancien CSV a été figé
par clone APFS dans `outputs/data_refresh_replay_20261123/frozen_reference/`.

La commande normale d'ingestion a démarré le 23 novembre, run
`20261123_001623`, avec `--start-date 2005-01-01 --end-date 2026-11-21` : la
borne fournisseur exclusive conserve comme dernière séance attendue le
20 novembre. La résolution des références et leurs hashes a été capturée avant
le lancement dans `baseline_resolution.json`, sous le même dossier de refresh.
Le journal est `logs/data_refresh/20261123_acquisition.log`.

Après le lancement, la marge disque système est descendue vers 370 Mio et la
mémoire virtuelle utilisait environ 2,8 Gio. Un échantillonnage natif du
processus d'ingestion a mesuré une empreinte de 9,3 Gio pendant un tri Python ;
le journal est resté arrêté à 01:18:01. Le 24 novembre, le PID n'existe plus et
aucun résultat final n'est présent : la cause exacte de sa terminaison n'est
pas établie. Seules les petites tables de référence du run sont persistées ;
aucun téléchargement complet ni nouvel apprentissage n'est revendiqué.

## Correction mémoire préalable (`DATA-051`)

L'archive RAW v1 reconstruisait toutes les valeurs de toutes les versions en
dictionnaires Python avant chaque acquisition. Le correctif garde l'état et
les empreintes en colonnes, avec un index SHA-256 binaire sans perte. Les
recherches de références construisent leur table sur les clés demandées, pas
sur toutes les valeurs historiques. Seuls les payloads nécessaires à l'état
demandé sont retenus ; chaque Parquet visité est néanmoins lu séparément.

Une première validation grandeur nature a aussi exposé la rétention des blocs
par les vues de chaînes Arrow. Une seule empreinte de 64 octets retenait un
bloc de 64 000 octets sur la petite régression. Une matérialisation colonnaire
compacte détache maintenant l'état et les valeurs sélectionnées des anciens
blocs, sans modifier leur contenu. La régression échoue lorsque cette
compaction est désactivée. Aucun ancien fichier RAW n'est réécrit ni supprimé.

Le contrat v1 reste inchangé : hashes JSON logiques identiques, événements et
restaurations non dupliqués, validation des fichiers, snapshots parents,
cycles et références. Deux tests supplémentaires conservent la distinction
entre un événement `missing` et un hash absent sur un autre événement.
Les premiers tests de non-régression échouaient bien avant les corrections.
Le croisement des deux writers et des deux lecteurs sur cinq vintages donne
les mêmes données, événements et manifestes logiques ; les fixtures conservent
aussi l'ordre historique des colonnes d'un résultat vide.

Validation finale : 22 tests RAW/transaction et 60 tests ciblés distincts
d'ingestion, d'archive et de qualité verts ; Ruff ciblé et différentiel sans
nouveau diagnostic ; documentation et liens verts. Le contrôle de tailles
global conserve huit régressions antérieures hors périmètre, aucune sur le
correctif ; sa baseline n'est pas réinitialisée.

Le probe final en lecture seule valide les **73 vintages** et reconstruit le
dernier état de **2 781 482 lignes / 506 tickers** du vrai run RAW
`20261109_011506`. Chaque hash de fichier
et de snapshot parent est vérifié ; le pointeur reste inchangé et le digest
logique demeure `5eeed64e7cc0d719a81790a5e8a2abf61adde8b21397aed4e637ea6903dc9d93`.
Exécution terminée avec code 0 en **385,027 secondes**, pic RSS macOS de
**4 154 802 176 octets**. Cette mesure RSS n'est pas directement interchangeable
avec l'empreinte native de 9,3 Gio échantillonnée sur la première tentative ;
ce n'est ni une mesure avant/après stricte, ni le pic garanti du pipeline entier.

Preuves ignorées par Git, sous la racine de travail datée :

- `raw_archive_memory_probe.py`, exécuté avec `POLARS_MAX_THREADS=2` ;
- `logs/data_refresh/20261124_raw_archive_probe_final.log`, SHA-256
  `035506ebce17a2592f1e0372b1f36e8f31ff814090fa216f31b6dad218846ee6` ;
- `DATA-051_junit.xml`, SHA-256
  `dc54ae65a3f7e4f694977d297b1bcffed8c2548e2d6d09dcd59d4c344a203cca` ;
- `DATA-051_size_check.json` et `DATA-051_ruff_report.json`.

Le disque, à nouveau à 3,8 Gio au début de la reprise du 24 novembre, est
retombé vers **350 Mio** avec la réservation de swap. Aucun fichier utilisateur
n'est supprimé. Cette marge ne suffit pas aux nouveaux fichiers d'acquisition
et aux apprentissages ; une libération d'au moins 3 Gio est demandée. Le
correctif est validé, mais la reprise réseau reste à effectuer.

Les références figées sont encore intactes : pointeur de production SHA-256
`5c2d0ec0a6cd716543e03b3caa5662d8c0f096d048c371b1c29ef2ad411642e4`
et manifeste du candidat d'octobre SHA-256
`e2d9381fc08a0f5510df508e0a9a24b4e6af24b27980cfef04da3f4f671b1d58`.
La transaction interrompue conserve ses mêmes 140 enfants historiques,
zéro ajout et zéro retrait ; aucune récupération manuelle n'a été forcée.

## Verdict du 24 novembre

Acquisition complète à reprendre ; composition, apprentissages, contrôles
historiques et nouveaux portefeuilles restent à exécuter. Aucun ancien panier n'est publié comme un
nouveau résultat et aucun ordre ne doit être envoyé par ce workflow.

## Reconstitution hors réseau au cutoff du 20 novembre

Le 28 novembre, la place disponible atteint 19 Gio. Les répertoires des runs
du 22 et du 23 novembre ne contiennent que les tables de référence. La chaîne
RAW des cours passe du 9 au 25 novembre. Le run `20261125_011506` est le
premier reçu complet conservé qui couvre la date demandée. Il atteste les
tentatives de toutes les sources et la couverture réseau SEC des 503 membres.
Son original reste intact, avec ses échecs fournisseur et le rejet de cinq
exports fondamentaux. Le run du 28 novembre reste également intact.

Une vue de travail distincte borne les cours par `date`, les faits SEC par
`filing_date` et les calendriers et actuals par `reportDate`, au 20 novembre
inclus. Les filtres laissent 2 518 768 lignes actions et 5 507 lignes SPY.
Le 20 novembre, les 503 membres ont un cours ajusté, plus CTVA comme passerelle
de maturité, et le benchmark SPY est aussi présent. Les 33 observations
contemporaines préservées par le reçu `valuation_20261121_122307` concordent
à la précision stockée sur `close` et `adjusted_close`.

La vue SEC garde 512 493 faits Companyfacts et 24 faits filing, puis fusionne
4 523 entrées de calendrier et 39 034 actuals avec le RAW cumulatif scellé
du 31 octobre. La référence générale reste celle du 31 octobre, pour éviter
de dater rétroactivement des métadonnées récupérées le 25 novembre. Les
deux fichiers de cours et les cinq fichiers de reconstruction SEC sont liés
à leurs sources dans `cutoff_reconstruction_receipt.json`, sous
`outputs/data_refresh_replay_20261123/recovery_20261125_cutoff20/`. Le reçu
lie aussi par SHA-256 le CSV des 33 rapprochements, les entrées et résultats
découpés, le manifeste RAW et le fichier d'événements Yahoo du 25 novembre.

La reconstruction conserve la date de collecte du 25 novembre dans la
provenance et n'attribue pas cette date aux cours ni aux publications SEC.
Les 33 rapprochements ne couvrent qu'une partie de l'univers. Les valeurs
historisées reçues le 25 peuvent diverger de ce qu'un téléchargement complet
aurait retourné le 20 novembre. Le 20 est le cutoff de valorisation. Pour les
paniers classiques détenus en novembre, le cutoff de décision reste la dernière
clôture d'octobre.

### Contrôles prix et versions SEC

La prévalidation séparée des prix, sous `price_preflight_october_sec/`, passe
les contrôles d'identité, de mouvements extrêmes, de révisions et de conservation
de l'historique inactif. Elle contient 3 769 564 lignes pour 849 tickers, avec
les 503 membres et SPY au 20 novembre. Aucun rendement historique ne franchit
le seuil de révision, aucune clé prix du préfixe validé n'est supprimée et
aucune clé EODHD inactive n'est manquante. SPY conserve à l'identique les
5 441 lignes validées au 19 août et prolonge la série de 66 séances. Les
fondamentaux d'octobre servent uniquement de référence au contrôle de
fraîcheur de cette étape. SHA-256 du manifeste prix
`6906eca63eef56ac1574206c1b7c0f7fd92c3e240c7e1e09a88851fd7c697e96`.

La première reconstruction SEC remplaçait les faits de chaque ticker présent
dans la réponse. NAVI illustre la perte induite. Octobre conservait 484 faits
depuis mars 2013, tandis que les quatre acquisitions vérifiées de novembre
renvoient chacune 19 faits dont la période la plus ancienne est juin 2025.
La reprise qui conserve les versions SEC d'origine est isolée sous
`outputs/data_refresh_replay_20261123/recovery_20261125_cutoff20_preserved_sec_versions/`.
Elle fait passer les faits Companyfacts à 520 349 lignes sans clé doublonnée
ni suppression d'une version déjà retenue en octobre. Le journal distingue
598 versions absentes de la réponse, dont les 484 de NAVI, et 11 révisions
de valeur sur des clés communes. Aucune valeur commune ne change parmi les
faits dont la période économique précède la borne historique du 20 novembre
2024. La récupération ajoute aussi des faits historiques SEC d'OKTA,
nouvellement membre en novembre. Le manifeste RAW est scellé par le SHA-256
`6a40c8ad13630c0f840710dee513f4f301ce0bd567a524df184f8c187526d35a`.

### État de la composition au 28 novembre

Les deux essais d'export SEC strict comparent les valeurs au package du
31 octobre avec la gate historique active. L'essai issu du RAW qui perd les
versions de NAVI a été suspendu à `2026-11-28 15:54:59 UTC` pour donner la
priorité au calcul cumulatif. Le journal `sec_resource_schedule.log` conserve
les états des deux processus. Le second essai poursuit le calcul local. À ce
contrôle, aucun manifeste SEC strict final, snapshot composé ni nouveau
replay mensuel n'est produit par cette récupération. La composition reste
conditionnée à la validation SEC stricte et à la vérification conjointe des
prix. Le pointeur de production reste celui du 20 août.

### Motif du rejet de l'acquisition originale (`REPLAY-019`)

L'audit de `20261125_011506` lit les deux contrôles de prix réussis et isole
le contrôle historique des fondamentaux. Il nomme les cinq tables bloquées
(résultat, bilan, flux de trésorerie, nombre d'actions et résultats publiés)
et scelle 44 fichiers. Le JSON `refresh_replay_report.json` se trouve sous
`outputs/audit_followup_20261128/original_20261125_rejection/`,
SHA-256 `8106d1612ebc7ef70032461f1e1f3565f2e0f1adf14e3bce07a646b6a6bf9a86`.
Ce verdict concerne la tentative originale. Le nouvel export cumulatif
doit passer son propre contrôle.

### Refus de l'export SEC borné à OKTA (`DATA-061`)

Le [registre des changements S&P](../../configs/data_quality/sp500_constituent_changes_2026.json)
ne contient qu'une opération pour OKTA. Son admission est effective le
4 novembre 2026 à 00:00 New York, avec une connaissance enregistrée au
30 octobre à 23:59:59 New York. Le package SEC du 31 octobre n'avait aucun
export historique pour OKTA. La reprise cumulative ajoute des faits SEC
anciennement déposés pour ce nouveau membre.

Le test a isolé les lignes `OKTA.US` dans les cinq tables RAW du candidat
cumulatif et dans les cinq exports comparables d'octobre. Il a exécuté la
commande `build_sec_output_package.py` avec `--expected-through 2026-11-20`
et la gate historique active. Celle-ci examine les périodes jusqu'au
20 novembre 2024. L'export est sorti en échec après 32,73 secondes.

| Famille bloquée | Lignes historiques ajoutées |
| --- | ---: |
| Compte de résultat | 30 |
| Bilan | 31 |
| Flux de trésorerie | 30 |
| Nombre d'actions | 24 |
| Résultats publiés | 23 |

Les cinq familles ont zéro suppression et zéro modification d'une clé
commune dans ce test. Sous
`outputs/data_refresh_replay_20261123/recovery_20261125_cutoff20_preserved_sec_versions/okta_historical_gate_probe/`,
`probe_input_receipt.json` lie chaque source et sa projection sur OKTA par
SHA-256 `c8ab1c4ca9affd9b0ee52ca5aaf338272b9fd12f6575060b241619f4745efb26`.
Le verdict `bounded_gate_result.json` porte le SHA-256
`5d2e88c7ef6c8fafecf30735185fe8b4c92d64205bdd6c1e3afe094d7b9f8970` et lie
le rapport produit par la gate, SHA-256
`8d7375b546311e58b4f487cffb7011085de2b4e1820b0dd2dcc453cd6af4fd01`.

Les deux dossiers de reprise comportent maintenant les six prototypes
Parquet exigés par l'export Legacy. Chaque prototype est vide et reproduit
exactement le schéma de la référence racine. `reference_schema_receipt.json`
lie les fichiers sources et les prototypes. Dans le dossier cumulatif, son
SHA-256 est `862f3ff1fa742320404a5f6c11285a296c81ad0ed62b2c95a165f45e487946e3`.

Le shell de reprise exécute la construction prix et la composition isolée
uniquement après un code retour zéro de l'export SEC strict. Une sortie en
échec conserve le journal et le dossier d'export diagnostique, puis arrête
la chaîne. Le test identifie un motif de refus reproductible pour OKTA.
L'export complet doit encore mesurer et attribuer toutes les différences
avant toute décision de révision ou tout replay. Aucune approbation de
révision n'a été enregistrée et le pointeur de production est inchangé.

### Revue du refus SEC complet (`DATA-064`)

L'export cumulatif strict s'est terminé le 28 novembre à 21 h 23 CET, après
17 499,44 secondes. Il a conservé un dossier de diagnostic
`._staging_sec_output_package_20261128_173601_907944` et s'est arrêté avant la
composition. Le témoin est `outputs/data_refresh_replay_20261031/sec_candidate`.
La comparaison porte sur les périodes comptables arrêtées au 20 novembre 2024.
Les cinq schémas des tables comparées sont identiques.

| Table | Clés ajoutées | Clés retirées | Clés communes modifiées |
| --- | ---: | ---: | ---: |
| Résultat | 453 | 422 | 276 |
| Bilan | 31 | 0 | 1 733 |
| Flux de trésorerie | 30 | 0 | 0 |
| Nombre d'actions | 39 | 0 | 1 718 |
| Résultats publiés | 60 | 37 | 205 |

Les 422 clés retirées du résultat ont une clé de remplacement au même ticker
et à la même période, avec une date de dépôt différente. Les valeurs modifiées
sur clé commune touchent le chiffre d'affaires (197) et le résultat net (164).
Le bilan modifie uniquement `commonStockSharesOutstanding` et la table des
actions modifie `shares` et `sharesMln` ensemble. Les 30 ajouts en flux de
trésorerie et les 31 ajouts au bilan appartiennent à OKTA. En résultats
publiés, 35 paires ajout/retrait changent la période à date d'annonce identique.
Les modifications sur clé commune concernent l'EPS (194) et le marqueur de
session (106). Les deux colonnes peuvent changer sur la même ligne.

Le rapprochement indépendant des dix Parquet reproduit tous les compteurs du
contrôle. Sous `outputs/data_refresh_replay_20261123/historical_revision_review_20261129/`,
`exact_key_diffs/review_summary.json` lie les dix entrées, les manifestes, le
programme et quinze Parquet d'écarts par SHA-256. Son SHA-256 est
`5526255819dbe3911dd163d5fea1c901e9726be7f32c800a3f1d4985d4803e68`.
Le contrôle SEC d'origine porte le SHA-256
`9b30e07d4e6f095db25a0dde0386004679bc66af33eb5e9eef72ac2b304fa0b2`.
Les Parquet distinguent les clés et valeurs observées. L'attribution complète
aux faits SEC et aux transformations reste une condition de la reprise.

Les lectures des deux millésimes RAW ont aussi isolé trois cas.

- Pour AAPL, le même dépôt du 25 avril 2012 contient 935 062 000 actions en
  circulation au 31 mars (`outstanding_shares`) et 944 893 000 en moyenne
  diluée (`weighted_average_diluted_shares`). Les deux faits sont conservés
  dans les deux millésimes. L'export de novembre place la moyenne diluée
  dans les colonnes Legacy prévues pour les actions en circulation.
- Pour AAP, le trimestre clos le 8 octobre 2011 et déposé le 16 novembre
  est présent dans les deux RAW. La projection civile regroupe ce trimestre
  et la ligne du 31 décembre sous la même date Legacy. L'export courant
  reproduit cette collision avec le RAW d'octobre seul.
- Pour APTV, le RAW conserve dans les deux millésimes le conflit entre la
  période 2016 du calendrier et un comparatif EPS 2015 du même dépôt. La
  ligne d'octobre associe 0,68 à 2016. Le dépôt donne 1,03 pour le quatrième
  trimestre 2016 et 0,68 pour celui de 2015.
  [Table des résultats trimestriels SEC](https://www.sec.gov/Archives/edgar/data/1521332/000152133217000013/R57.htm)

### Attribution des écarts d’EPS (`DATA-067`)

Sur les 35 périodes déplacées à titre et `reportDate` identiques, la lignée
d’octobre contenait déjà les deux périodes et l’EPS exact choisi par le
staging. L’export départage ces lignes par leur ordre après un tri sur
`(ticker, reportDate)`. À l’identique en mémoire, il reproduit les dates
publiées en octobre. Inverser seulement l’ordre d’entrée change 14 dates.
La sonde établit cette dépendance à l’ordre. Les 194 écarts d’EPS et 106 de
session sur clé commune demandent un rapprochement propre.

Pour APTV, le 10-K du 6 février 2017, accession `0001521332-17-000013`,
donne **1,03 USD** pour le T4 2016 et **0,68 USD** pour le T4 2015. Dans
Companyfacts, le contexte 2016 dure 91 jours, porte `fp=FY` et n’a pas de
`frame`. L’extracteur l’écarte, tandis que le comparatif `CY2015Q4` entre
dans le RAW. Le vrai 1,03 entre dans les deux RAW avec le dépôt du 5 février
2018, qui porte `CY2016Q4`. L’alignement par libellés fiscaux réaffecte le
comparatif 0,68 au T4 2016. Le staging choisit pour le même jour de dépôt
une autre ligne, l’EPS 2015 dérivé de 0,681721. Le 8-K du 2 février 2017
confirme que la valeur 2016 était déjà publique avant le 10-K.
[10-K SEC](https://www.sec.gov/Archives/edgar/data/1521332/000152133217000013/R57.htm) ·
[8-K SEC](https://www.sec.gov/Archives/edgar/data/1521332/000152133217000008/dlph2016ex991.htm)

Avant filtre d’identité et sans EPS dérivé, 38 752 calendriers du RAW ont un
EPS à période exacte. Parmi eux, 31 468 partagent aussi sa date de dépôt.
Les 7 284 autres demandent une preuve de rattachement. La cible SEC-only
doit conserver la période et la disponibilité de la valeur d’après le
contexte et l’accession. Un EPS dérivé doit utiliser deux composantes de la
même période et la plus tardive de leurs disponibilités. Avant composition ou
replay, il faut récupérer les contextes et accessions manquants, corriger le
rapprochement et départager les conflits d’export par preuve. À défaut de
preuve, le calendrier APTV de février 2017 laisse l’EPS absent.
[Contrat des dates et de la disponibilité](../standards/data.md#6-colonnes-temporelles)

Le reçu `earnings_attribution_receipt.json` sous
`outputs/data_refresh_replay_20261123/historical_revision_review_20261129/`
lie les entrées et les mesures par hash. Son SHA-256 est
`0c18177ab247b06f21751bf89fac16360d5192dcead175fc08a0d2d5acff994a`.
La sonde a lu les archives et projeté le seul tableau d’EPS en mémoire.

### Séparation des mesures d'actions (`DATA-065`)

La projection Legacy du package strict utilise désormais uniquement
`outstanding_shares` pour `US_share` et le nombre d'actions du bilan. Une
mesure manquante reste absente. L'EPS dérivé conserve l'accès à la moyenne
diluée. Les lecteurs hybrides gardent leur convention historique.

Sur le RAW d'octobre testé avec la règle corrigée, AAPL au 31 mars 2012
exporte 935 062 000 actions en circulation. ABBV au 30 juin 2013 exporte
1 585 428 724, contre 1 609 000 000 diluées dans l'artefact d'octobre.
Les 15 nouvelles lignes MCK du 31 mars 2010 à 2024 correspondent toutes
à des faits `outstanding_shares` déjà présents dans les deux RAW. Elles
doivent être rapprochées comme changements d'export. Le cas MCK et le
contrôle de disponibilité du nombre d'actions au jour du bilan restent
à couvrir avant qualification point-in-time (`DATA-072`).

Sur le RAW cumulatif de novembre, le bilan et la table d'actions corrigés
donnent respectivement 935 062 000 pour AAPL, 1 585 428 724 pour ABBV et
271 391 624 pour MCK au 31 mars 2010. Le reçu
`recovery_20261125_cutoff20_preserved_sec_versions/data065_share_measure_probe.json`
lie les RAW, les sorties locales, le code et le runtime par SHA-256
`563de2649c4a3ffcb41f87cd6778d335b8df44f903d37c69ec7a2e3a37c1e906`.
Ce contrôle borné ne valide pas un nouvel export complet.

### Lignée du compte de résultat (`DATA-066`)

Le chiffre d'affaires et le résultat net associaient la ligne de lignée au
fait consolidé par le trimestre fiscal dérivé de chaque côté. La première
ligne après jointure pouvait alors représenter une autre source. La lignée
est désormais associée au même fait SEC, avec sa date économique, son dépôt,
son accession et sa valeur. Le trimestre provient du fait sélectionné.
Une lignée manquante empêche la validation.

Sur AAP et MCK avec les deux RAW scellés, les faits consolidés restent
identiques. Sur octobre, la correction rétablit les lignées de 70 chiffres
d'affaires et 70 résultats nets MCK. La projection Legacy bornée passe de
139 à 140 lignes, avec six clés de dépôt remplacées et une clé ajoutée. Sur
novembre, les 143 clés de la projection bornée coïncident. Les tests
rejouent la permutation des lignes et le conflit de libellés fiscaux.
La collision entre deux trimestres économiques dans la projection civile
d'AAP reste suivie par `DATA-069`.

### Lignées conservées quand l'export est refusé (`DATA-068`)

Le chemin strict retient les deux Parquet de lignée des fondamentaux et
des EPS dans le dossier de staging en cas de révision historique non
approuvée. Son `candidate_manifest.json` enregistre leurs chemins, tailles
et SHA-256. Ces fichiers rendent les candidats rejetés auditables.

Le même essai borné sur OKTA produit une lignée de 455 lignes de
fondamentaux et 32 d'EPS, vérifiées contre le manifeste. L'essai sort en
échec avec quatre tables bloquantes après la correction des actions. Il
ne crée ni package cible ni snapshot d'historique. Le reçu de vérification
`historical_revision_review_20261129/okta_rejection_retains_lineage/rejected_lineage_validation.json`
porte le SHA-256 `c1cf84ba376528e654860a5247d421fb295de1a8cb6e787e57d28664830ff917`.

### Lignée des actions en circulation (`DATA-073`)

Sur MCK, le rapprochement de l'ancien export utilisait le trimestre calculé
séparément pour le fait consolidé et pour sa lignée. Il perdait ainsi le
fait du 31 mars 2010. Le rapprochement utilise maintenant le même fait
SEC, avec ses dates, sa source et sa valeur. Le trimestre de la lignée
reprend celui du fait sélectionné.

Sur le RAW d'octobre et au cutoff du 20 novembre 2024, les 62 faits MCK
consolidés coïncident avant et après. Les lignes de lignée et d'export
passent chacune de 0 à 62. Le 31 mars 2010 conserve 271 391 624 actions
déposées le 4 mai 2010. Le reçu
`recovery_20261125_cutoff20_preserved_sec_versions/data073_mck_lineage_probe.json`
porte le SHA-256 `4008f9975100a27b4172d367be17adbad5ec83fe987db753e63bd5ec4bc67eb8`.
La règle d'inférence fiscale reste à vérifier. Les RAW contiennent aussi
des comparatifs trimestriels dans des 10-K. Le type de formulaire seul
ne suffit donc pas à désigner la fin d'année fiscale.

### Rattachement temporel de l'EPS SEC (`DATA-070`)

L'export strict reprend la vraie période et le jour du dépôt de l'EPS. Il
conserve le calendrier SEC avec un EPS nul si la valeur y est non prouvée.
Un EPS dérivé exige la même période pour les deux faits et bénéficie
seulement de leur disponibilité commune au dernier dépôt. L'export garde
deux périodes économiques distinctes lorsqu'elles sont déposées le même jour.

Sur le RAW cumulatif de novembre avant filtres d'identité et sans EPS
dérivés, la sonde compte 65 323 événements, dont 39 978 ont un EPS initial.
31 468 valeurs coïncident avec le jour du calendrier et 8 510 restent
sur le jour de leur propre dépôt. 3 408 couples titre et jour ont plusieurs
périodes avec une valeur. Sur APTV, au 6 février 2017, le calendrier du
T4 2016 garde son EPS nul avec le RAW historique. Le comparatif 0,68
reste au T4 2015, et 1,03 reste au T4 2016 au dépôt RAW du 5 février 2018.
La récupération du bon contexte 2017 relève de `DATA-071`.

### Périodes économiques du compte de résultat (`DATA-069`)

Le compte de résultat SEC strict exporte une ligne par titre et date
économique, avec le dernier dépôt des champs émis. Il ne prête pas de
date à un fait non daté et ne combine pas des périodes distinctes.
Sur les RAW vérifiés d'octobre pour AAP et MCK, on obtient 152 lignes
à date réelle contre 139 lignes civiles dans l'archive et aucune date
de dépôt antérieure à la période. Retirer le Q4 AAP clos le 31 décembre
2011 laisse identiques les 23 lignes connues au 30 novembre 2011.
Le Q3 AAP clos le 8 octobre 2011 devient disponible le 16 novembre 2011.

Le lecteur fondamental historique tronque les fins de période au
trimestre civil et sélectionne encore avant d'appliquer le cutoff.
Sur la même sonde AAP, l'ajout du Q4 y fait disparaître le Q3 au cutoff
antérieur. Le résultat de l'export borne donc le correctif. La lecture
à la date de décision reste ouverte sous `DATA-056`.

### Disponibilité du nombre d'actions au bilan (`DATA-072`)

Le bilan strict ne reçoit la quantité d'actions que si la période native
coïncide et si le dépôt de cette quantité existe à la date du bilan.
Sur la lignée d'octobre, AAPL conserve 935 062 000, au même dépôt du
25 avril 2012. Pour AMP, la quantité du 12 mars 2026 ne rejoint plus le
bilan du 19 février. Pour DASH, celle du 6 mai 2026 ne rejoint plus le
bilan du 18 février. Les quantités restent dans leur lignée et toutes
les autres colonnes du bilan de cette sonde coïncident.

Le reçu `recovery_20261125_cutoff20_preserved_sec_versions/data072_share_availability_probe.json`
porte le SHA-256 `60d14586f2534ae6fe7077e35ccb622f25d17c2a8c00aa6230c4782f80f85060`.
Le contrat concerne la vue de compatibilité. Une série à disponibilité
propre reste à brancher pour suivre aussi les quantités tardives.

### Contexte trimestriel du dépôt annuel (`DATA-071`)

L'acquisition complète fournit le calendrier SEC déjà acquis à
l'extracteur Companyfacts. Un EPS de durée trimestrielle marqué `FY` dans
un formulaire annuel est reconnu comme Q4 lorsque l'accession, le jour du
dépôt et la fin de période concordent avec SEC Submissions. Une accession
ambiguë ne fournit pas cette preuve. Le RAW conserve l'accession lue.

Pour APTV, Companyfacts et le calendrier RAW permettent de retrouver
1,03 pour la période au 31 décembre 2016, avec le dépôt du 6 février 2017
`0001521332-17-000013`. Sans cette preuve, l'extracteur trouvait la même
valeur dans un dépôt du 5 février 2018. Le reçu
`sec_timing_review_20261129/data071_aptv_recovery.json` porte le SHA-256
`d87d7e34e9c7f76b30a21fdcd7ed5bf0e7fd02ed9165b3534c2a7dcc6c133f88`.
[Companyfacts SEC](https://data.sec.gov/api/xbrl/companyfacts/CIK0001521332.json)

La commande normale d'export strict, sur le RAW isolé APTV avec ce seul
fait de récupération, écrit 1,03 au bon dépôt avec la même accession en
lignée. Le contrôle historique refuse le bilan, les actions et les EPS
du cas isolé. Le dossier final de sortie n'est pas créé. Le reçu
`sec_timing_review_20261129/aptv_strict_cli/strict_replay_receipt.json`
porte le SHA-256 `e9a135bdca7a53ca0441bb743ed3b9d87d4ed6936ed7fe750a95fa9782b15b75`.
Le candidat de tout l'univers reste à qualifier.
