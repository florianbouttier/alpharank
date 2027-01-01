# Journal d’activité d’AlphaRank

Retrouver une réalisation par son `TASK-ID`. Les [priorités ouvertes](../ROADMAP.md)
et les [règles Git](standards/git.md) indiquent comment reprendre le travail.
Chaque clôture ajoute en tête une ligne datée avec un lien vers sa preuve.
Une tâche technique terminée ne vaut pas promotion d’une stratégie.

Pour retrouver le commit et ses validations, remplacer `DOC-025` dans cette commande.

```bash
git log -1 --fixed-strings --grep='Roadmap-Task: DOC-025' --format=fuller
```

Le journal reprend le tableau principal de l’ancienne roadmap. Pour les lots
suivis uniquement dans les anciennes sections détaillées, consulter la
[recherche par sujet Git](architecture/evolution.md#retrouver-un-ancien-changement).

Les lignes importées jusqu’à `GIT-007` renvoient directement aux commits,
identifiés par leur sujet. Certains précèdent la convention du champ final.
L’[ancienne roadmap](archive/roadmap_20261227.md) conserve les critères et les
preuves détaillées avant la séparation. Le [registre méthodologique](../METHODOLOGY_AUDIT_ROADMAP.md)
conserve les audits et incidents historiques.

## Tâches terminées

| N° | TASK-ID | Travail | Date et preuve | Statut |
| ---: | --- | --- | --- | --- |
| 215 | `REPORT-038` | compléter le bilan des pertes face au SPY dans le moteur et le rapport | 2027-01-01 · [Bilan et vérifications](performance_reporting_standard.md#bilan-des-pertes-face-au-spy) | fait |
| 218 | `GOV-006` | figer l’environnement et le profil de calibration Legacy | 2027-01-01 · [Verrous de production et confrontation aux propositions archivées](legacy_boosting_methodology.md#reproduire-la-calibration-legacy) | fait |
| 217 | `DATA-077` | identifier les cours en retard avant l’écriture des tables nettoyées | 2027-01-01 · [Contrôle des 503 membres, sources et blocages](open_source_ingestion_architecture.md#diagnostic-des-membres-en-retard) | fait |
| 216 | `OPS-001` | contrôler l’espace disque avant l’acquisition et l’écriture des tables | 2027-01-01 · [Budget, mesure en lecture seule et refus préventif](open_source_ingestion_architecture.md#capacité-avant-ingestion) | fait |
| 214 | `DOC-033` | fixer l’objectif de surperformer le SPY après frais et juger le risque par les pertes et les corrélations | 2027-01-01 · [Critères de décision](research_governance.md#objectif-économique) et [mesures absolues et relatives](common_portfolio_backtest_engine.md#risque-de-perte-face-au-spy). Documentation et liens validés, 48 tests réussis. Aucun calcul ni portefeuille modifié. | fait |
| 212 | `RECO-001` | protéger le journal des recommandations et y consigner la cible anticipée du 28 décembre avec ses 15 poids vérifiés | 2026-12-31 · [Première fiche, sources et limites](research/recommendations.md#reco-001) | fait |
| 213 | `CODE-027` | recenser les producteurs du portail de recommandations, ses lecteurs et ses 20 tests manquants dans les inventaires | 2026-12-31 · [Carte et inventaires du portail](architecture/repository_map.md#retrouver-la-cible-affichée-sur-le-site) | fait |
| 211 | `REPORT-037` | publier l’accueil AlphaRank avec cible, historique et bibliothèque du backtest | 2026-12-28 · [Accueil et pièces vérifiées](research/data_refresh_replay_20261226.md#accueil-alpharank-du-28-décembre-2026) | fait |
| 210 | `REPORT-036` | expliquer la sélection avant achat, les comptes et les expositions indirectes | 2026-12-28 · [Vue, sources et contrôles](research/data_refresh_replay_20261226.md#lecture-avant-achat-du-28-décembre-2026) | fait |
| 209 | `REPLAY-024` | recalculer la cible mixte au 24 décembre traité comme fin de mois | 2026-12-28 · [Sélections et contrôles](research/data_refresh_replay_20261226.md#clôture-anticipée-du-24-décembre-2026) | fait |
| 207 | `DOC-031` | organiser la prise en main en quinze minutes | 2026-12-27 · [Parcours de reprise](../README.md#reprendre-le-projet-en-15-minutes) | fait |
| 208 | `DOC-032` | préciser les prérequis de reprise de trois tâches ouvertes | 2026-12-27 · [Calendrier de novembre](research/data_refresh_replay_20261123.md) et [protocole](research/sector_champion_full_backtest_20261109.md#test-unique-et-scellement) | fait |
| 206 | `DOC-030` | aligner les contrats du rapport et du moteur de portefeuille | 2026-12-27 · [Moteur](common_portfolio_backtest_engine.md) et [rapport](performance_reporting_standard.md) | fait |
| 205 | `DOC-029` | aligner la procédure mensuelle sur la résolution de la source officielle | 2026-12-27 · [Commande mensuelle](monthly_portfolio_runbook.md#official-monthly-command) | fait |
| 204 | `DOC-028` | guider la reprise sur un clone ou un poste configuré | 2026-12-27 · [Procédure de reprise](runbooks/reprise.md) | fait |
| 203 | `DOC-027` | expliquer les décisions structurantes | 2026-12-27 · [Décisions d’architecture](architecture/decisions.md) | fait |
| 202 | `DOC-026` | retracer les grandes étapes techniques | 2026-12-27 · [Évolution technique](architecture/evolution.md) | fait |
| 201 | `DOC-025` | séparer les priorités ouvertes du journal d’activité | 2026-12-27 · [Priorités](../ROADMAP.md) et [archive](archive/roadmap_20261227.md) | fait |
| 200 | `GIT-007` | adapter le contrôle Git au journal des tâches terminées | [2026-12-27 · `75f4638`](https://github.com/florianbouttier/alpharank/commit/75f4638898e312b4565e2949ca75dd5ded195af6) | fait |
| 199 | `GIT-006` | vérifier la publication avant le compte rendu | [2026-12-27 · `63e1421`](https://github.com/florianbouttier/alpharank/commit/63e1421383df3c73d75b8536e906855a4a4bdce4) | fait |
| 198 | `GIT-005` | contrôler chaque commit transmis à GitHub | [2026-12-27 · `f4e14de`](https://github.com/florianbouttier/alpharank/commit/f4e14de93661e74d9d163ab75750a6df1f481ebf) | fait |
| 197 | `GIT-004` | bloquer localement un commit sans tâche unique | [2026-12-27 · `5bd7e5c`](https://github.com/florianbouttier/alpharank/commit/5bd7e5c4d8571871403578502f4cf45ccaeac60d) | fait |
| 196 | `GIT-003` | formaliser la publication de chaque demande de réalisation | [2026-12-27 · `3d92939`](https://github.com/florianbouttier/alpharank/commit/3d9293941f6962845d11a1f64732d9c289f30754) | fait |
| 179 | `REPORT-035` | rendre le rapport complet autonome et montrer toutes les stratégies par défaut | [2026-12-27 · `f2aedde`](https://github.com/florianbouttier/alpharank/commit/f2aedde982d16a51fce7a5519bff9ed01c473a83) | fait |
| 195 | `CODE-026` | exposer le plafond individuel du comparatif à l’appel | [2026-12-27 · `06743f0`](https://github.com/florianbouttier/alpharank/commit/06743f0fe79e623d427cf6c8cdc74892478c7d73) | fait |
| 194 | `CODE-025` | synchroniser les inventaires après réorganisation | [2026-12-27 · `5dd73de`](https://github.com/florianbouttier/alpharank/commit/5dd73de28ed5ac1634c26858f0940351151f1219) | fait |
| 193 | `REPLAY-023` | évaluer séparément les pénalités de diversification | [2026-12-27 · `ad621d1`](https://github.com/florianbouttier/alpharank/commit/ad621d14ad962a8d0ab508637c37657192871121) | fait |
| 192 | `METH-033` | pondérer la sélection en limitant les risques de concentration | [2026-12-27 · `ae00f14`](https://github.com/florianbouttier/alpharank/commit/ae00f14b3f2193bfe542ce20a279837b76b2ba63) | fait |
| 191 | `METH-032` | mesurer la redondance des écarts au SPY | [2026-12-27 · `6dd246e`](https://github.com/florianbouttier/alpharank/commit/6dd246e1b4c5b44a06057dc98020b3974942e759) | fait |
| 190 | `METH-031` | pénaliser les paires fortement corrélées | [2026-12-27 · `b7be12e`](https://github.com/florianbouttier/alpharank/commit/b7be12ea845224f534e76324803eca5658ad0168) | fait |
| 189 | `METH-030` | mesurer et pénaliser la concentration par titre | [2026-12-27 · `0d4318a`](https://github.com/florianbouttier/alpharank/commit/0d4318a1e2ce559329eb1f7bc281570f121ca36e) | fait |
| 188 | `METH-028` | paramétrer les sources et leurs poids | [2026-12-27 · `b26732a`](https://github.com/florianbouttier/alpharank/commit/b26732a1d9e55cbd30ffa8b40a1a7ad967009ee5) | fait |
| 187 | `METH-027` | rendre interchangeables les règles de pondération | [2026-12-27 · `f84eab0`](https://github.com/florianbouttier/alpharank/commit/f84eab04aa991e14b9bb42daf7e5eb50966ef89c) | fait |
| 186 | `METH-029` | partager les corrélations brutes et actives | [2026-12-27 · `3e46adc`](https://github.com/florianbouttier/alpharank/commit/3e46adc2cce8019fe81f5e29e74948b56c580141) | fait |
| 185 | `CODE-024` | regrouper les compositions de poches | [2026-12-27 · `1de718d`](https://github.com/florianbouttier/alpharank/commit/1de718da4ecf43c60526a2568d888969b80cd272) | fait |
| 184 | `DOC-024` | cartographier les dépendances du moteur | [2026-12-27 · `e8970fc`](https://github.com/florianbouttier/alpharank/commit/e8970fc378df2e685173d49d0a94c3729cbf4f27) | fait |
| 183 | `CODE-023` | sécuriser les corrélations des poches | [2026-12-27 · `ecbcdbb`](https://github.com/florianbouttier/alpharank/commit/ecbcdbbf130d1ad74082dc50ee052ee184f003c5) | fait |
| 182 | `REPLAY-022` | mesurer l’effet de la pondération sur la sélection Legacy et Boosting | [2026-12-27 · `b3c8af8`](https://github.com/florianbouttier/alpharank/commit/b3c8af8855175d45f1e8b77c845911c83372382e) | fait |
| 181 | `METH-026` | optimiser la sélection de plusieurs stratégies au niveau des titres | [2026-12-27 · `8f4036f`](https://github.com/florianbouttier/alpharank/commit/8f4036f9d9bf46b60b4cf3721f6e411982ab6e82) | fait |
| 180 | `REPLAY-021` | reconstituer le portefeuille 2026 à la clôture du 24 décembre | [2026-12-26 · `87e40a0`](https://github.com/florianbouttier/alpharank/commit/87e40a0de4159ea04402593f3f1b0138c2d74d17) | fait |
| 178 | `REPLAY-020` | rejouer les stratégies classiques jusqu’à novembre et préparer l’entrée du 7 décembre | [2026-12-06 · `3bf71ae`](https://github.com/florianbouttier/alpharank/commit/3bf71ae1963a7774e86ec01f6b684ca667c114e7) | fait |
| 177 | `DATA-076` | sceller les données du rejeu de décembre et les cours du 4 décembre | [2026-12-06 · `dc40991`](https://github.com/florianbouttier/alpharank/commit/dc4099106e8e6ad51619f555d84b319c4ef0b201) | fait |
| 176 | `METH-025` | rejouer les ordres prix seul avec le cash résiduel et des sorties documentées | [2026-12-05 · `df68b8d`](https://github.com/florianbouttier/alpharank/commit/df68b8d881a0ba622649776b0eca42c512973f3f) | fait |
| 175 | `METH-024` | isoler les signaux prix des modèles de séquence | [2026-12-03 · `bbdd5fe`](https://github.com/florianbouttier/alpharank/commit/bbdd5fe82545d61d147debb5b94ed77cde87d9ac) | fait |
| 172 | `DATA-074` | qualifier la rentabilité brute connue à la décision depuis les dépôts SEC scellés | [2026-12-03 · `9707b03`](https://github.com/florianbouttier/alpharank/commit/9707b03b15081040b437e700ee19580941e93a0f) | fait |
| 171 | `METH-022` | comparer Ridge, CNN et LSTM sur des séquences de marché | [2026-12-03 · `f1f840e`](https://github.com/florianbouttier/alpharank/commit/f1f840eb7f9be899bc5dd552e2c500a4db2b98f0) | fait |
| 170 | `METH-021` | isoler l'effet du classement Boosting à allocation Legacy constante | [2026-12-01 · `0ac67ac`](https://github.com/florianbouttier/alpharank/commit/0ac67aceed2078d984529acca1ec9b6a474f9350) | fait |
| 169 | `QUAL-023` | réconcilier les inventaires après les correctifs de disponibilité SEC | [2026-11-29 · `3689830`](https://github.com/florianbouttier/alpharank/commit/3689830375a15a890d08d8365481fc37406a5679) | fait |
| 165 | `DATA-071` | récupérer l'EPS trimestriel du contexte courant du 10-K | [2026-11-29 · `99524ac`](https://github.com/florianbouttier/alpharank/commit/99524ac2346087f0f1c4e65922cb39982b74aab7) | fait |
| 166 | `DATA-072` | rapprocher la disponibilité des actions en circulation et du bilan Legacy | [2026-11-29 · `f5e8b7d`](https://github.com/florianbouttier/alpharank/commit/f5e8b7d8e85fd5e4b632e5090cb1eefc6f3aba36) | fait |
| 163 | `DATA-069` | préserver le grain économique du compte de résultat exporté vers Legacy | [2026-11-29 · `ceffa33`](https://github.com/florianbouttier/alpharank/commit/ceffa33ca021e6161e1139b33341942a947fcb09) | fait |
| 164 | `DATA-070` | prouver la période et la disponibilité de l'EPS SEC au calendrier | [2026-11-29 · `b1cc169`](https://github.com/florianbouttier/alpharank/commit/b1cc16994bb615e0b2abec6560b4ca3016d3a569) | fait |
| 168 | `QUAL-022` | mettre à jour la collecte et le catalogue après les régressions SEC | [2026-11-29 · `3c6a68f`](https://github.com/florianbouttier/alpharank/commit/3c6a68f3e3a6e9c667a549c208378de70fe1f1f8) | fait |
| 167 | `DATA-073` | rapprocher la lignée des actions en circulation et la sélection fiscale | [2026-11-29 · `ad6aa55`](https://github.com/florianbouttier/alpharank/commit/ad6aa55cf21efbfd9f89c61544f1ec665dae06ea) | fait |
| 162 | `DATA-068` | conserver les lignées SEC du candidat lorsque la revue bloque l'export | [2026-11-29 · `ed6615f`](https://github.com/florianbouttier/alpharank/commit/ed6615f2a406e61e1b33b83ba52e98f63fce74d8) | fait |
| 160 | `DATA-066` | lier la lignée SEC du résultat au fait trimestriel sélectionné | [2026-11-29 · `1b1afcf`](https://github.com/florianbouttier/alpharank/commit/1b1afcf361f8f84d469fac51ab5999a2c530255a) | fait |
| 159 | `DATA-065` | préserver la mesure SEC des actions en circulation dans l'export strict | [2026-11-29 · `ae31fc9`](https://github.com/florianbouttier/alpharank/commit/ae31fc99cdd637a531621d7afd35d33bc4423aeb) | fait |
| 161 | `DATA-067` | attribuer les écarts EPS entre extraction, alignement et export | [2026-11-29 · `34b0df3`](https://github.com/florianbouttier/alpharank/commit/34b0df305d3c626c4ba3161349a6d31af3787afe) | fait |
| 158 | `DATA-064` | rapprocher les écarts historiques de l'export SEC cumulatif de novembre | [2026-11-29 · `d5b684c`](https://github.com/florianbouttier/alpharank/commit/d5b684c9b6e90be34f5fe59ced43ba51b3e0e24f) | fait |
| 157 | `DATA-063` | évaluer les sources d'ouverture ECA du 1er mars 2019 | [2026-11-28 · `6870305`](https://github.com/florianbouttier/alpharank/commit/6870305d2e365b8143c42d3dfedf387db139f7f6) | fait |
| 126 | `QUAL-018` | remettre les inventaires d'architecture au niveau du code | [2026-11-28 · `0efdca5`](https://github.com/florianbouttier/alpharank/commit/0efdca53560ebfe62cabb7e9681b287aa6f3f909) | fait |
| 150 | `METH-019` | conserver les actions successeures et le cash après une sortie terminale | [2026-11-28 · `d47d3f5`](https://github.com/florianbouttier/alpharank/commit/d47d3f50a08d82f1122ef33e3c754cc6c1647936) | fait |
| 156 | `DATA-062` | rapprocher les séances WBD dans les vintages bruts d'octobre | [2026-11-28 · `c7b28de`](https://github.com/florianbouttier/alpharank/commit/c7b28de7162040c06ac0f4bd2c45183bec7f7655) | fait |
| 155 | `DATA-061` | isoler la cause OKTA de refus fondamental après conservation SEC | [2026-11-28 · `7f9442f`](https://github.com/florianbouttier/alpharank/commit/7f9442f40011486f2c7aff62d021b3d27164027f) | fait |
| 154 | `DATA-060` | mesurer les membres-mois sans cours sur la fenêtre comparable | [2026-11-28 · `740e012`](https://github.com/florianbouttier/alpharank/commit/740e01220a96efd7e9d9cdf27a063b3d3f0f6265) | fait |
| 153 | `REPLAY-019` | nommer la gate réelle dans l'audit des acquisitions rejetées | [2026-11-28 · `18358a6`](https://github.com/florianbouttier/alpharank/commit/18358a636028ab0ec0a15464ec47cafa72d79054) | fait |
| 147 | `DATA-057` | raccorder le parent SEC cumulatif à l'ingestion nocturne | [2026-11-28 · `d2ff6f8`](https://github.com/florianbouttier/alpharank/commit/d2ff6f82ba6a2441ead2caf7a2f8e7d869b92d43) | fait |
| 152 | `DATA-059` | sceller la preuve de reprise et de contrôle des prix de novembre | [2026-11-28 · `2f9e944`](https://github.com/florianbouttier/alpharank/commit/2f9e9443370a02f60148ea72773ef53adc2218ff) | fait |
| 143 | `METH-018` | préenregistrer la confirmation prospective et ses critères | [2026-11-28 · `d057990`](https://github.com/florianbouttier/alpharank/commit/d05799036310bea47129cbca4a1d6ed03e5ac96f) | fait |
| 141 | `METH-016` | ajouter la règle de largeur et de tampon de rotation | [2026-11-28 · `ebafa2a`](https://github.com/florianbouttier/alpharank/commit/ebafa2adc8f66586f6b1443a3999c78735acda48) | fait |
| 140 | `METH-015` | construire une référence momentum 12–1 du même univers | [2026-11-28 · `a3732e9`](https://github.com/florianbouttier/alpharank/commit/a3732e9ae993315d946b68b438769a6b02b18d5d) | fait |
| 149 | `DATA-058` | sourcer les ouvertures de sortie bloquées du replay v2 | [2026-11-28 · `6cb5f66`](https://github.com/florianbouttier/alpharank/commit/6cb5f66585597a536a3ceb7944a10cca0520d078) | fait |
| 148 | `QUAL-021` | vérifier le type de la borne du calendrier à l'ouverture | [2026-11-28 · `41d17c0`](https://github.com/florianbouttier/alpharank/commit/41d17c0112ee9144cbfddc08a90f2b744ae2c0aa) | fait |
| 45 | `METH-008` | construire une poche Boosting excluant causalement les titres Legacy | [2026-11-28 · `342974f`](https://github.com/florianbouttier/alpharank/commit/342974fd94341c65d73c0b2ba45902589c1ccdca) | fait |
| 137 | `METH-014` | brancher les secteurs causaux dans un profil Legacy candidat | [2026-11-28 · `c46c127`](https://github.com/florianbouttier/alpharank/commit/c46c12733bad7ac52e2ba622fb735d905d8390ff) | fait |
| 128 | `QUAL-020` | résorber les dépassements du contrôle de taille | [2026-11-28 · `a59c265`](https://github.com/florianbouttier/alpharank/commit/a59c265e1e6309abbde6ffe8b86d246a560d664d) | fait |
| 131 | `DATA-052` | sécuriser la reprise cumulative du RAW SEC | [2026-11-28 · `e13c2f2`](https://github.com/florianbouttier/alpharank/commit/e13c2f2c4dfde9fad6169fac4d067dbdc69468ad) | fait |
| 136 | `METH-013` | simuler la détention entre deux ouvertures de rééquilibrage | [2026-11-28 · `857d8eb`](https://github.com/florianbouttier/alpharank/commit/857d8eb638f5eecbbc1753881fd492e79bb4488b) | fait |
| 134 | `DATA-055` | protéger le Boosting générique des fondamentaux sans historique de connaissance | [2026-11-28 · `52b57ea`](https://github.com/florianbouttier/alpharank/commit/52b57eaa91c5cba3f076c46e658cb2548e8da86b) | fait |
| 145 | `REPORT-034` | afficher explicitement l'origine et la fraîcheur du résultat | [2026-11-28 · `225e442`](https://github.com/florianbouttier/alpharank/commit/225e4422e8f29d4bcc595f2bd310f74979e0adeb) | fait |
| 130 | `CODE-022` | séparer les titres scorables des cibles de test mûres | [2026-11-28 · `52ff726`](https://github.com/florianbouttier/alpharank/commit/52ff726f74071d941705ed93337a53ae3d159c31) | fait |
| 135 | `METH-012` | figer les ordres avant de consulter les cours d'ouverture | [2026-11-28 · `5a67810`](https://github.com/florianbouttier/alpharank/commit/5a6781039b4c1583ad8c5ae454f9fe88621f5e2b) | fait |
| 138 | `REPLAY-016` | exiger la preuve inter-vintages au basculement du snapshot | [2026-11-28 · `44d81c7`](https://github.com/florianbouttier/alpharank/commit/44d81c77e5b385f69a2b7760d730d51f2fb1efda) | fait |
| 129 | `CODE-021` | rendre le backtest Boosting générique chronologique par défaut | [2026-11-28 · `2d91703`](https://github.com/florianbouttier/alpharank/commit/2d91703c17da0b7d89651cd8afdc29e04401a466) | fait |
| 127 | `QUAL-019` | corriger le typage strict du registre terminal | [2026-11-28 · `9fe76a1`](https://github.com/florianbouttier/alpharank/commit/9fe76a1ebc7fe2574ffbdc39aab8e4ed9c62e917) | fait |
| 125 | `QUAL-017` | borner la collecte pytest aux tests maintenus | [2026-11-28 · `043d284`](https://github.com/florianbouttier/alpharank/commit/043d284b47dd2f86c0fc8380da4f9f87bba9fa7b) | fait |
| 124 | `DOC-023` | tracer les remédiations de l'audit du 28 novembre | [2026-11-28 · `1e5b34e`](https://github.com/florianbouttier/alpharank/commit/1e5b34ef2ae8b38abbd30e1cfb9bf09b7d7a7b21) | fait |
| 120 | `DATA-051` | borner la mémoire de l'archive RAW avant de reprendre l'acquisition | [2026-11-24 · `8b977ac`](https://github.com/florianbouttier/alpharank/commit/8b977ac363454910ceabfa78bfb79e89a8009005) | fait |
| 119 | `DATA-049` | sourcer le changement S&P de novembre avant le refresh | [2026-11-23 · `29df5e9`](https://github.com/florianbouttier/alpharank/commit/29df5e9b31ebadf4bb883ff4676c3f27021051f9) | fait |
| 118 | `REPORT-032` | livrer le rapport complet avec replis quotidiens auditables | [2026-11-22 · `d566c94`](https://github.com/florianbouttier/alpharank/commit/d566c949309745e42d76a651a0bd16913947fae0) | fait |
| 117 | `METH-011` | calculer un scénario quotidien au dernier cours connu | [2026-11-22 · `a513c65`](https://github.com/florianbouttier/alpharank/commit/a513c65d7dde7931e9c2f1ecf6f905ddd24e7dea) | fait |
| 116 | `REPORT-031` | naviguer et comparer les versions sans sélecteur de données techniques | [2026-11-22 · `2eff1d8`](https://github.com/florianbouttier/alpharank/commit/2eff1d89cdfdeadd3934458da135704d2bf411d6) | fait |
| 115 | `REPORT-030` | capturer un catalogue explicite de versions économiques du backtest | [2026-11-22 · `7a3357d`](https://github.com/florianbouttier/alpharank/commit/7a3357dfabee12597882a90a44a56cc644fdd94a) | fait |
| 113 | `REPORT-029` | exposer le diagnostic et le repli dans le rapport complet | [2026-11-21 · `313a054`](https://github.com/florianbouttier/alpharank/commit/313a0545263740419f70a3a7a6ba4da3c95351c7) | fait |
| 112 | `REPORT-028` | expliquer les trous et fournir un repli mensuel scellé explicite | [2026-11-21 · `25ad201`](https://github.com/florianbouttier/alpharank/commit/25ad2015f60f4c8782ebd6006a65beabfd50cb21) | fait |
| 111 | `REPORT-025` | livrer et valider le rapport journalier complet sur les stratégies archivées | [2026-11-21 · `17157ad`](https://github.com/florianbouttier/alpharank/commit/17157ad753ce050efda5a7e8cf0cbcde0830548a) | fait |
| 110 | `REPORT-027` | aligner les libellés de composition sur la source active | [2026-11-21 · `2524dc8`](https://github.com/florianbouttier/alpharank/commit/2524dc808b808b9efa795813c9040658cb975765) | fait |
| 109 | `REPORT-026` | laisser indéfinie la volatilité sur une unique séance | [2026-11-21 · `90c3a9b`](https://github.com/florianbouttier/alpharank/commit/90c3a9bcbb18b154f155935fdebba136c7987e22) | fait |
| 108 | `REPORT-024` | remplacer le frontend d'analyse par React et des graphiques financiers | [2026-11-21 · `135ac74`](https://github.com/florianbouttier/alpharank/commit/135ac74f388db537708320c4c0a4e148052aed06) | fait |
| 107 | `REPORT-023` | reconstruire les valorisations journalières et les KPI à dates libres | [2026-11-21 · `b658363`](https://github.com/florianbouttier/alpharank/commit/b658363ea5cdd2612b17c9d2fe77848557dc0bad) | fait |
| 106 | `REPORT-022` | refondre le composant frontal partagé d'analyse de stratégies | [2026-11-21 · `fbddcb9`](https://github.com/florianbouttier/alpharank/commit/fbddcb91fd06e98db3cf5a356469a34e060cbf13) | fait |
| 105 | `REPORT-021` | livrer le suivi prix dans le HTML canonique complet | [2026-11-21 · `77ca1bf`](https://github.com/florianbouttier/alpharank/commit/77ca1bf42bc7c779f52b1df443c8deb0f3a8170c) | fait |
| 104 | `REPORT-020` | actualiser les prix et valoriser les paniers figés sans nouveau signal | [2026-11-21 · `e27517e`](https://github.com/florianbouttier/alpharank/commit/e27517eaa3a09c06bc077562f00587cec6cea95a) | fait |
| 103 | `REPORT-019` | réunir toutes les stratégies standard et sectorielles dans le dashboard | [2026-11-15 · `709d015`](https://github.com/florianbouttier/alpharank/commit/709d015a7f5df11966abb85d30e3eedd8794dbe8) | fait |
| 102 | `REPORT-018` | rendre le backtest sectoriel dans le dashboard de performance standard | [2026-11-15 · `72f9e89`](https://github.com/florianbouttier/alpharank/commit/72f9e897537773e82ff78d7c591e18b711829830) | fait |
| 101 | `REPLAY-014` | backtester les allocations sectorielles sur tout l'historique causal | [2026-11-09 · `e3e105b`](https://github.com/florianbouttier/alpharank/commit/e3e105b9eb0e829d828ae08a03da99bee0c24739) | fait |
| 100 | `DATA-047` | reconstruire l'historique sectoriel causal depuis les en-têtes SEC | [2026-11-09 · `4f347dc`](https://github.com/florianbouttier/alpharank/commit/4f347dcef59e9eba697b6581f41bf9985738b26a) | fait |
| 99 | `REPLAY-013` | exécuter les allocations sectorielles sur la fenêtre causale | [2026-11-09 · `92d40e3`](https://github.com/florianbouttier/alpharank/commit/92d40e3aee83d98648196c8cf87f5cdef64e5fc3) | fait |
| 98 | `METH-010` | sélectionner cinq champions sectoriels Boosting causaux | [2026-11-09 · `d055cdc`](https://github.com/florianbouttier/alpharank/commit/d055cdcf26d49cbf1e4ae8e7794578459a3ee602) | fait |
| 97 | `DATA-046` | publier un historique sectoriel point-in-time auditable | [2026-11-09 · `6cacf1c`](https://github.com/florianbouttier/alpharank/commit/6cacf1c246e1f75674b74b3aa50b252c06d7f050) | fait |
| 96 | `CODE-020` | normaliser les dates prix dans le rapport d'attribution | [2026-10-31 · `374d99b`](https://github.com/florianbouttier/alpharank/commit/374d99bce4e92334f5783cef897c6b670e90df1f) | fait |
| 95 | `DATA-045` | bloquer l'entrée impossible dans ANDV après sa dernière séance | [2026-10-31 · `c315821`](https://github.com/florianbouttier/alpharank/commit/c315821921d951240ad3ac5f2de54a557b5e4f2b) | fait |
| 94 | `CODE-019` | normaliser les dates dans le calcul partagé des rendements | [2026-10-31 · `3b17eb7`](https://github.com/florianbouttier/alpharank/commit/3b17eb7bce7f3451a44a33eaf3bd81dbaf1bd159) | fait |
| 93 | `CODE-018` | normaliser les dates aux frontières Legacy et Boosting | [2026-10-31 · `22a3d10`](https://github.com/florianbouttier/alpharank/commit/22a3d10e86bd74be50f0be8e92bc5c4a9fb4c6c0) | fait |
| 92 | `CODE-017` | restaurer le calendrier benchmark sous Polars 2 | [2026-10-31 · `6708a1a`](https://github.com/florianbouttier/alpharank/commit/6708a1a16e1c7fd4dd04f022dd894512bfde9394) | fait |
| 91 | `DATA-044` | télécharger et composer le candidat data du 31 octobre | [2026-10-31 · `f9a3ada`](https://github.com/florianbouttier/alpharank/commit/f9a3ada2438dfb3e9abda4b2ea3b6535179aaba3) | fait |
| 90 | `CODE-016` | préserver les dates natives du seed EODHD sous Polars 2 | [2026-10-31 · `62090c2`](https://github.com/florianbouttier/alpharank/commit/62090c209bfa69b313b62623ae8c7b8de2c4361b) | fait |
| 89 | `CODE-015` | rendre les trajets data et replay compatibles avec Polars 2 | [2026-10-31 · `4efc34a`](https://github.com/florianbouttier/alpharank/commit/4efc34acc282fe7a89ca04787c976e2d0b92affd) | fait |
| 88 | `CODE-014` | rendre la gate prix compatible avec Polars 2 | [2026-10-31 · `c43c7e4`](https://github.com/florianbouttier/alpharank/commit/c43c7e4a1a8091796fc0a68107902f6f2e4b277a) | fait |
| 87 | `CODE-013` | rendre la comparaison des dates prix compatible avec Polars 2 | [2026-10-31 · `ac95079`](https://github.com/florianbouttier/alpharank/commit/ac9507945104f60fc4945d3b0d6e47b681b6ce37) | fait |
| 86 | `REPORT-017` | reconstruire le desk autour du graphique et d'un scoreboard interactif | [2026-10-30 · `08d03f0`](https://github.com/florianbouttier/alpharank/commit/08d03f060db3fec95197b9accc86bb3d4ead16a7) | fait |
| 85 | `REPORT-016` | transformer le rapport en performance desk pleine largeur et publier le bon artefact | [2026-10-30 · `bbde5ef`](https://github.com/florianbouttier/alpharank/commit/bbde5effc6dcebdb9a52b49d63c330abc5e85e56) | fait |
| 84 | `REPORT-015` | refondre le rapport de performance en dashboard source-backed sans perte d'information | [2026-10-30 · `c893cca`](https://github.com/florianbouttier/alpharank/commit/c893cca0efb92459281cbaac1699880d1dfe8009) | fait |
| 83 | `REPORT-014` | comparer les compositions multi-stratégies sur deux frontières efficientes | [2026-10-25 · `5faec49`](https://github.com/florianbouttier/alpharank/commit/5faec495d9ebd21b9a8f0809a443968a3316fd75) | fait |
| 82 | `REPLAY-012` | rejouer le candidat du 24 octobre et contrôler le dernier portefeuille | [2026-10-24 · `ea6a40d`](https://github.com/florianbouttier/alpharank/commit/ea6a40d10303971874e7c42629f341135b4be187) | fait |
| 81 | `DATA-043` | télécharger et composer le candidat data du 24 octobre | [2026-10-24 · `5545e2e`](https://github.com/florianbouttier/alpharank/commit/5545e2ee7f0de5411872d04b90d6cf1de65bcc17) | fait |
| 80 | `DATA-042` | enregistrer la continuité officielle PSKY vers SKYD | [2026-10-24 · `cf99d06`](https://github.com/florianbouttier/alpharank/commit/cf99d06e47761a2a9c942dbd55e4e58ee9bef223) | fait |
| 79 | `REPLAY-011` | afficher les clés exactes du drift inter-vintages dans le rapport | [2026-10-09 · `3b98a6f`](https://github.com/florianbouttier/alpharank/commit/3b98a6f91b354221804eb10e3714a5e6efe117d4) | fait |
| 76 | `REPLAY-010` | rejouer le candidat du 8 octobre et contrôler le dernier portefeuille inter-vintages | [2026-10-08 · `e0f4757`](https://github.com/florianbouttier/alpharank/commit/e0f4757750e7258e6bdfccdb6da96c1430d7b317) | fait |
| 75 | `DATA-040` | recomposer le candidat du 8 octobre avec les passerelles de maturité | [2026-10-08 · `f8ec0c7`](https://github.com/florianbouttier/alpharank/commit/f8ec0c7262688bd1722e092c0cd7513f021db1e7) | fait |
| 74 | `DATA-039` | prolonger les prix des sortants récents jusqu'à maturité du portefeuille | [2026-10-08 · `7cc22c7`](https://github.com/florianbouttier/alpharank/commit/7cc22c79cf82d1313e485192a267556ac4b6208c) | fait |
| 73 | `DATA-036` | télécharger et composer le candidat data du 8 octobre | [2026-10-08 · `182f2c3`](https://github.com/florianbouttier/alpharank/commit/182f2c3f5e4ca04318b6c3ebce4313aa985e3674) | fait |
| 72 | `DATA-038` | qualifier les quatre mouvements extrêmes BE | [2026-10-08 · `c57a99e`](https://github.com/florianbouttier/alpharank/commit/c57a99ec20597581af8276fe4f550ba7e15d4225) | fait |
| 71 | `DATA-037` | distinguer préservation EODHD et observation fournisseur | [2026-10-08 · `3db448d`](https://github.com/florianbouttier/alpharank/commit/3db448d90c7a4301c6a5e8e4d6d246c2c7c49c53) | fait |
| 70 | `DATA-035` | reconstruire l'univers S&P officiel de septembre et octobre | [2026-10-08 · `55f123d`](https://github.com/florianbouttier/alpharank/commit/55f123d26c14e27d354bd1136e346a4979d97024) | fait |
| 69 | `REPLAY-009` | imposer la stabilité inter-vintages du dernier portefeuille formé | [2026-10-04 · `e887ce5`](https://github.com/florianbouttier/alpharank/commit/e887ce510fe66d66ee384e8338389f5a076c00ee) | fait |
| 68 | `REPORT-013` | publier le studio de comparaison unifié dans Portfolio | [2026-09-14 · `3e2dff1`](https://github.com/florianbouttier/alpharank/commit/3e2dff1835ad33789e57ed27de829b70f560d9e6) | fait |
| 67 | `REPORT-012` | réunir comparaison simple et portefeuille composé dans un studio unique | [2026-09-14 · `63b1084`](https://github.com/florianbouttier/alpharank/commit/63b1084849bfe17cd6ada6819d630a92aec515a2) | fait |
| 66 | `REPLAY-008` | rejouer le candidat du 8 septembre et auditer les portefeuilles passés et courants | [2026-09-09 · `979f127`](https://github.com/florianbouttier/alpharank/commit/979f12702027a1193fff5412863d998cbc496ed3) | fait |
| 65 | `DATA-034` | atomiser la gate d'identité du snapshot composé | [2026-09-09 · `424a3b4`](https://github.com/florianbouttier/alpharank/commit/424a3b475950163c17e5582ed0c47fc8e2add9c1) | fait |
| 64 | `DATA-033` | reconstruire le RAW SEC complet depuis le package retenu et le delta | [2026-09-09 · `9885b6a`](https://github.com/florianbouttier/alpharank/commit/9885b6a276bd2228e87c11628043d4921f778ae5) | fait |
| 63 | `DATA-032` | valider l'identité SEC avant la projection trimestrielle Legacy | [2026-09-09 · `e776bae`](https://github.com/florianbouttier/alpharank/commit/e776bae09df0092e21686706ea869c9d9613cb63) | fait |
| 62 | `DATA-031` | prolonger SPY sans réécrire son historique validé | [2026-09-09 · `5b0ca9e`](https://github.com/florianbouttier/alpharank/commit/5b0ca9ea6843435f9cbc226ef4866f14ac5b1caf) | fait |
| 61 | `REPLAY-007` | distinguer l'horizon observé de la configuration économique | [2026-09-09 · `e7741df`](https://github.com/florianbouttier/alpharank/commit/e7741dfff5a050c90407710ba97d9c8c344defe7) | fait |
| 60 | `DATA-030` | construire le candidat data complet au 8 septembre | [2026-09-08 · `fbf6d0b`](https://github.com/florianbouttier/alpharank/commit/fbf6d0bb4d9b02247451db2ab60d11c03492290e) | fait |
| 59 | `REPORT-011` | republier le rapport avec le portefeuille en vigueur au 28 août | [2026-08-30 · `3e477c2`](https://github.com/florianbouttier/alpharank/commit/3e477c2cdb1dc6984680c33c2ecf8949ca2d1b74) | fait |
| 58 | `REPORT-010` | séparer le portefeuille en vigueur du dernier mois de performance réalisé | [2026-08-30 · `3463593`](https://github.com/florianbouttier/alpharank/commit/346359331cefd3cbdabb30690500b16cc6d9dbe2) | fait |
| 57 | `REPORT-009` | republier le rapport enrichi de diversification | [2026-08-30 · `96bd844`](https://github.com/florianbouttier/alpharank/commit/96bd84408ac283cd35979ad665158cbaf1aeebfb) | fait |
| 56 | `REPORT-008` | mesurer les corrélations et la richesse relative du portefeuille composé | [2026-08-30 · `d87802d`](https://github.com/florianbouttier/alpharank/commit/d87802db3995229b90f1f857d879b61392b11c3f) | fait |
| 55 | `REPORT-007` | republier le rapport corrigé et son laboratoire | [2026-08-30 · `16d38af`](https://github.com/florianbouttier/alpharank/commit/16d38af3c6c3c30398f53af742acd6d32439e3e7) | fait |
| 54 | `REPORT-006` | ajouter un laboratoire de portefeuille multi-stratégie | [2026-08-30 · `9448bfb`](https://github.com/florianbouttier/alpharank/commit/9448bfb6e59dbc7e5dfad545df4dcd6e448caa73) | fait |
| 53 | `REPORT-005` | faire piloter toutes les vues par les courbes affichées | [2026-08-30 · `13ae06d`](https://github.com/florianbouttier/alpharank/commit/13ae06d005764f92bc19e55602aca411d14b5b9f) | fait |
| 52 | `REPORT-004` | régénérer et republier le rapport comparatif SATS/ECHO | [2026-08-30 · `fa4089a`](https://github.com/florianbouttier/alpharank/commit/fa4089a1c564227a1314d8adbdfaabdf32238fe9) | fait |
| 51 | `REPORT-003` | comparer toutes les stratégies et borner les model cards par la fenêtre | [2026-08-30 · `34d24b4`](https://github.com/florianbouttier/alpharank/commit/34d24b4e9d6eb73730d27a1180a67587d03b866d) | fait |
| 50 | `REPORT-002` | générer et publier le rapport du replay SATS/ECHO dans le site | [2026-08-29 · `dc34b69`](https://github.com/florianbouttier/alpharank/commit/dc34b69331e1be7a0882ec753715e7c83bb65a92) | fait |
| 49 | `REPORT-001` | imposer un rapport de backtest interactif commun à toutes les méthodes | [2026-08-29 · `4a6ecb5`](https://github.com/florianbouttier/alpharank/commit/4a6ecb5dc15f2d1aaff93a4129f5b722ef3832a9) | fait |
| 48 | `DOC-022` | rafraîchir l'inventaire data après les derniers lecteurs et runs | [2026-08-29 · `9fcdcac`](https://github.com/florianbouttier/alpharank/commit/9fcdcac06d4e239ea877e0b21e9db8e578dfe1a5) | fait |
| 47 | `QUAL-015` | enregistrer le schéma strict de la politique de transition ticker | [2026-08-29 · `76bb28c`](https://github.com/florianbouttier/alpharank/commit/76bb28cccfe047cb62d9ee4a869f8cb906566d4d) | fait |
| 44 | `REPLAY-006` | reconstruire le snapshot et rejouer les méthodes après correction SATS | [2026-08-29 · `76e3186`](https://github.com/florianbouttier/alpharank/commit/76e318667c1c28abd7133f53f973287ea41fceb9) | fait |
| 43 | `DATA-029` | relier les prix SATS et ECHO sans valeur manuelle ni réécriture | [2026-08-29 · `e21f908`](https://github.com/florianbouttier/alpharank/commit/e21f90800c63b75e2ed8276d1bab8959e493bae3) | fait |
| 42 | `DOC-021` | publier dans le site le guide complet des méthodes et de leurs pseudo-codes | [2026-08-29 · `442b119`](https://github.com/florianbouttier/alpharank/commit/442b119dba49732c62679b319c56c0e3bb76fb53) | fait |
| 41 | `METH-007` | rejouer et publier la variante Boosting filtrée par tendance | [2026-08-29 · `382607d`](https://github.com/florianbouttier/alpharank/commit/382607d89ce45c79b46cf72009762356c523eb90) | fait |
| 40 | `METH-006` | filtrer causalement les candidats Boosting par tendance avant classement | [2026-08-29 · `3b9bf72`](https://github.com/florianbouttier/alpharank/commit/3b9bf72b5b3fad6bbdbe3a46caff22739eef08a4) | fait |
| 39 | `REPLAY-005` | promouvoir la politique sans SEC après replay commun strict | [2026-08-28 · `43cfa24`](https://github.com/florianbouttier/alpharank/commit/43cfa245db8ac4a5deda755dca3ede9d34844b96) | fait |
| 38 | `DATA-028` | bloquer les entrées post-fusion révélées par l'univers sans SEC | [2026-08-28 · `d126890`](https://github.com/florianbouttier/alpharank/commit/d12689067d7e2cff52fd289681002093be43c3e0) | fait |
| 37 | `METH-005` | rendre la désactivation des fondamentaux Legacy explicite et reproductible | [2026-08-28 · `5620861`](https://github.com/florianbouttier/alpharank/commit/56208617144abfbfe562aa49abb03edfee701300) | fait |
| 36 | `DATA-027` | rendre chaque téléchargement SEC explorable par entreprise et trimestre | [2026-08-27 · `bd5b5d1`](https://github.com/florianbouttier/alpharank/commit/bd5b5d15bc3647687beaef7ce9cc59a29f2f5734) | fait |
| 35 | `REPLAY-004` | rendre le drift d'un refresh lisible dans un rapport HTML causal | [2026-08-27 · `1268e2f`](https://github.com/florianbouttier/alpharank/commit/1268e2f8d21000bd41989286dc7d28a63e45674a) | fait |
| 34 | `DATA-015` | conserver l'historique prix validé et n'ajouter que les nouveaux rendements | [2026-08-27 · `f452889`](https://github.com/florianbouttier/alpharank/commit/f452889b7eb8890b9f4d8804d40c5a2577d544b2) | fait |
| 33 | `DATA-014` | terminer les acquisitions avant la décision de publication prix | [2026-08-27 · `aa389a7`](https://github.com/florianbouttier/alpharank/commit/aa389a75857953979630996a0f270fb9496d8432) | fait |
| 32 | `DATA-013` | publier la preuve du refresh et des replays du 25 août | [2026-08-26 · `f4b7e10`](https://github.com/florianbouttier/alpharank/commit/f4b7e109695fec59ef084078f0e756281bd63d3a) | fait |
| 31 | `GIT-002` | versionner et publier la preuve de chaque run important | [2026-08-26 · `5a2b5dc`](https://github.com/florianbouttier/alpharank/commit/5a2b5dc2f6945c414b655acf9557a0806428662b) | fait |
| 28 | `DATA-012` | exécuter le refresh complet et les deux replays scellés | [2026-08-25 · `83507d6`](https://github.com/florianbouttier/alpharank/commit/83507d636fc31cfc0b7a23f6e2a68b592ffc0fb5) | fait |
| 30 | `REPLAY-003` | rendre le statut de chaque source explicite après un arrêt amont | [2026-08-25 · `3b7a875`](https://github.com/florianbouttier/alpharank/commit/3b7a875e48c7dca3580021dfe040282f7fb6319d) | fait |
| 29 | `REPLAY-002` | détailler les écarts de provenance sans faux drift de chemin | [2026-08-25 · `89c0472`](https://github.com/florianbouttier/alpharank/commit/89c0472101adc191cb9a7eff9803f369642169ec) | fait |
| 27 | `REPLAY-001` | attribuer tout drift data jusqu'aux deux portefeuilles | [2026-08-24 · `0f91dcf`](https://github.com/florianbouttier/alpharank/commit/0f91dcf932cea398e953b700e5bfd6bde53a6eee) | fait |
| 26 | `DOC-020` | rendre le replay après refresh obligatoire et canonique | [2026-08-24 · `720d136`](https://github.com/florianbouttier/alpharank/commit/720d1360f221f8ac96fabe6bd0de56ac87163f29) | fait |
| 25 | `DOC-019` | rafraîchir les preuves chiffrées de la roadmap | [2026-08-24 · `254e5cb`](https://github.com/florianbouttier/alpharank/commit/254e5cb1fc6439f9f9fd4fd4bb09c751488a4858) | fait |
| 24 | `QUAL-014` | étendre le typage strict à un package métier | [2026-08-24 · `80c01e9`](https://github.com/florianbouttier/alpharank/commit/80c01e9b97ad9a48a100b0c1c56150560008d2ee) | fait |
| 23 | `QUAL-013` | bloquer toute nouvelle dette de taille ou de complexité | [2026-08-24 · `e02ea59`](https://github.com/florianbouttier/alpharank/commit/e02ea599372502c5a472d327176f334e7c2567dd) | fait |
| 22 | `QUAL-012` | rendre toute la suite autonome dans un checkout propre | [2026-08-24 · `c41ef4d`](https://github.com/florianbouttier/alpharank/commit/c41ef4d38fea9f59fad2b502a79efa7f1ed9b21a) | fait |
| 21 | `QUAL-011` | supprimer les erreurs statiques pouvant casser au runtime | [2026-08-24 · `1a7f11b`](https://github.com/florianbouttier/alpharank/commit/1a7f11b9b426fc4cecdb42ef02c5f5848a026f14) | fait |
| 20 | `CODEORG-007` | retirer le dashboard applicatif du dépôt AlphaRank | [2026-08-24 · `78fc514`](https://github.com/florianbouttier/alpharank/commit/78fc5143d10d301e5c49c5b6a46762d8e418283c) | fait |
| 19 | `METH-004` | mesurer Boosting sur l'univers de valorisation Legacy causal | [2026-08-24 · `0ff0556`](https://github.com/florianbouttier/alpharank/commit/0ff0556db50efac6e6143207e2b1a471abbc9fa1) | fait |
| 18 | `CODE-012` | extraire la construction du replay commun hors du script public | [2026-08-24 · `e112eb2`](https://github.com/florianbouttier/alpharank/commit/e112eb24e147afb6e50562fcde1e5fe13d335d16) | fait |
| 17 | `DATA-011` | reconstruire la couverture SEC historique sans promotion implicite | [2026-08-24 · `b8c052e`](https://github.com/florianbouttier/alpharank/commit/b8c052ee0294c89e8e5fb9e33ad7bdb2704ae428) | fait |
| 16 | `METH-003` | compléter les métriques communes sans changer les rendements | [2026-08-24 · `65e5469`](https://github.com/florianbouttier/alpharank/commit/65e5469c83976780b34f2ee92d42fadda6a9c6da) | fait |
| 15 | `DOC-018` | ouvrir le lot de qualité résiduelle mesuré le 24 août | [2026-08-24 · `01c55eb`](https://github.com/florianbouttier/alpharank/commit/01c55ebc5025451c8db6d7276a821bf964a5c90b) | fait |
| 14 | `CODEORG-005` | activer le plafond en CI après zéro violation | [2026-08-21 · `e493765`](https://github.com/florianbouttier/alpharank/commit/e4937658471a108edce2482aa22641bb0726af7c) | fait |
| 13 | `CODEORG-004` | classer les tests unitaires et d'intégration par domaine | [2026-08-21 · `f7d8610`](https://github.com/florianbouttier/alpharank/commit/f7d8610a06bf47d068bd170f309cdacb876cd694) | fait |
| 12 | `CODEORG-006` | restaurer le mode exécutable perdu pendant le déplacement d'une commande | [2026-08-21 · `6fd5645`](https://github.com/florianbouttier/alpharank/commit/6fd5645aab0edb5261863128ee62790f024e00a8) | fait |
| 11 | `CODEORG-003` | classer les scripts par responsabilité et conserver les commandes publiques | [2026-08-21 · `c657cee`](https://github.com/florianbouttier/alpharank/commit/c657cee5b732949fd0b963d759b60f11bc64aaf8) | fait |
| 10 | `CODEORG-002` | ranger les responsabilités data sans changer les API économiques | [2026-08-21 · `c74e05c`](https://github.com/florianbouttier/alpharank/commit/c74e05c439da12e07c318b305c8aa4de3d0f17cc) | fait |
| 9 | `CODEORG-001` | imposer un plafond de modules Python et inventorier les violations | [2026-08-21 · `005de06`](https://github.com/florianbouttier/alpharank/commit/005de0697c3d1c1cc1d4460075d7e1616b16d3d8) | fait |
| 8 | `METH-002` | séparer les deux identités SNDK et reconstruire les résultats | [2026-08-20 · `3e36275`](https://github.com/florianbouttier/alpharank/commit/3e362751e71a936e50abaf724fa1a57478b7ef97) | fait |
| 7 | `METH-001` | matérialiser la clôture comme convention runtime canonique | [2026-08-20 · `10312f1`](https://github.com/florianbouttier/alpharank/commit/10312f138ed4f8147433c4f12377e1c0a1b14433) | fait |
| 6 | `QUAL-002` | configurer Ruff sans reformatage global | [2026-08-20 · `23c2e50`](https://github.com/florianbouttier/alpharank/commit/23c2e50f3a21f286fcb61958f30a41ad904f3e85) | fait |
| 5 | `DOC-010` | découpler les tests des chemins documentaires historiques | [2026-08-20 · `2497244`](https://github.com/florianbouttier/alpharank/commit/249724449d2f0262e2569715bf17ff470ce5afbd) | fait |
| 4 | `DOC-009` | découper le catalogue Boosting de 3 899 lignes | [2026-08-20 · `9e59573`](https://github.com/florianbouttier/alpharank/commit/9e595735f7130985306ff064789cb9ed8de33ab1) | fait |
| 1 | `GIT-001` | publier chaque commit directement depuis `main` et conserver `main-save` | [2026-08-20 · `8b8353b`](https://github.com/florianbouttier/alpharank/commit/8b8353bea5460684922f1af775975e00446e17ba) | fait |
| 2 | `DOC-014` | consolider `AGENTS.md` comme source unique et réduire `AGENT.md` à un pointeur | [2026-08-20 · `63290d6`](https://github.com/florianbouttier/alpharank/commit/63290d6f8cc1ffe2dd96b4eb033f537536cf9e37) | fait |
| 3 | `DOC-015` | imposer le contrat Git une tâche = un commit documenté | [2026-08-20 · `68c309b`](https://github.com/florianbouttier/alpharank/commit/68c309ba7ebe714c43d19d8fb851e0eb8dc8985e) | fait |
