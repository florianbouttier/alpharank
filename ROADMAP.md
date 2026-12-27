# Roadmap maître AlphaRank

**Dernière mise à jour : 2026-12-27.**

**Statut : seule source des priorités actives.**

Ce fichier est la seule roadmap active du dépôt. Il ordonne les travaux de
méthodologie, qualité, code, données, documentation et exploitation.

## 1. Pourquoi un second fichier méthodologique existe

[`METHODOLOGY_AUDIT_ROADMAP.md`](METHODOLOGY_AUDIT_ROADMAP.md) n'est plus une
seconde liste de priorités. C'est un **registre détaillé et append-only** qui
conserve les 41 actions d'audit initiales, leurs preuves, commits, résultats et
impacts économiques, plus le détail des incidents LIVE.

Règle :

- `ROADMAP.md` répond à « que fait-on maintenant et dans quel ordre ? » ;
- `METHODOLOGY_AUDIT_ROADMAP.md` répond à « qu'a-t-on décidé, implémenté et
  observé dans l'audit méthodologique ? » ;
- toute action méthodologique encore ouverte est représentée ici par un
  `TASK-ID` maître et renvoie vers son identifiant détaillé ;
- aucun nouveau travail ne démarre uniquement parce qu'une ligne ancienne du
  registre détaillé porte encore un statut historique.

Le registre n'est pas fusionné dans ce fichier parce que ses centaines de lignes
de preuves rendraient à nouveau l'onboarding illisible. Il n'est pas supprimé,
car il constitue l'historique d'audit demandé.

Son nom de fichier conserve encore le mot `ROADMAP` pour ne pas casser les liens
externes et les références historiques. `DOC-010` a découplé les tests du chemin
précédent sous `docs/` puis supprimé ce pointeur de compatibilité ; le registre
racine est désormais l'unique fichier actif pour ce contenu.

## 2. Priorités actives

| Ordre | TASK-ID maître | Travail | Détail lié | Statut |
| ---: | --- | --- | --- | --- |
| 1 | `GIT-001` | publier chaque commit directement depuis `main` et conserver `main-save` | lot GIT ci-dessous | fait |
| 2 | `DOC-014` | consolider `AGENTS.md` comme source unique et réduire `AGENT.md` à un pointeur | — | fait |
| 3 | `DOC-015` | imposer le contrat Git une tâche = un commit documenté | — | fait |
| 4 | `DOC-009` | découper le catalogue Boosting de 3 899 lignes | lot DOC ci-dessous | fait |
| 5 | `DOC-010` | découpler les tests des chemins documentaires historiques | lot DOC ci-dessous | fait |
| 6 | `QUAL-002` | configurer Ruff sans reformatage global | lot QUAL ci-dessous | fait |
| 7 | `METH-001` | matérialiser la clôture comme convention runtime canonique | `LEG-005` | fait |
| 8 | `METH-002` | séparer les deux identités SNDK et reconstruire les résultats | `LIVE-022` | fait |
| 9 | `CODEORG-001` | imposer un plafond de modules Python et inventorier les violations | lot CODEORG ci-dessous | fait |
| 10 | `CODEORG-002` | ranger les responsabilités data sans changer les API économiques | lot CODEORG ci-dessous | fait |
| 11 | `CODEORG-003` | classer les scripts par responsabilité et conserver les commandes publiques | lot CODEORG ci-dessous | fait |
| 12 | `CODEORG-006` | restaurer le mode exécutable perdu pendant le déplacement d'une commande | lot CODEORG ci-dessous | fait |
| 13 | `CODEORG-004` | classer les tests unitaires et d'intégration par domaine | lot CODEORG ci-dessous | fait |
| 14 | `CODEORG-005` | activer le plafond en CI après zéro violation | lot CODEORG ci-dessous | fait |
| 15 | `DOC-018` | ouvrir le lot de qualité résiduelle mesuré le 24 août | lots ci-dessous | fait |
| 16 | `METH-003` | compléter les métriques communes sans changer les rendements | lot METH ci-dessous | fait |
| 17 | `DATA-011` | reconstruire la couverture SEC historique sans promotion implicite | lot DATA ci-dessous | fait |
| 18 | `CODE-012` | extraire la construction du replay commun hors du script public | lot CODE ci-dessous | fait |
| 19 | `METH-004` | mesurer Boosting sur l'univers de valorisation Legacy causal | lot METH ci-dessous | fait |
| 20 | `CODEORG-007` | retirer le dashboard applicatif du dépôt AlphaRank | lot CODEORG ci-dessous | fait |
| 21 | `QUAL-011` | supprimer les erreurs statiques pouvant casser au runtime | lot QUAL ci-dessous | fait |
| 22 | `QUAL-012` | rendre toute la suite autonome dans un checkout propre | lot QUAL ci-dessous | fait |
| 23 | `QUAL-013` | bloquer toute nouvelle dette de taille ou de complexité | lot QUAL ci-dessous | fait |
| 24 | `QUAL-014` | étendre le typage strict à un package métier | lot QUAL ci-dessous | fait |
| 25 | `DOC-019` | rafraîchir les preuves chiffrées de la roadmap | lot DOC ci-dessous | fait |
| 26 | `DOC-020` | rendre le replay après refresh obligatoire et canonique | lot DOC ci-dessous | fait |
| 27 | `REPLAY-001` | attribuer tout drift data jusqu'aux deux portefeuilles | lot REPLAY ci-dessous | fait |
| 28 | `DATA-012` | exécuter le refresh complet et les deux replays scellés | lot DATA ci-dessous | fait |
| 29 | `REPLAY-002` | détailler les écarts de provenance sans faux drift de chemin | lot REPLAY ci-dessous | fait |
| 30 | `REPLAY-003` | rendre le statut de chaque source explicite après un arrêt amont | lot REPLAY ci-dessous | fait |
| 31 | `GIT-002` | versionner et publier la preuve de chaque run important | lot GIT ci-dessous | fait |
| 32 | `DATA-013` | publier la preuve du refresh et des replays du 25 août | lot DATA ci-dessous | fait |
| 33 | `DATA-014` | terminer les acquisitions avant la décision de publication prix | lot DATA ci-dessous | fait |
| 34 | `DATA-015` | conserver l'historique prix validé et n'ajouter que les nouveaux rendements | lot DATA ci-dessous | fait |
| 35 | `REPLAY-004` | rendre le drift d'un refresh lisible dans un rapport HTML causal | lot REPLAY ci-dessous | fait |
| 36 | `DATA-027` | rendre chaque téléchargement SEC explorable par entreprise et trimestre | lot DATA ci-dessous | fait |
| 37 | `METH-005` | rendre la désactivation des fondamentaux Legacy explicite et reproductible | lot METH ci-dessous | fait |
| 38 | `DATA-028` | bloquer les entrées post-fusion révélées par l'univers sans SEC | lot DATA ci-dessous | fait |
| 39 | `REPLAY-005` | promouvoir la politique sans SEC après replay commun strict | lot REPLAY ci-dessous | fait |
| 40 | `METH-006` | filtrer causalement les candidats Boosting par tendance avant classement | lot METH ci-dessous | fait |
| 41 | `METH-007` | rejouer et publier la variante Boosting filtrée par tendance | lot METH ci-dessous | fait |
| 42 | `DOC-021` | publier dans le site le guide complet des méthodes et de leurs pseudo-codes | lot DOC ci-dessous | fait |
| 43 | `DATA-029` | relier les prix SATS et ECHO sans valeur manuelle ni réécriture | lot DATA ci-dessous | fait |
| 44 | `REPLAY-006` | reconstruire le snapshot et rejouer les méthodes après correction SATS | lot REPLAY ci-dessous | fait |
| 45 | `METH-008` | construire une poche Boosting excluant causalement les titres Legacy | 46 tests ; 915 positions sur 183 mois, recouvrement nul et natif inchangé sur le candidat d'octobre | fait |
| 46 | `METH-009` | rejouer le portefeuille combiné comme alternative de diversification | lot METH ci-dessous | à faire |
| 47 | `QUAL-015` | enregistrer le schéma strict de la politique de transition ticker | lot QUAL ci-dessous | fait |
| 48 | `DOC-022` | rafraîchir l'inventaire data après les derniers lecteurs et runs | lot DOC ci-dessous | fait |
| 49 | `REPORT-001` | imposer un rapport de backtest interactif commun à toutes les méthodes | lot REPORT ci-dessous | fait |
| 50 | `REPORT-002` | générer et publier le rapport du replay SATS/ECHO dans le site | lot REPORT ci-dessous | fait |
| 51 | `REPORT-003` | comparer toutes les stratégies et borner les model cards par la fenêtre | lot REPORT ci-dessous | fait |
| 52 | `REPORT-004` | régénérer et republier le rapport comparatif SATS/ECHO | lot REPORT ci-dessous | fait |
| 53 | `REPORT-005` | faire piloter toutes les vues par les courbes affichées | lot REPORT ci-dessous | fait |
| 54 | `REPORT-006` | ajouter un laboratoire de portefeuille multi-stratégie | lot REPORT ci-dessous | fait |
| 55 | `REPORT-007` | republier le rapport corrigé et son laboratoire | lot REPORT ci-dessous | fait |
| 56 | `REPORT-008` | mesurer les corrélations et la richesse relative du portefeuille composé | lot REPORT ci-dessous | fait |
| 57 | `REPORT-009` | republier le rapport enrichi de diversification | lot REPORT ci-dessous | fait |
| 58 | `REPORT-010` | séparer le portefeuille en vigueur du dernier mois de performance réalisé | lot REPORT ci-dessous | fait |
| 59 | `REPORT-011` | republier le rapport avec le portefeuille en vigueur au 28 août | lot REPORT ci-dessous | fait |
| 60 | `DATA-030` | construire le candidat data complet au 8 septembre | lot DATA ci-dessous | fait |
| 61 | `REPLAY-007` | distinguer l'horizon observé de la configuration économique | lot REPLAY ci-dessous | fait |
| 62 | `DATA-031` | prolonger SPY sans réécrire son historique validé | lot DATA ci-dessous | fait |
| 63 | `DATA-032` | valider l'identité SEC avant la projection trimestrielle Legacy | lot DATA ci-dessous | fait |
| 64 | `DATA-033` | reconstruire le RAW SEC complet depuis le package retenu et le delta | lot DATA ci-dessous | fait |
| 65 | `DATA-034` | atomiser la gate d'identité du snapshot composé | lot DATA ci-dessous | fait |
| 66 | `REPLAY-008` | rejouer le candidat du 8 septembre et auditer les portefeuilles passés et courants | lot REPLAY ci-dessous | fait |
| 67 | `REPORT-012` | réunir comparaison simple et portefeuille composé dans un studio unique | lot REPORT ci-dessous | fait |
| 68 | `REPORT-013` | publier le studio de comparaison unifié dans Portfolio | lot REPORT ci-dessous | fait |
| 69 | `REPLAY-009` | imposer la stabilité inter-vintages du dernier portefeuille formé | lot REPLAY ci-dessous | fait |
| 70 | `DATA-035` | reconstruire l'univers S&P officiel de septembre et octobre | lot DATA ci-dessous | fait |
| 71 | `DATA-037` | distinguer préservation EODHD et observation fournisseur | lot DATA ci-dessous | fait |
| 72 | `DATA-038` | qualifier les quatre mouvements extrêmes BE | lot DATA ci-dessous | fait |
| 73 | `DATA-036` | télécharger et composer le candidat data du 8 octobre | lot DATA ci-dessous | fait |
| 74 | `DATA-039` | prolonger les prix des sortants récents jusqu'à maturité du portefeuille | lot DATA ci-dessous | fait |
| 75 | `DATA-040` | recomposer le candidat du 8 octobre avec les passerelles de maturité | lot DATA ci-dessous | fait |
| 76 | `REPLAY-010` | rejouer le candidat du 8 octobre et contrôler le dernier portefeuille inter-vintages | lot REPLAY ci-dessous | fait |
| 77 | `DATA-041` | figer la première observation de la frontière prix non publiée | lot DATA ci-dessous | à faire |
| 78 | `QUAL-016` | rendre `nightly_ingestion.py --help` strictement sans effet | lot QUAL ci-dessous | à faire |
| 79 | `REPLAY-011` | afficher les clés exactes du drift inter-vintages dans le rapport | lot REPLAY ci-dessous | fait |
| 80 | `DATA-042` | enregistrer la continuité officielle PSKY vers SKYD | lot DATA ci-dessous | fait |
| 81 | `DATA-043` | télécharger et composer le candidat data du 24 octobre | lot DATA ci-dessous | fait |
| 82 | `REPLAY-012` | rejouer le candidat du 24 octobre et contrôler le dernier portefeuille | lot REPLAY ci-dessous | fait |
| 83 | `REPORT-014` | comparer les compositions multi-stratégies sur deux frontières efficientes | lot REPORT ci-dessous | fait |
| 84 | `REPORT-015` | refondre le rapport de performance en dashboard source-backed sans perte d'information | lot REPORT ci-dessous | fait |
| 85 | `REPORT-016` | transformer le rapport en performance desk pleine largeur et publier le bon artefact | lot REPORT ci-dessous | fait |
| 86 | `REPORT-017` | reconstruire le desk autour du graphique et d'un scoreboard interactif | lot REPORT ci-dessous | fait |
| 87 | `CODE-013` | rendre la comparaison des dates prix compatible avec Polars 2 | lot CODE ci-dessous | fait |
| 88 | `CODE-014` | rendre la gate prix compatible avec Polars 2 | lot CODE ci-dessous | fait |
| 89 | `CODE-015` | rendre les trajets data et replay compatibles avec Polars 2 | lot CODE ci-dessous | fait |
| 90 | `CODE-016` | préserver les dates natives du seed EODHD sous Polars 2 | lot CODE ci-dessous | fait |
| 91 | `DATA-044` | télécharger et composer le candidat data du 31 octobre | lot DATA ci-dessous | fait |
| 92 | `CODE-017` | restaurer le calendrier benchmark sous Polars 2 | lot CODE ci-dessous | fait |
| 93 | `CODE-018` | normaliser les dates aux frontières Legacy et Boosting | lot CODE ci-dessous | fait |
| 94 | `CODE-019` | normaliser les dates dans le calcul partagé des rendements | lot CODE ci-dessous | fait |
| 95 | `DATA-045` | bloquer l'entrée impossible dans ANDV après sa dernière séance | lot DATA ci-dessous | fait |
| 96 | `CODE-020` | normaliser les dates prix dans le rapport d'attribution | lot CODE ci-dessous | fait |
| 97 | `DATA-046` | publier un historique sectoriel point-in-time auditable | lot DATA ci-dessous | fait |
| 98 | `METH-010` | sélectionner cinq champions sectoriels Boosting causaux | lot METH ci-dessous | fait |
| 99 | `REPLAY-013` | exécuter les allocations sectorielles sur la fenêtre causale | lot REPLAY ci-dessous | fait |
| 100 | `DATA-047` | reconstruire l'historique sectoriel causal depuis les en-têtes SEC | lot DATA ci-dessous | fait |
| 101 | `REPLAY-014` | backtester les allocations sectorielles sur tout l'historique causal | lot REPLAY ci-dessous | fait |
| 102 | `REPORT-018` | rendre le backtest sectoriel dans le dashboard de performance standard | lot REPORT ci-dessous | fait |
| 103 | `REPORT-019` | réunir toutes les stratégies standard et sectorielles dans le dashboard | lot REPORT ci-dessous | fait |
| 104 | `REPORT-020` | actualiser les prix et valoriser les paniers figés sans nouveau signal | lot REPORT ci-dessous | fait |
| 105 | `REPORT-021` | livrer le suivi prix dans le HTML canonique complet | lot REPORT ci-dessous | fait |
| 106 | `REPORT-022` | refondre le composant frontal partagé d'analyse de stratégies | lot REPORT ci-dessous | fait |
| 107 | `REPORT-023` | reconstruire les valorisations journalières et les KPI à dates libres | lot REPORT ci-dessous | fait |
| 108 | `REPORT-024` | remplacer le frontend d'analyse par React et des graphiques financiers | lot REPORT ci-dessous | fait |
| 109 | `REPORT-026` | laisser indéfinie la volatilité sur une unique séance | lot REPORT ci-dessous | fait |
| 110 | `REPORT-027` | aligner les libellés de composition sur la source active | lot REPORT ci-dessous | fait |
| 111 | `REPORT-025` | livrer et valider le rapport journalier complet sur les stratégies archivées | lot REPORT ci-dessous | fait |
| 112 | `REPORT-028` | expliquer les trous et fournir un repli mensuel scellé explicite | lot REPORT ci-dessous | fait |
| 113 | `REPORT-029` | exposer le diagnostic et le repli dans le rapport complet | lot REPORT ci-dessous | fait |
| 114 | `DATA-048` | rapprocher les sorties terminales scellées de leurs contreparties sourcées | lot DATA ci-dessous | à faire |
| 115 | `REPORT-030` | capturer un catalogue explicite de versions économiques du backtest | lot REPORT ci-dessous | fait |
| 116 | `REPORT-031` | naviguer et comparer les versions sans sélecteur de données techniques | lot REPORT ci-dessous | fait |
| 117 | `METH-011` | calculer un scénario quotidien au dernier cours connu | lot METH ci-dessous | fait |
| 118 | `REPORT-032` | livrer le rapport complet avec replis quotidiens auditables | lot REPORT ci-dessous | fait |
| 119 | `DATA-049` | sourcer le changement S&P de novembre avant le refresh | lot DATA ci-dessous | fait |
| 120 | `DATA-051` | borner la mémoire de l'archive RAW avant de reprendre l'acquisition | lot DATA ci-dessous | fait |
| 121 | `DATA-050` | rafraîchir et composer le candidat SEC-only, prix arrêtés au 20 novembre | prix contrôlés, export SEC cumulatif refusé sur cinq tables, revue DATA-064 | bloqué |
| 122 | `REPLAY-015` | réapprendre les méthodes classiques et auditer les anciens paniers | lot REPLAY ci-dessous | à faire |
| 123 | `REPORT-033` | livrer tous les paniers actualisés et le rapport complet | lot REPORT ci-dessous | à faire |
| 124 | `DOC-023` | tracer les remédiations de l'audit du 28 novembre | backlog atomique et runbook distinguant août, candidat d'octobre et suivi de novembre ; documentation/liens verts | fait |
| 125 | `QUAL-017` | borner la collecte pytest aux tests maintenus | régression rouge puis verte, six tests ciblés et collecte racine sans module de sortie | fait |
| 126 | `QUAL-018` | remettre les inventaires d'architecture au niveau du code | inventaires, 28 configs et 702 cas collectés, CI locale 49 tests verts | fait |
| 127 | `QUAL-019` | corriger le typage strict du registre terminal | huit tests de registre verts et mypy sans erreur sur 43 fichiers | fait |
| 128 | `QUAL-020` | résorber les dépassements du contrôle de taille | zéro régression de taille, 74 tests ciblés et 16 tests du dernier contrôle, HTML SEC byte-identique | fait |
| 129 | `CODE-021` | rendre le backtest Boosting générique chronologique par défaut | ordre des plis contrôlé, CPCV explicitement diagnostique, 43 tests verts | fait |
| 130 | `CODE-022` | séparer les titres scorables des cibles de test mûres | deux régressions rouges puis vertes, 46 tests ciblés, paniers formés même sans rendement exploitable | fait |
| 131 | `DATA-052` | sécuriser la reprise cumulative du RAW SEC | quatre tests verts ; reprise réelle à 520 349 faits, 598 versions préservées et aucune clé ancienne retirée | fait |
| 132 | `DATA-053` | reconstruire le membership S&P 500 à la décision | lot fiabilité ci-dessous | à faire |
| 133 | `DATA-054` | rapprocher les lacunes historiques au grain instrument | lot fiabilité ci-dessous | à faire |
| 134 | `DATA-055` | protéger le Boosting générique des fondamentaux sans historique de connaissance | défaut technique, diagnostic historique explicite, 48 tests ciblés et sept tests du dernier contrôle verts | fait |
| 135 | `METH-012` | figer les ordres avant de consulter les cours d'ouverture | 22 tests verts ; 6 352 intentions scellées et quatre refus SCG/FRC constatés sur les anciennes entrées v2 | fait |
| 136 | `METH-013` | simuler la détention entre deux ouvertures de rééquilibrage | convention candidate, 30 tests ; archive v2 sondée, quatre sorties de successeur bloquées | fait |
| 137 | `METH-014` | brancher les secteurs causaux dans un profil Legacy candidat | profil opt-in scellé, 28 tests, 99 446 clés classifiées sur 212 mois et cinq clôtures à 13 h vérifiées | fait |
| 138 | `REPLAY-016` | exiger la preuve inter-vintages au basculement du snapshot | 31 tests, deux régressions reproduites, preuves absentes, altérées ou trop courtes refusées | fait |
| 139 | `REPLAY-017` | sceller la référence commune à exécution causale | lot fiabilité ci-dessous | à faire |
| 140 | `METH-015` | construire une référence momentum 12–1 du même univers | 49 tests transverses et 8 ciblés, 1 004 clés sur deux mois réels, un rendement sélectionné censuré bloque le replay | fait |
| 141 | `METH-016` | ajouter la règle de largeur et de tampon de rotation | 29 tests, 20 décisions réelles, entrées 70 à 44 en Top 10 et 118 à 99 en Top 20, référence native identique | fait |
| 142 | `METH-017` | simuler les coûts par ordre et la capacité du portefeuille | lot fiabilité ci-dessous | à faire |
| 143 | `METH-018` | préenregistrer la confirmation prospective et ses critères | protocole scellable, 36 décisions nouvelles, test primaire net et seuils économiques fixés | fait |
| 144 | `REPLAY-018` | évaluer les règles verrouillées sur des décisions nouvelles mûres | lot fiabilité ci-dessous | à faire |
| 145 | `REPORT-034` | afficher explicitement l'origine et la fraîcheur du résultat | snapshot, décision et suivi visibles aux dates économiques ; 18 tests JS, 22 tests de rapports et build verts | fait |
| 146 | `DATA-056` | sélectionner les versions fondamentales disponibles à la décision | lot fiabilité ci-dessous | à faire |
| 147 | `DATA-057` | raccorder le parent SEC cumulatif à l'ingestion nocturne | 23 tests ciblés, cinq hashes réels, cutoff refusé, reçu et rollback validés | fait |
| 148 | `QUAL-021` | vérifier le type de la borne du calendrier à l'ouverture | borne typée, mypy sur 44 fichiers et neuf tests v2 verts | fait |
| 149 | `DATA-058` | sourcer les ouvertures de sortie bloquées du replay v2 | 3 cotations sur 4 recoupées, ECA et SIVBQ sans cours probant, contreparties documentées | fait |
| 150 | `METH-019` | conserver les actions successeures et le cash après une sortie terminale | 34 tests, 3 intentions actions et cash résolues sur 6 305, ECA reste bloquant, mode candidat | fait |
| 151 | `METH-020` | comparer largeur et tampon de rotation à coûts comparables | lot fiabilité ci-dessous | à faire |
| 152 | `DATA-059` | sceller la preuve de reprise et de contrôle des prix de novembre | 33 observations contemporaines concordantes, préfixe EODHD conservé, reconstruction SEC tracée et limites documentées | fait |
| 153 | `REPLAY-019` | nommer la gate réelle dans l'audit des acquisitions rejetées | 20 tests, rejet initial du 25 novembre correctement attribué aux fondamentaux, 44 fichiers de preuve | fait |
| 154 | `DATA-060` | mesurer les membres-mois sans cours sur la fenêtre comparable | 2 328 clés sans cours après quarantaine, même ensemble témoin/candidat, parité des 89 953 clés H06 | fait |
| 155 | `DATA-061` | isoler la cause OKTA de refus fondamental après conservation SEC | export strict isolé reproduit cinq rejets par ajouts historiques, zéro suppression sur OKTA, différentiel complet attendu | fait |
| 156 | `DATA-062` | rapprocher les séances WBD dans les vintages bruts d'octobre | 21 séances marquées non résolues dès le RAW, cinq preuves hashées, aucun prix imputé | fait |
| 157 | `DATA-063` | évaluer les sources d'ouverture ECA du 1er mars 2019 | identité SEC, deux cotations de recoupement, preuve NYSE encore requise pour le replay strict | fait |
| 158 | `DATA-064` | rapprocher les écarts historiques de l'export SEC cumulatif de novembre | quinze Parquet scellés, cinq compteurs reproduits et trois cas RAW caractérisés | fait |
| 159 | `DATA-065` | préserver la mesure SEC des actions en circulation dans l'export strict | 10 tests et sonde AAPL, ABBV et MCK sur deux RAW, aucune moyenne diluée projetée | fait |
| 160 | `DATA-066` | lier la lignée SEC du résultat au fait trimestriel sélectionné | 24 tests, 140 lignées MCK rétablies sur le RAW d'octobre, faits consolidés identiques | fait |
| 161 | `DATA-067` | attribuer les écarts EPS entre extraction, alignement et export | preuve SEC APTV, 35 périodes, 14 dates qui varient sous permutation et 7 284 matchs à clarifier | fait |
| 162 | `DATA-068` | conserver les lignées SEC du candidat lorsque la revue bloque l'export | essai OKTA refusé, 455 lignes fondamentales et 32 EPS relues et hashées | fait |
| 163 | `DATA-069` | préserver le grain économique du compte de résultat exporté vers Legacy | 13 tests, AAP et MCK sur RAW scellés, 23 lignes anciennes invariantes à l’ajout du Q4 | fait |
| 164 | `DATA-070` | prouver la période et la disponibilité de l'EPS SEC au calendrier | 40 tests de source, projection vérifiée, sonde 39 978 EPS initiaux et cas APTV | fait |
| 165 | `DATA-071` | récupérer l'EPS trimestriel du contexte courant du 10-K | régression et APTV réel 1,03 au dépôt de 2017, export strict isolé vérifié | fait |
| 166 | `DATA-072` | rapprocher la disponibilité des actions en circulation et du bilan Legacy | deux régressions ciblées, preuve AAPL/AMP/DASH, date et autres champs préservés | fait |
| 167 | `DATA-073` | rapprocher la lignée des actions en circulation et la sélection fiscale | 20 tests et 62 lignées MCK rétablies sur le RAW d'octobre, mêmes faits consolidés | fait |
| 168 | `QUAL-022` | mettre à jour la collecte et le catalogue après les régressions SEC | 705 cas collectés, 46 tests SEC et 49 tests CI verts, inventaires validés | fait |
| 169 | `QUAL-023` | réconcilier les inventaires après les correctifs de disponibilité SEC | 714 cas collectés, 97 tests ciblés puis 19 après isolation, 49 tests CI et inventaires verts | fait |
| 170 | `METH-021` | isoler l'effet du classement Boosting à allocation Legacy constante | 182 mois, 906 substitutions, CAGR net 25,72 % contre 26,69 %, attribution réconciliée et HTML canonique | fait |
| 171 | `METH-022` | comparer Ridge, CNN et LSTM sur des séquences de marché | 16 folds, 89 453 scores par modèle, 13 225 ordres appariés, replay strict refusé avec journal | fait |
| 172 | `DATA-074` | qualifier la rentabilité brute connue à la décision depuis les dépôts SEC scellés | contrat et calcul testés, 0 ratio justifiable sur 122 376 clés, reçu du refus | fait |
| 173 | `METH-023` | isoler l'apport de la rentabilité brute aux modèles de séquence | attend les contextes annuels et identités historiques de `DATA-075` | bloqué |
| 174 | `DATA-075` | sceller les contextes annuels SEC versionnés par accession | GrossProfit, Assets, date de connaissance et identité d'émetteur vérifiables sur la grille | à faire |
| 175 | `METH-024` | isoler les signaux prix des modèles de séquence | 16 folds, 89 453 scores par modèle, clés et cibles identiques, 13 ouvertures et 18 sorties manquantes documentées | fait |
| 176 | `METH-025` | rejouer les ordres prix seul avec le cash résiduel et des sorties documentées | 182 mois par bras, 13 achats en cash et 18 sorties traitées, double rejeu réconcilié et HTML canonique | fait |
| 177 | `DATA-076` | sceller les données du rejeu de décembre et les cours du 4 décembre | 503 membres, SPY, 265 cotations historiques restaurées, snapshot réparé validé sur neuf fichiers | fait |
| 178 | `REPLAY-020` | rejouer les stratégies classiques jusqu’à novembre et préparer l’entrée du 7 décembre | 184 mois, 13 séries, 12 paniers, HTML complet et dernier panier rapproché | fait |
| 179 | `REPORT-035` | rendre le rapport complet autonome et montrer toutes les stratégies par défaut | sept versions dans un HTML, 13 séries par défaut, parité sur 18 fenêtres et QA Chromium hors connexion, intégration validée le 27 décembre | fait |
| 180 | `REPLAY-021` | reconstituer le portefeuille 2026 à la clôture du 24 décembre | contrôle des sources, rejeu des 12 stratégies, comparaison quotidienne à SPY et paniers mensuels | fait |
| 181 | `METH-026` | optimiser la sélection de plusieurs stratégies au niveau des titres | union dédoublonnée, poids bornés, contrôle temporel, tests et sortie du moteur commun | fait |
| 182 | `REPLAY-022` | mesurer l’effet de la pondération sur la sélection Legacy et Boosting | historique aligné, frais, comparaison aux poids sources et égaux, HTML canonique | fait |
| 183 | `CODE-023` | sécuriser les corrélations des poches | dates identiques, benchmark nommé et tests de régression | fait |
| 184 | `DOC-024` | cartographier les dépendances du moteur | lecteurs, anciennes interfaces et limites vérifiés sur les sources | fait |
| 185 | `CODE-024` | regrouper les compositions de poches | interfaces historiques conservées, parité des grilles et du mix | fait |
| 186 | `METH-029` | partager les corrélations brutes et actives | calcul commun sur rendements alignés, matrices contrôlées et parité des diagnostics | fait |
| 187 | `METH-027` | rendre interchangeables les règles de pondération | aucun poids Max Sharpe modifié, calendrier et bornes vérifiés | fait |
| 188 | `METH-028` | paramétrer les sources et leurs poids | poids ancrés au mélange initial, trois sources testées, parité à deux sources | fait |
| 189 | `METH-030` | mesurer et pénaliser la concentration par titre | HHI, nombre effectif et pénalité quadratique testés | fait |
| 190 | `METH-031` | pénaliser les paires fortement corrélées | seuil positif, diagonale exclue et convexité testés | fait |
| 191 | `METH-032` | mesurer la redondance des écarts au SPY | référence explicite et séparation des deux pénalités vérifiées | fait |
| 192 | `METH-033` | pondérer la sélection en limitant les risques de concentration | optimisation proche des poids sources, plafond, causalité et replis testés | fait |
| 193 | `REPLAY-023` | évaluer séparément les pénalités de diversification | 184 mois communs, frais et parité des témoins, HTML complet et preuve datée | fait |
| 194 | `CODE-025` | synchroniser les inventaires après réorganisation | graphe des imports et limite de 20 fichiers validés sur le code publié | fait |
| 195 | `CODE-026` | exposer le plafond individuel du comparatif à l’appel | même limite pour Sharpe et les cinq variantes, défaut à 10 %, tests de propagation et de refus | fait |
| 196 | `GIT-003` | formaliser la publication de chaque demande de réalisation | règle commune aux agents, au guide et au standard, liens vérifiés | fait |
| 197 | `GIT-004` | bloquer localement un commit sans tâche unique | comparer le sujet et le trailer Git à la transition indexée vers fait | fait |
| 198 | `GIT-005` | contrôler chaque commit transmis à GitHub | vérifier les plages poussées et proposées, sans requalifier le passé | fait |
| 199 | `GIT-006` | vérifier la publication avant le compte rendu | signaler tâche absente, modifications locales et écart de publication | fait |
| 200 | `GIT-007` | adapter le contrôle Git au journal des tâches terminées | couverture des deux formats, index, migrations, doublons et clôture distante | fait |
| 201 | `DOC-025` | séparer les priorités ouvertes du journal d’activité | 16 tâches ouvertes préservées, archive réversible et correspondance des commits vérifiée | à faire |
| 202 | `DOC-026` | retracer les grandes étapes techniques | lier chaque étape aux tâches et aux sources suivies | à faire |
| 203 | `DOC-027` | expliquer les décisions structurantes | relier chaque choix à sa raison et aux conséquences pour le code | à faire |
| 204 | `DOC-028` | guider la reprise sur un clone ou un poste configuré | tester la procédure sans données et détailler les prérequis locaux | à faire |
| 205 | `DOC-029` | aligner la procédure mensuelle sur la résolution de la source officielle | vérifier le chemin par défaut, isoler les exemples historiques SEC et les replays | à faire |
| 206 | `DOC-030` | aligner les contrats du rapport et du moteur de portefeuille | contrôler les chemins actifs et la frontière entre le navigateur et Python | à faire |
| 207 | `DOC-031` | organiser la prise en main en quinze minutes | contrôler la navigation, les liens et la reprise sur un clone propre | à faire |

### Passation et suivi d’activité

Les vérifications portent sur Git, les liens et les contrats. Ce lot ne change
aucune méthode économique, donnée ni priorité métier.

- `GIT-007` — Contrôle de publication et tests Git. Aucun changement de priorité. Retour au lecteur historique avant migration.
- `DOC-025` — Roadmap, journal, archive et guide Git. Aucun changement de statut métier. Reconstituer la vue depuis le cliché et le journal.
- `DOC-026` — Architecture et index. Vérifier la chronologie par Git. Retour à la carte seule.
- `DOC-027` — Architecture et index. Comparer les contrats au code. Retour aux contrats individuels.
- `DOC-028` — Procédures et liens, sans exécution de production. Retour aux commandes existantes.
- `DOC-029` — Runbook et index des données. Revue du code et tests ciblés. Retour à la procédure précédente.
- `DOC-030` — Documentation portefeuille et reporting. Vérifier les lecteurs, sans changer le moteur. Retour aux documents précédents.
- `DOC-031` — Entrées du dépôt et README de tests. Retour au parcours antérieur.

### Moteur de portefeuille et diversification

Les critères et validations sont ceux du tableau. Les changements restent hors
production, sans modification des sélections historiques ni des données publiées.

- `CODE-023` — portfolio/daily et ses tests. Parité sur entrées valides. Retour possible en choisissant de restaurer le calcul pour les seuls calendriers déjà validés.
- `DOC-024` — carte d’architecture. Parité sur entrées valides. Retour possible en choisissant de consulter la carte antérieure.
- `CODE-024` — portfolio/composition et façades. Parité sur entrées valides. Retour possible en choisissant de reprendre les implémentations avant extraction.
- `METH-029` — portfolio/risk, composition et tests. Parité sur entrées valides. Retour possible en choisissant de reprendre le calcul local.
- `METH-027` — optimizers et contrat de décision. Parité sur entrées valides. Retour possible en choisissant de conserver la règle Max Sharpe.
- `METH-028` — sélection et témoins du rejeu. Parité sur entrées valides. Retour possible en choisissant de reprendre le mélange 50/50.
- `METH-030` — portfolio/risk. Règle de recherche. Retour possible en choisissant de désactiver la pénalité.
- `METH-031` — portfolio/risk. Règle de recherche. Retour possible en choisissant de mettre le coefficient brut à zéro.
- `METH-032` — portfolio/risk. Règle de recherche. Retour possible en choisissant de mettre le coefficient actif à zéro.
- `METH-033` — portfolio/optimizers. Règle de recherche. Retour possible en choisissant de utiliser la pondération initiale.
- `REPLAY-023` — expérience sur les sélections de REPLAY-021. Règle de recherche. Retour possible en choisissant de consulter REPLAY-022. [Preuve](docs/research/diversification_20261227.md).
- `CODE-025` — registres d’architecture. Parité sur entrées valides. Retour possible en choisissant de régénérer depuis la version précédente.
- `CODE-026` — API et commande de sélection de `REPLAY-023`. Vérifier les poids, le rapport et le manifeste sur données synthétiques. Les modèles et les témoins restent inchangés. Seul un argument explicite peut modifier les allocations de recherche. Omettre cet argument rétablit le protocole initial.

Une tâche `prêt à committer` est implémentée dans le worktree mais n'est pas
`faite` tant que son unique commit n'existe pas.

Transition achevée : les travaux `DOC-001` à `DOC-013` et `QUAL-001`, commencés
avant l'activation du contrat Git, ont été redécoupés puis committés sous leurs
identifiants propres. Aucun commit global de nettoyage ne les a absorbés.

Le lot de fiabilité ouvert le 24 août 2026 est exécuté : le diagnostic
`REPLAY-001` a été appliqué au refresh intégral `DATA-012`, puis les faux drifts
de provenance et les statuts de sources ont été durcis par `REPLAY-002/003`.
La fenêtre d'observation `DATA-010` reste inchangée jusqu'au 19 septembre 2026 ;
aucune archive physique ne sera déclenchée avant sa revue.

## 3. Règles de conduite

- Aucun résultat historique, fichier de données ou preuve de run n'est supprimé
  pendant le rangement.
- Inscrire toute réalisation demandée ici avant de la commencer. La demande
  couvre sa publication et les précisions qui restent dans son périmètre,
  sauf consigne contraire.
- Une tâche correspond à un commit. Son identifiant figure dans le sujet et
  dans le champ final `Roadmap-Task`. Pousser immédiatement sur `main` après
  validation et vérifier la publication. Justifier tout travail resté local.
- Le contrat complet de découpage, message, preuves et staging est
  [`docs/standards/git.md`](docs/standards/git.md).
- Une tâche ne passe à `fait` que dans son commit ; si elle est trop grosse pour
  un commit atomique, elle est divisée ici avant modification.
- Un déplacement est précédé d'un inventaire des lecteurs, commandes, liens et
  hashes concernés.
- Une modification d'organisation ne change pas en même temps la méthodologie
  ou les résultats économiques.
- Les migrations de données sont d'abord simulées, puis comparées par clés,
  valeurs et hashes avant promotion.
- Les dossiers actuels restent lisibles tant qu'un remplacement n'est pas
  démontré et documenté.

## 4. État des lieux au 20 août 2026

| Zone | Constat mesuré | Conséquence |
| --- | --- | --- |
| Bibliothèque | 134 fichiers Python ; 9 dépassent 1 000 lignes | responsabilités difficiles à isoler et à tester |
| Scripts | 114 fichiers Python ; 35 directement à la racine de `scripts/` ; 6 dépassent 1 000 lignes | les points d'entrée et la logique métier se confondent |
| Plus gros fichier | `src/alpharank/data/ingestion/orchestration.py`, 3 608 lignes | risque élevé pour toute modification d'ingestion |
| Imports | 35 fichiers modifient `sys.path` | le comportement dépend du dossier depuis lequel la commande est lancée |
| Gestion d'erreur | 4 `except:` nus et 104 captures générales de `Exception` dans `src/` et `scripts/` | des échecs peuvent être masqués ou mal expliqués |
| Sorties console | 580 appels à `print()` hors tests | journaux hétérogènes et difficiles à relier à un run |
| Tests | 93 fichiers `test_*.py` directement à la racine de `tests/` | aucun découpage visible par domaine ou niveau |
| Modules transverses | huit modules Python directement sous `src/alpharank/`, dont plusieurs suffixés `_v2` | propriété et durée de vie peu évidentes |
| Configurations | 16 fichiers JSON sans schéma commun déclaré | une faute de clé peut être découverte tardivement |
| Documentation | 33 fichiers Markdown sous `docs/` ; un catalogue de 3 899 lignes et un handoff de 1 107 lignes | état courant, journal et archives sont mélangés |
| README racine | 552 lignes avant cette passe | impossible d'obtenir une vue d'ensemble en cinq minutes |
| Données | 34 Go et trois générations de rangement concurrentes | impossible de savoir visuellement quelle branche est canonique |
| Résultats | 31 Go et 346 dossiers directement sous `outputs/` | recherche d'un run lente et conventions de nommage incohérentes |
| Qualité | Ruff et mypy sont déclarés en dépendances optionnelles mais non configurés | les règles ne sont ni partagées ni contrôlées |
| Dépendances | dépendances répétées dans `pyproject.toml`, `requirements.txt` et `environment.yml` | risque de dérive entre installations |
| Intégration continue | le seul workflow AlphaRank lance aussi une matrice dépendante du dépôt Portfolio | validation AlphaRank et contrôle inter-projets sont mélangés |

Ces nombres sont un diagnostic initial, pas un jugement fichier par fichier. Un
gros fichier n'est pas supprimé ou découpé uniquement parce qu'il est gros.

## 4 bis. État courant mesuré au 24 août 2026

| Contrôle canonique | État courant |
| --- | --- |
| Graphe Python maintenu | 194 modules de bibliothèque, 159 scripts, 353 fichiers de code et 152 points d'entrée actifs |
| Dossiers Python | 481 fichiers suivis dans 67 dossiers ; zéro dossier au-dessus du plafond de 20 et zéro dérogation |
| Tests | 125 fichiers, 479 cas collectés et exécutés, zéro échec ; la suite ne dépend plus d'un `outputs/` local |
| Configurations | 17 familles, 22 fichiers JSON et zéro erreur de schéma |
| Ruff | 276 alertes historiques restantes ; zéro `F821`, `F403` ou `F405`, et aucune nouvelle régression autorisée |
| Taille et complexité | 474 fichiers maintenus mesurés ; 349 dépassements historiques : 71 modules, 210 fonctions et 68 complexités, tous bloqués contre l'aggravation |
| Mypy strict | 32 modules couverts dans `alpharank.quality` et tout `alpharank.portfolio`, zéro erreur |
| Données | 35 emplacements, 279 arêtes statiques lecteur/emplacement et 162 arêtes de migration classées, zéro non classée |
| Interface | zéro dashboard applicatif AlphaRank ; Portfolio possède l'interface interactive, AlphaRank conserve seulement les rapports d'audit statiques |

Ces nombres proviennent des inventaires versionnés sous `docs/architecture/`,
de la baseline de taille sous `configs/quality/` et des commandes de validation,
pas d'une recopie de l'état des lieux initial.

## 5. Cible lisible

```text
racine       onboarding, normes et roadmaps
docs/        documentation courante, recherche puis archives séparées
src/         logique Python réutilisable
scripts/     commandes minces regroupées par usage
tests/       tests classés par niveau et domaine
configs/     décisions versionnées
data/        raw -> stg -> def -> mart, puis snapshots immuables
outputs/     runs indexés par famille et identifiant
logs/        journaux reliés aux identifiants de run
```

La carte détaillée se trouve dans
[`docs/architecture/repository_map.md`](docs/architecture/repository_map.md).

## 6. Lot DOC — rendre le dépôt compréhensible

| ID | Action | Statut | Preuve attendue |
| --- | --- | --- | --- |
| `DOC-001` | inventorier tout le dépôt et mesurer les zones de confusion | fait | état des lieux ci-dessus, relevé le 2026-08-20 |
| `DOC-002` | écrire un point d'entrée unique pour les normes de développement | fait | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| `DOC-003` | réduire le README racine à un onboarding de cinq minutes | fait | parcours court et ancien README archivé |
| `DOC-004` | placer les rapports datés, le handoff et les anciennes pages dans `docs/archive/` | fait | rapports, handoff et pages historiques classés et indexés |
| `DOC-005` | rendre le registre méthodologique visible à la racine sans perdre son historique | fait | registre détaillé conservé à la racine et pointeur historique maintenu |
| `DOC-006` | documenter la réalité et la cible des données | fait | carte du dépôt, cycle de vie et pointeur de snapshot documentés |
| `DOC-007` | supprimer le premier doublon de rôle entre `AGENT.md` et `AGENTS.md` sans perdre le guide historique | fait | ancien guide singulier archivé |
| `DOC-008` | vérifier tous les README locaux et liens | fait | validateur documentaire et test de structure verts |
| `DOC-009` | découper le catalogue Boosting en synthèse courante et journaux datés | fait | synthèse de 98 lignes, quatre journaux et reconstruction SHA-256 exacte |
| `DOC-010` | retirer les chemins documentaires de la logique des tests avant le classement final par thème | fait | découverte par contenu et ancien pointeur méthodologique supprimé |
| `DOC-011` | formaliser le standard Python détaillé | fait | règles et checklist dans `docs/standards/python.md` |
| `DOC-012` | formaliser le standard data détaillé | fait | contrats et checklist dans `docs/standards/data.md` |
| `DOC-013` | formaliser l'organisation cible et les dépendances autorisées | fait | règles dans `docs/standards/repository.md` |
| `DOC-014` | consolider les instructions agents dans le seul fichier réellement chargé | fait | `AGENTS.md` court, ancien contenu archivé, `AGENT.md` simple pointeur |
| `DOC-015` | formaliser le contrat Git tâche/commit/preuves | fait | `docs/standards/git.md` et liens normatifs |
| `DOC-016` | clarifier roadmap maître et registre méthodologique | fait | une seule liste de priorités actives, historique intégral conservé |
| `DOC-017` | supprimer le pointeur singulier `AGENT.md` après audit de ses lecteurs | fait | aucun lecteur actif, `AGENTS.md` seule source normative, ancien guide conservé dans l'archive |
| `DOC-018` | ouvrir le lot de qualité résiduelle après audit du commit propre et du worktree | fait | onze tâches ordonnées, chacune isolée par son identifiant et son commit |
| `DOC-019` | rafraîchir les compteurs de configurations, tests, code et dossiers après le lot | fait | état courant séparé du diagnostic initial, inventaires canoniques régénérés et 479 tests verts |
| `DOC-020` | formaliser l'invariant refresh, replay et attribution du drift | fait | règle inscrite dans les normes agents/développement, contrat canonique indexé et tâches d'exécution séparées |
| `DOC-021` | publier dans le site le guide complet des méthodes et de leurs pseudo-codes | fait | projection site synchronisée depuis `docs/site_repository_guide.md`, six tableaux et neuf pseudo-codes rendus ; statut des variantes, cas SATS et proposition de diversification explicités |
| `DOC-022` | réaligner l'inventaire data sur les lecteurs suivis et les volumes observés le 29 août | fait | 35 emplacements, 288 arêtes lecteur/emplacement, déplacements de lecteurs reflétés, volumes observés rafraîchis et validateur vert |

`DOC-010` a retiré des tests les chemins documentaires historiques. Les contrats
restent directement sous `docs/` pour leurs lecteurs humains et liens publics ;
un classement ultérieur exigera son propre inventaire de lecteurs.

## 7. Lot GIT — publier une histoire lisible en continu

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `GIT-001` | travailler sur `main`, pousser chaque commit et préserver l'ancien `main` sous `main-save` | fait | `main-save` = `c1113ab…`, `main` intégré par fast-forward, publication immédiate inscrite dans les documents normatifs |
| `GIT-002` | versionner et publier la preuve de chaque refresh, replay, backtest ou run de production important | fait | les artefacts lourds restent ignorés mais une tâche, une preuve canonique, ses hashes, son commit et son push deviennent obligatoires |
| `GIT-003` | formaliser la publication de chaque demande de réalisation | fait | Docs Git et accueil. Contrôler les consignes et les liens, y compris les exceptions de lecture seule. Revenir au texte précédent en cas d’ambiguïté. |
| `GIT-004` | bloquer localement un commit sans tâche unique | fait | Contrôle commit-msg, tests sur dépôts temporaires et inventaires. Vérifier les doublons et les messages mal formés. Le chemin local des hooks peut être rétabli. |
| `GIT-005` | contrôler chaque commit transmis à GitHub | fait | Hook pre-push et CI du dépôt. Tester un lot mixte, les bornes et les événements GitHub. Retirer les appels de contrôle de plage pour revenir au contrôle local seul. |
| `GIT-006` | vérifier la publication avant le compte rendu | fait | Contrôle de clôture en lecture seule. Simuler un dépôt distant et des fichiers oubliés. Retour au contrôle manuel par Git si nécessaire. |

Le lot de publication ne touche ni aux méthodes de portefeuille ni aux données.
Les travaux tiers, les sorties locales et l’historique existant sont préservés.

## 8. Lot QUAL — rendre les normes contrôlables

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `QUAL-001` | activer les choix de `CONTRIBUTING.md` pour le nouveau code et les nouvelles données | fait | standard version 1 documenté et indexé |
| `QUAL-002` | configurer Ruff dans `pyproject.toml` sans reformater le dépôt | fait | configuration partagée et commandes ciblées documentées |
| `QUAL-003` | établir une baseline des alertes et empêcher seulement les nouvelles régressions | fait | baseline Ruff déterministe, rapport reproductible et CI différentielle |
| `QUAL-004` | activer le typage progressivement par package | fait | périmètre Mypy strict explicite, initialisé sur `alpharank.quality` et exécuté en CI |
| `QUAL-005` | classer les tests en unitaires, intégration, replay, réseau et production | fait | politique ordonnée, marqueurs automatiques et cinq commandes séparées |
| `QUAL-006` | ajouter les contrôles de documentation, lint et tests ciblés en CI | fait | six groupes CI appelables par la même commande locale |
| `QUAL-007` | choisir `pyproject.toml` comme source des dépendances et générer ou vérifier les autres fichiers | fait | vues pip et Conda déterministes, vérifiées dans la gate statique |
| `QUAL-008` | rendre la CI AlphaRank autonome et isoler le contrôle Portfolio dans un job inter-projets explicite | fait | job `alpharank` autonome et job `portfolio-integration` séparé |
| `QUAL-009` | définir et valider un schéma versionné pour chaque famille de configuration JSON | fait | 17 familles et 21 fichiers contrôlés récursivement avant les tests |
| `QUAL-010` | corriger la gate CI pour un checkout sans artefacts locaux | fait | `--group ci` statique et 48 tests ciblés verts depuis un dépôt temporaire propre |
| `QUAL-011` | supprimer en priorité `F821`, `F403` et `F405` de la baseline Ruff | fait | zéro `F821`, `F403` ou `F405` ; branches multihorizon, service EODHD et refresh de référence couvertes |
| `QUAL-012` | rendre la suite Pytest complète autonome dans un checkout sans `outputs/` locaux | fait | fixtures synthétiques à la place des `outputs/` locaux et 479 tests verts sans masquage |
| `QUAL-013` | mesurer taille de module, longueur de fonction et complexité puis bloquer toute régression | fait | baseline versionnée sur 800/250/80/10 et gate différentielle sans exception implicite |
| `QUAL-014` | étendre Mypy strict au prochain package métier compatible | fait | package `alpharank.portfolio` entier ajouté, zéro erreur et périmètre verrouillé par test |
| `QUAL-015` | enregistrer la politique de transition ticker dans le registre des schémas JSON | fait | famille `price_ticker_transition_policy`, schéma strict récursif, 18 familles et 23 fichiers classés sans ambiguïté |
| `QUAL-016` | rendre `nightly_ingestion.py --help` strictement sans effet | à faire | l'aide retourne zéro sans réseau, lock, statut ni fichier créé ; test de non-régression sur les quatre catégories d'effet |

## 9. Lot CODE — découper sans changer les résultats

Priorité donnée aux composants de production et d'ingestion, pas aux fichiers
les plus faciles à déplacer.

| ID | Action | Statut | Contrôle obligatoire |
| --- | --- | --- | --- |
| `CODE-001` | cartographier les appels entre scripts et bibliothèque | fait | inventaire versionné des entrées actives, imports, commandes et lecteurs inverses |
| `CODE-002` | retirer les 35 injections de `sys.path` | fait | zéro injection restante et commandes représentatives exécutables hors dépôt |
| `CODE-003` | découper `data/open_source/ingestion.py` par étape du pipeline | fait | orchestration, schémas, prix et référentiels séparés ; 63 tests de caractérisation verts |
| `CODE-004` | alléger `scripts/run_legacy.py` en déplaçant la logique testable dans `src/` | fait | commande ramenée à moins de 350 lignes, moteur et hash de provenance sous `src/` |
| `CODE-005` | découper `strategy/legacy.py` par agrégation, sélection et artefacts | fait | façades inchangées et sorties économiques caractérisées à l'identique |
| `CODE-006` | découper `governance.py` par contrat de validation | fait | façade stable, six propriétaires documentés et 13 refus/messages inchangés |
| `CODE-007` | séparer calcul et rendu dans les dashboards de plus de 1 000 lignes | fait | deux scripts suivis sous 1 000 lignes, calculs et HTML testés séparément |
| `CODE-008` | centraliser les commandes de comparaison aujourd'hui dupliquées | fait | grilles temporelles et années de départ déléguées au moteur économique partagé |
| `CODE-009` | remplacer les captures générales et `print()` par des erreurs et journaux explicites | fait | zéro `print()` bibliothèque, zéro capture nue ou générale hors frontière journalisée ; contexte de run structuré |
| `CODE-010` | déplacer les scripts réellement obsolètes après audit des lecteurs | fait | sept scripts archivés avec hashes et zéro lecteur actif ; candidat SEC encore lu conservé |
| `CODE-011` | attribuer ou déplacer les modules transverses `*_v2`, gouvernance et replay dans des packages nommés | fait | six implémentations sous `replay/`, façades compatibles et registre d'API ; gouvernance attribuée |
| `CODE-012` | déplacer la construction testable du replay commun depuis le script public vers `src/alpharank/replay/` | fait | script ramené à une façade de 54 lignes, API publique testée et Top 5/10 natifs caractérisés sans changement de sélection |
| `CODE-013` | rendre la comparaison des dates prix compatible avec Polars 2 | fait | les dates texte et natives sont normalisées explicitement avant la recherche de clés manquantes ; le test qui reproduisait l'arrêt du nightly du 31 octobre repasse au vert |
| `CODE-014` | rendre la gate prix compatible avec Polars 2 | fait | toutes les dates de la gate de mouvements extrêmes et de réparation des splits passent par une normalisation ISO explicite ; les quinze tests de qualité prix sont verts |
| `CODE-015` | rendre les trajets data et replay compatibles avec Polars 2 | fait | prix, fraîcheur, calendrier SEC, fondamentaux Legacy et exécution acceptent les dates natives ou ISO ; les tests fonctionnels passent |
| `CODE-016` | préserver les dates natives du seed EODHD sous Polars 2 | fait | le seed accepte séparément les dates natives et les chaînes ISO sans produire de clés nulles ou de faux doublons |
| `CODE-017` | restaurer le calendrier benchmark sous Polars 2 | fait | le cutoff et les rendements mensuels SPY acceptent les dates natives et les chaînes ISO avec un résultat identique |
| `CODE-018` | normaliser les dates aux frontières Legacy et Boosting | fait | les packages de modèle à dates ISO sont convertis une fois au chargement avant toute transformation des deux trajectoires |
| `CODE-019` | normaliser les dates dans le calcul partagé des rendements | fait | les rendements journaliers et mensuels acceptent les dates natives ou ISO sous Polars 2 avant le replay commun |

Chaque découpage commence par un test de caractérisation. Aucune valeur de
portefeuille, de KPI ou de sélection ne doit changer dans ce lot.

### Détail de `CODE-013`

- **Objectif** : restaurer le refresh complet après le retrait par Polars 2 de
  la conversion directe d'une chaîne vers `Date`.
- **Périmètre** : normalisation des deux colonnes de date comparées par la gate
  de complétude Yahoo et test de caractérisation existant.
- **Hors périmètre** : valeurs prix, sélection DEF, politique de révision,
  portefeuille, dépendances ou publication d'un snapshot.
- **Acceptation** : une lignée validée dont `date` est une chaîne ISO et une
  lignée déjà typée `Date` produisent les mêmes clés ; le scénario qui échouait
  avec Polars 2 répare bien les observations absentes.
- **Validations** : 30 tests d'intégration prix verts, Ruff et documentation
  verts ; format et taille inspectés, avec seulement des écarts préexistants
  hors diff dans des modules non touchés.
- **Impact** : compatibilité runtime uniquement ; aucun impact économique ou
  data et aucun changement des règles de sélection.
- **Rollback** : revenir au cast direct si le runtime Polars revient à une
  version qui l'accepte ; les RAW du run arrêté restent conservés.

### Détail de `CODE-014`

- **Objectif** : restaurer la gate des mouvements extrêmes après le retrait par
  Polars 2 de la conversion directe d'une chaîne vers `Date`.
- **Périmètre** : dates des prix, clés de revue, registre des mouvements revus
  et événements de split dans `price_quality.py`.
- **Hors périmètre** : seuil de 40 %, bornes de revue, prix, réconciliation,
  politiques de publication ou portefeuille.
- **Acceptation** : les entrées `Date` et chaîne ISO restent équivalentes ; les
  mouvements, revues et réparations de splits conservent leurs résultats.
- **Validations** : quinze tests de qualité prix verts, Ruff, documentation et
  liens Markdown ; aucun seuil ni résultat économique modifié.
- **Impact** : compatibilité runtime uniquement ; aucun impact économique ou
  data.
- **Rollback** : revenir aux conversions directes avec un runtime Polars
  compatible ; les deux acquisitions arrêtées restent des preuves immuables.

### Détail de `CODE-015`

- **Objectif** : restaurer les trajets data et replay après le retrait par
  Polars 2 de la conversion directe d'une chaîne vers `Date`.
- **Périmètre** : gates prix, seed EODHD, preuves de run, alignement benchmark,
  fraîcheur, calendrier SEC, normalisation des exports Legacy, calcul des
  fondamentaux et scénarios d'exécution.
- **Hors périmètre** : valeurs, seuils, clés, politique de lignée, sélection
  DEF, historique publié ou portefeuille.
- **Acceptation** : chaque frontière accepte indifféremment une date native ou
  une chaîne ISO et produit les mêmes clés et valeurs.
- **Validations** : 205 tests d'intégration data et 558 tests fonctionnels
  verts, deux contrôles d'inventaire préexistants exclus ; Ruff, documentation
  et liens Markdown verts ; scénarios mixtes couverts.
- **Impact** : compatibilité runtime uniquement ; aucun impact économique ou
  data.
- **Rollback** : revenir aux conversions directes avec un runtime compatible ;
  les RAW arrêtés restent conservés et non promus.

### Détail de `CODE-016`

- **Objectif** : corriger la régression introduite par `CODE-015` lorsque le
  seed EODHD porte déjà un type temporel natif.
- **Périmètre** : normalisation de la seule colonne `date` du seed et test
  paramétré sur `Datetime` et chaîne ISO.
- **Hors périmètre** : valeurs prix, politique de seed, réconciliation Yahoo,
  contrôles de publication ou portefeuille.
- **Acceptation** : les deux représentations produisent les mêmes dates ISO,
  sans null ni faux doublon de clé `(ticker, date)`.
- **Validations** : tests prix ciblés et fonctionnels, Ruff, documentation et
  liens Markdown.
- **Impact** : compatibilité runtime uniquement ; aucun prix ni résultat
  économique ne change.
- **Rollback** : revenir au traitement uniforme si Polars rétablit une
  conversion identique pour les types texte et temporels.

### Détail de `CODE-017`

- **Objectif** : restaurer le replay Legacy arrêté avant calcul par une date
  SPY textuelle sous Polars 2.
- **Périmètre** : cutoff de complétude et agrégation mensuelle du benchmark,
  avec test paramétré sur dates natives et chaînes ISO.
- **Hors périmètre** : prix, convention total return, portefeuille, scores ou
  paramètres de stratégie.
- **Acceptation** : les deux représentations produisent le même cutoff et les
  mêmes mois sans conversion directe texte vers `Date`.
- **Validations** : tests benchmark et fonctionnels, Ruff, documentation et
  liens Markdown.
- **Impact** : compatibilité runtime uniquement ; aucun résultat économique ne
  change.
- **Rollback** : revenir au cast uniforme avec un runtime qui le supporte.

### Détail de `CODE-018`

- **Objectif** : empêcher toute nouvelle conversion directe `String -> Date`
  pendant les trajectoires Legacy et Boosting sous Polars 2.
- **Périmètre** : utilitaire de normalisation typée et frontières de chargement
  des packages Legacy et backtest/Boosting.
- **Hors périmètre** : valeurs, sources, calendriers, features, sélection,
  portefeuille ou scripts historiques non appelés par ces trajectoires.
- **Acceptation** : chaque date ISO du snapshot est convertie une seule fois au
  chargement ; les dates déjà natives restent identiques ; les transformations
  aval ne reçoivent plus de chaînes.
- **Validations** : test paramétré natif/ISO, tests Legacy/Boosting et suite
  fonctionnelle, Ruff, documentation et liens Markdown.
- **Impact** : schéma runtime uniquement ; aucune date ni valeur économique ne
  change.
- **Rollback** : retirer la normalisation de frontière avec un runtime qui
  restaure le cast direct.

### Détail de `CODE-019`

- **Objectif** : restaurer le replay commun arrêté par une date prix textuelle
  sous Polars 2 après les replays Legacy et Boosting réussis.
- **Périmètre** : calculs partagés de rendements journaliers et mensuels, avec
  un test de non-régression sur chaînes ISO.
- **Hors périmètre** : prix, rendements sources, sélection, poids, coûts ou
  paramètres des modèles.
- **Acceptation** : les dates ISO sont normalisées avant les calculs et les
  rendements simples attendus restent identiques.
- **Validations** : test ciblé, suite portefeuille/replay, Ruff, documentation
  et liens Markdown.
- **Impact** : compatibilité runtime uniquement ; aucune valeur économique ne
  change.
- **Rollback** : revenir au cast uniforme avec un runtime qui le supporte.

## 10. Lot CODEORG — empêcher les dossiers Python de redevenir des piles

Le plafond porte sur les fichiers directement présents dans un dossier : un
sous-package n'est acceptable que s'il possède une responsabilité et une
frontière de dépendance compréhensibles. Aucun résultat data ou économique ne
change dans ce lot.

| ID | Action | Statut | Contrôle obligatoire |
| --- | --- | --- | --- |
| `CODEORG-001` | fixer le plafond à 20 fichiers `.py`, dérogation uniquement approuvée par le propriétaire, et inventorier les violations courantes | fait | politique versionnée, validateur testé ; 481 fichiers dans 67 dossiers, zéro violation et zéro dérogation |
| `CODEORG-002` | répartir `src/alpharank/data` et l'empilement `data/open_source` selon contrats, sources, entrepôt, lignée, qualité et publication | fait | 48 déplacements inventoriés ; dossiers data entre 4 et 13 modules, collecte complète et tests data verts, aucun calcul modifié |
| `CODEORG-003` | répartir la racine des scripts, `scripts/open_source` et `scripts/experiments` par usage durable | fait | 90 implémentations déplacées et 32 façades stables inventoriées ; racines à 15, 19 et 16 fichiers avec le worktree courant ; 6 commandes exécutées hors dépôt, 32 façades importées et 26 tests ciblés verts |
| `CODEORG-006` | restaurer le mode exécutable de `build_sec_output_package_with_backfill.py` après son déplacement | fait | contenu inchangé, mode indexé `100755`, compilation et chargement hors dépôt validés sans lancer la publication |
| `CODEORG-004` | répartir `tests/unit` et `tests/integration` par domaine miroir | fait | 100 déplacements ; signatures identiques pour 339 tests et 1 105 assertions ; collecte de 465 scénarios sans retrait, les 3 ajouts provenant de CODEORG-001/003 ; zéro dossier au-dessus du plafond |
| `CODEORG-005` | activer le contrôle bloquant dans la gate statique | fait | gate `--enforce-limit` verte sur 481 fichiers et 67 dossiers, zéro violation, zéro exception et 48 tests CI ciblés verts |
| `CODEORG-007` | retirer d'AlphaRank le dashboard interactif et conserver seulement calculs, contrats et artefacts machine-lisibles | fait | quatre propriétaires applicatifs et deux tests dédiés retirés ; rapports d'audit statiques conservés, Portfolio déclaré propriétaire de l'interface et inventaires régénérés |

## 11. Lot TEST — rendre les preuves navigables

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `TESTORG-001` | cataloguer les tests par domaine, niveau, réseau et durée | fait | catalogue courant : 125 fichiers et 479 cas verts, sans dépendance implicite à des artefacts locaux |
| `TESTORG-002` | créer une arborescence `unit`, `integration`, `replay` et `production` sans changer la découverte Pytest | fait | 419 identifiants canoniques identiques avant/après ; réseau isolé sous `integration/network` |
| `TESTORG-003` | découper les deux fichiers de tests de plus de 1 000 lignes | fait | 42 scénarios et 127 assertions préservés bit à bit au niveau AST ; aucun module de test au-dessus de 1 000 lignes |
| `TESTORG-004` | centraliser uniquement les fixtures réellement partagées | fait | une seule fixture racine isole le contexte de run entre suites ; helpers métier et fixtures Pytest restent locaux ou natifs |

## 12. Lot DATA — converger sans retélécharger ni perdre une révision

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `DATA-001` | figer le dictionnaire des emplacements actuels et de leurs lecteurs | fait | 35 fichiers/packages, 58 références statiques et 279 arêtes lecteur-emplacement dans un inventaire machine-lisible |
| `DATA-002` | déclarer `warehouse/raw` comme cible de toutes les sources brutes, EODHD inclus | fait | huit fournisseurs ont une racine RAW unique, des datasets déclarés et des contrats communs de reçu/manifeste |
| `DATA-003` | enregistrer chaque téléchargement par reçu et hash ; réutiliser le payload s'il est identique | fait | reçu immuable par tentative, échecs inclus ; objet adressé par SHA-256 et manifeste fournisseur vérifié |
| `DATA-004` | normaliser uniquement dans `stg` | fait | contrat STG sans priorité ni sélection ; conflits fournisseur conservés comme observations distinctes |
| `DATA-005` | rendre `def` responsable du choix de valeur et de sa provenance | fait | règle versionnée, cutoff causal, reçu choisi et motif explicite pour chaque clé résolue ou non |
| `DATA-006` | construire les entrées AlphaRank uniquement depuis `mart` | fait | Legacy résout par défaut un mart canonique ; neuf hashes DEF, mart et snapshot source sont identiques |
| `DATA-007` | définir le snapshot comme publication immuable du mart, pas comme couche concurrente | fait | publication par référence sans copie, inventaire exhaustif hashé et pointeur atomique validé |
| `DATA-008` | migrer les racines historiques par référence/hash avant toute copie | fait | 18 racines, 13 979 fichiers et 31,75 Go référencés par SHA-256 ; zéro téléchargement et zéro copie |
| `DATA-009` | basculer les lecteurs un par un vers les emplacements canoniques | fait | 162 arêtes lecteur/emplacement classées, zéro non classée ; 10 chemins ancien/MART comparés par SHA-256, deux entrées par défaut basculées |
| `DATA-010` | rendre les anciennes racines en lecture seule puis les archiver | fait | gel contractuel de 18 racines, observation 2026-08-20 au 2026-09-19, archive par référence et retour arrière hashé |
| `DATA-011` | étendre le bridge ticker/CIK historique et fournir une reconstruction SEC candidate | fait | bridge versionné porté à 75 identités dont 67 ajouts audités ; candidat hashé et bloqué, fallback filing-level tracé, snapshot courant inchangé et tests de réutilisation de symbole |
| `DATA-012` | retélécharger les sources rafraîchissables, reconstruire un candidat sans promotion et rejouer Legacy puis Boosting | fait | bootstrap `20260824_214818` bloqué avant fondamentaux sur 44 révisions Yahoo ; chaque source classée ; snapshot inchangé puis 7 994 holdings Legacy, 88 948 prédictions Boosting et 6 395 holdings communs reproduits sans drift matériel |
| `DATA-013` | versionner et publier la preuve du refresh et des deux replays exécutés le 25 août 2026 | fait | run `20260825_001501` bloqué avant fondamentaux sur 45 révisions Yahoo ; snapshot `9a2058c9…425ad` inchangé, Legacy et Boosting recalculés puis cinq étages comparés sans position ni poids modifié |
| `DATA-014` | séparer l'acquisition de la décision de publication pour qu'une révision prix ne coupe plus SEC et les fallbacks | fait | la gate prix est appliquée après toutes les sources déclarées ; `acquisition_status.json` distingue téléchargement, échec fournisseur et quarantaine avant toute publication |
| `DATA-015` | empêcher un refresh Yahoo de recopier ou d'écraser l'historique prix validé | fait | l'observation fournisseur reste dans l'archive RAW différentielle ; le canonique conserve chaque clé validée et ajoute seulement les dates nouvelles via leurs rendements ancrés ; diagnostic et cause de non-remplacement sont persistés |
| `DATA-016` | limiter la gate des mouvements prix aux nouvelles clés canoniques et différer sa décision jusqu'à la publication | fait | smoke réel sur le run `20260826_224908` : 2 500 nouvelles clés contrôlées avec leur ancre, zéro anomalie et aucun des 76 mouvements anciens requalifié ; gate combinée appliquée après acquisition ; 500 tests et gates statiques/documentaires verts |
| `DATA-017` | rafraîchir toutes les sources au 27 août 2026 et expliquer le drift des deux backtests | fait | acquisition `20260827_070654` complète jusqu'à la séance du 26 août ; contrôle same-code puis ablation prix/SEC : le candidat SEC suffit à faire entrer `CVC.US` au rang 8 du Top 10 Boosting de juillet 2016 ; replay commun bloqué, rapport `16608074…f014`, aucune promotion |
| `DATA-018` | borner le transport SimFin et reprendre en IPv4 quand IPv6 reste bloqué | fait | connexion et lecture bornées ; un échec initial est retenté une fois en IPv4, puis classé explicitement sans bloquer indéfiniment l'ingestion ; archive installée atomiquement et tests de non-régression verts |
| `DATA-019` | autoriser l'ancre DEF conservée pour prolonger un ticker dont le payload frais commence après la dernière séance validée | fait | l'ancre garde son ancien `ingestion_run_id`, seules les dates nouvelles sont ajoutées et auditées ; test de non-régression fidèle au blocage EQR/AVB du 27 août |
| `DATA-020` | enregistrer la fusion AVB/EQR et reconstruire l'univers S&P courant avant le refresh prix | fait | l'événement officiel du 18 août retire AVB, ajoute RDDT, renomme EQR en VMRK et conserve séparément la contrepartie actionnaire AVB ; aucun symbole n'est prolongé comme s'il désignait le même titre ; 504 tests et gates documentaires verts |
| `DATA-021` | qualifier le mouvement RDDT du 30 octobre 2024 sans relâcher la gate prix | fait | hausse de 41,97 % bornée aux deux prix observés et reliée aux résultats T3 officiels publiés après la clôture précédente ; toute autre valeur reste bloquante et test de non-régression vert |
| `DATA-022` | republier un run entièrement acquis après revue sans retélécharger les mêmes sources | fait | commande dédiée sans client réseau, package candidat lié par hash au statut, au contrat, à la gate originale et au registre de revue ; ancien script ramené de 336 à 109 lignes, aucune régression de taille/complexité, 27 tests ciblés et 48 gates CI verts |
| `DATA-023` | reproduire la réconciliation canonique lors d'une republication différée | fait | la republication conserve chaque rendement historique validé, ajoute uniquement les nouveaux rendements et lie par hash les preuves de réconciliation ; 11 tests ciblés, lint et package réel sans réseau verts |
| `DATA-024` | transmettre les arguments de la façade CLI du package SEC | fait | la commande publique parse désormais les chemins et options avant d'appeler l'implémentation ; `--help` est couvert hors du dépôt, 5 tests ciblés, lint et docs verts, sans changement des transformations SEC |
| `DATA-025` | auditer un refresh dont le replay commun échoue sur une gate | fait | snapshot, Legacy et signaux Boosting restent comparés ; la raison exacte reçoit le statut `common_replay_blocked`, aucune table commune n'est inventée et la promotion reste interdite ; 11 tests ciblés, lint et docs verts |
| `DATA-026` | séparer les identifiants de données des paramètres dans la comparaison de provenance | fait | les hashes d'entrée restent comparés comme données sans créer un faux drift de configuration ; les politiques, seeds, code et runtime conservent leurs contrôles indépendants ; 11 tests ciblés, lint et docs verts |
| `DATA-027` | produire un explorateur SEC autonome par entreprise depuis un run RAW explicite | fait | run `20260827_070654` : 824 sociétés et 638 809 lignes SEC ; rapport `d8285970…20be`, payload `959a922c…8961` ; versions, quarters, lignes brutes, statuts et six hashes sources visibles ; tests, JavaScript, lint, plafond de dossier et docs verts ; gate de taille globale encore rouge sur un fichier non modifié |
| `DATA-028` | versionner les quatre événements terminaux révélés par le replay sans fondamentaux | fait | registre différentiel v2 lié par hash au v1 ; RX, TSS, TWTR et ABMD bloqués uniquement après leur dernière séance primaire ; quatre pièces SEC refetchées au même SHA-256, sans valoriser une contrepartie actionnaire ni réintroduire un facteur fondamental |
| `DATA-029` | prolonger un ancien ticker depuis les rendements d'un alias fournisseur de la même sécurité | fait | 24 séances SATS dérivées des rendements ECHO, zéro ligne antérieure modifiée et zéro valeur manuelle ; package réel et snapshot `1e6d5367…842a9` reconstruits sans réseau, 21 tests ciblés et validations documentaires verts |
| `DATA-030` | construire un candidat complet depuis les acquisitions du 8 septembre | fait | run complet `20260908_002341` réutilisé sans réseau ; 503/503 membres ; prix et SEC frais au 4 septembre ; composition `446f06e0…` validée sans déplacer `latest.json` ; preuve dans `docs/research/data_refresh_candidate_20260908.md` |
| `DATA-031` | appliquer au benchmark SPY le registre de rendements déjà imposé aux actions | fait | 5 441 lignes SPY validées identiques ; 12 séances ajoutées jusqu'au 4 septembre ; manifeste réel `7371506d…9d623`, audit hashé et test de niveau réajusté fournisseur verts |
| `DATA-032` | valider l'identité SEC sur la date économique originale | fait | la ligne SNDK_OLD du 3 avril 2016 reste valide malgré sa projection Legacy au 30 juin ; composition technique sur le RAW retenu et test de non-régression verts |
| `DATA-033` | rejouer tout le delta SEC sur le dernier RAW point-in-time retenu | fait | 511 170 faits Companyfacts, 145 650 faits filing, 58 016 calendriers, 39 441 actuals et 1 652 références reconstruits ; snapshot composé `35f0244f…78421` vert et non promu |
| `DATA-034` | séparer lecture, contrôle daté, référence générale et déclaration de politique | fait | la gate d'identité repasse sous le plafond bloquant de 80 lignes sans modifier ses entrées, sorties ou contrôles |
| `DATA-035` | reconstruire l'univers S&P officiel de septembre et octobre 2026 | fait | événements officiels du 21 septembre, 1er octobre et 6 octobre versionnés ; snapshots mensuels à 503 titres, audit et 9 tests verts |
| `DATA-037` | distinguer les clés EODHD déjà publiées des nouvelles sorties d'univers | fait | 1 200 483 clés EODHD canoniques protégées, zéro manque/transition/révision canonique sur le run réel ; 21 tests verts et quatre alertes BE correctement maintenues |
| `DATA-038` | qualifier les quatre mouvements extrêmes BE du nouveau membre S&P | fait | quatre séances bornées aux niveaux RAW exacts, clôtures non ajustées identiques, volumes et contexte public sourcés ; toute autre valeur reste bloquante |
| `DATA-036` | télécharger et composer le candidat data complet au 8 octobre 2026 | fait | run réseau complet `20261008_072222`, prix et SPY au 7 octobre, SEC complet cumulatif, composition `eac32074…e1fe6` validée et non promue avant `REPLAY-010` |
| `DATA-040` | recomposer le candidat complet après ajout des passerelles de maturité | fait | run réseau `20261008_095842`, 503 actifs et cinq sortants récents, prix au 7 octobre, rebuild SEC déterministe et composition `dbaac67b…e598` laissée non promue avant `REPLAY-010` |
| `DATA-041` | figer la première observation de la frontière prix non publiée | à faire | les séances déjà observées par un candidat antérieur sont rejouées à l'identique malgré une micro-révision fournisseur ; le RAW révisé reste archivé et l'audit WDC d'août redevient exact |
| `DATA-042` | enregistrer la continuité officielle PSKY vers SKYD | fait | le snapshot d'octobre contient SKYD et non PSKY à compter du 6 octobre ; la source SEC, le temps de connaissance et la continuité de symbole sont versionnés et testés |
| `DATA-043` | télécharger et composer le candidat data du 24 octobre | fait | run `20261024_140104`, 503 membres frais au 23 octobre, composition `c340a9b4…8b7e` validée et non promue avant `REPLAY-012` |
| `DATA-044` | télécharger et composer le candidat data du 31 octobre | fait | run `20261031_151756`, 503 membres et SPY frais au 30 octobre, composition `e0e6045a…ef95a` validée et non promue avant le replay dédié |
| `DATA-045` | bloquer l'entrée impossible dans ANDV après sa dernière séance | fait | le registre v3 source le Form 8-K SEC du 1er octobre 2018 et exclut uniquement l'ordre formé après la dernière séance du 28 septembre, sans inventer de rendement |
| `DATA-046` | publier un historique sectoriel point-in-time depuis les observations RAW | fait | release `6c9a228b…abb9c` : 10 389 observations, 4 863 acceptées, 653 tickers ; 502/503 membres courants couverts, temps conservateur, inconnus retenus en rejet et hashes dans le manifeste |
| `DATA-047` | reconstruire les secteurs historiques depuis les SIC des dépôts annuels SEC | fait | release `55fbc0c5…da84` : 11 486 classifications, 754 tickers, zéro identité non résolue ; 183/183 mois Boosting disposent d'au moins cinq secteurs, 97,81 % des candidats natifs sont classés et les manques restent exclus sans backfill courant |
| `DATA-048` | auditer les dernières observations après rachat et la contrepartie actionnaire | à faire | rapprocher NLSN/ABMD puis les autres fins de série ; ne pas inventer de CVR, cash, titre successeur ni cours quotidien, et ne jamais réécrire la baseline publiée |
| `DATA-049` | enregistrer le remplacement KVUE par OKTA effectif le 4 novembre | fait | huit tests et 27 configs verts ; 228 559 lignes historiques inchangées, novembre à 503 membres et registre `e5db75f0…c095` ; annonce primaire du 30 octobre |
| `DATA-050` | acquérir les sources fraîches et composer le candidat du 23 novembre | bloqué | reconstitution au 20 depuis le reçu complet du 25, prix contrôlés, cinq tables SEC refusées, revue DATA-064 |
| `DATA-051` | remplacer les dictionnaires de lignes RAW par des opérations colonnaires | fait | 60 tests ciblés verts ; 73 vintages et 2 781 482 lignes reconstruits, hash `5eeed64e…9d93` inchangé ; compaction Arrow et recherches bornées au vintage, zéro archive réécrite |
| `DATA-076` | sceller le candidat mensuel réparé et les cotations du vendredi | fait | 265 cotations d’archive reprises, révision KVUE sourcée, 503 prix membres plus SPY, neuf fichiers validés |

### Détail de `DATA-051`

- **Périmètre** : reconstruction et différentiel de l'archive RAW, traitement
  colonnaire sans dictionnaires Python contenant des millions de lignes.
- **Hors périmètre** : migration ou suppression d'archives, changement de prix,
  de hashes logiques, de politique data ou de méthode d'investissement.
- **Acceptation** : les archives v1 existantes se reconstruisent avec les mêmes
  données et hashes ; inserts, mises à jour, disparitions, restaurations et
  corruption restent contrôlés. Les contenus inchangés ne sont pas dupliqués.
- **Validations** : régression préalable, fixtures historiques, tests RAW et
  ingestion, mesure mémoire sur une vraie archive en lecture seule, docs/liens.
- **Impact/rollback** : aucun changement économique ; anciens fichiers intacts,
  récupération transactionnelle normale avant la reprise de `DATA-050`.

Preuve : [`data_refresh_replay_20261123.md`](docs/research/data_refresh_replay_20261123.md).
Le contrôle réel finit en 385 s, pic RSS de 4 154 802 176 octets sur ce Mac.
La reprise d'acquisition reste distincte : environ 350 Mio libres ne suffisent
pas aux nouvelles données et aux apprentissages ; aucun succès n'est revendiqué
pour `DATA-050`, `REPLAY-015` ou `REPORT-033`.

### Détail de `DATA-076`

- **Objectif** : sceller les données observables de décembre pour le rejeu
  mensuel et l’évaluation du panier à la dernière clôture.
- **Périmètre** : univers aux dates effectives, cours du 1er et du 4 décembre,
  continuité des cours des sortants et qualification du paquet SEC accepté.
- **Acceptation et preuve** : [sources, refus, hashes et contrôles](docs/research/data_refresh_replay_20261206.md).
- **Impact** : compositions candidates isolées, éligibilité à la promotion non évaluée.
- **Rollback** : écarter les nouveaux reçus du rejeu et sélectionner le pointeur
  scellé antérieur pour reproduire son historique.

### Détail de `DATA-049`

- **Périmètre** : registre annuel des événements S&P, tests de membership daté,
  runbook et preuve canonique ; annonce S&P du 30 octobre 2026.
- **Hors périmètre** : contrepartie de rachat KVUE, score, prix ou réécriture
  d'une observation publiée.
- **Acceptation** : OKTA remplace KVUE à compter du 4 novembre, connaissance
  conservatrice à la fin du 30 octobre ; les membres avant effet et les anciens
  événements restent identiques. Registre versionné par commit/hash.
- **Validations** : régression préalable, membership exact avant/après effet,
  schéma de config, documentation/liens ; snapshot mensuel novembre audité.
- **Impact/rollback** : nouveaux univers uniquement à partir de l'effet sourcé ;
  les anciennes releases restent immuables et peuvent être rejouées.

### Détail de `DATA-050`

La [preuve de reprise DATA-059](docs/research/data_refresh_replay_20261123.md#reconstitution-hors-réseau-au-cutoff-du-20-novembre) couvre les prix et le RAW cumulatif. La gate SEC stricte et la composition constituent les étapes restantes de DATA-050.

- **Périmètre** : acquisition complète depuis 2005, reçus/deltas RAW, packages
  prix et SEC et composition candidate ; racine de travail datée 20261123.
- **Hors périmètre** : suppression d'archives, écrasement de snapshots,
  contournement de gate, promotion automatique et ordre de bourse.
- **Acceptation** : baseline publiée et dernier candidat utilisé figés avant
  réseau, verrou/processus et transaction interrompue inspectés, espace disque
  suivi, téléchargements réseau frais et statut de chaque source ; prix bornés
  au vendredi 20 novembre, aucune information postérieure dans les signaux.
- **Validations** : hashes/fraîcheur/identité, révisions et conservation des
  préfixes, provenance SEC-only et manifeste candidat. Toute impossibilité
  d'acquisition ou de composition reste explicitement non réussie.
- **Impact/rollback** : nouvelle version candidate uniquement ; aucun déplacement
  de `data/model_inputs/manifests/latest.json` avant les contrôles requis.

### Détail de `DATA-065`

- **Périmètre** : projection Legacy du package SEC-only strict pour
  `US_share` et `commonStockSharesOutstanding`. Régression sur deux mesures
  SEC concurrentes du même dépôt et contrôle sur les RAW réels.
- **Hors périmètre** : dérivation EPS, exports hybrides, données et snapshots
  existants, composition et promotion.
- **Acceptation** : seule la mesure `outstanding_shares` entre dans la
  projection. Si elle manque, la moyenne diluée ne remplit pas le trou.
- **Impact et rollback** : nouveau candidat et revue historique exigés.
  Les candidats précédents restent disponibles sous leurs manifestes.

### Détail de `DATA-066`

- **Périmètre** : sélection de la lignée consolidée du chiffre d'affaires et
  du résultat net pour le même fait SEC retenu.
- **Hors périmètre** : définition du trimestre, projection Legacy civile,
  dérivation de dates de disponibilité et publication.
- **Acceptation** : source, valeur, période et dépôt de la lignée concordent
  avec le fait effectivement consolidé, même si l'ordre des entrées change.
- **Impact et rollback** : vérifier l'export réel sur un sous-univers générique
  et conserver les versions antérieures pour la revue inter-vintages.

### Détail de `DATA-070`

- **Périmètre** : package SEC-only strict et projection de son EPS dans
  les sorties Legacy. Le calendrier et les faits gardent leur propre date.
- **Hors périmètre** : extraction de contextes ou d'accessions absents,
  comportements hybrides, approbation historique et publication.
- **Acceptation** : une valeur ne change pas de période et sa date de
  disponibilité ne précède pas le fait source. Un EPS dérivé exige deux
  composantes du même trimestre, disponibles au plus tardif des dépôts.
  L'heure reste inconnue quand la lignée ne permet pas de la prouver.
- **Validation et rollback** : régression APTV et test de mutation future,
  compte des manques et parité hybride. Les packages précédents permettent
  de reproduire les méthodes historiques.

### Détail de `DATA-069`

- **Périmètre** : le compte de résultat du package SEC-only strict conserve
  sa vraie date de fin de période. La lignée rattache les valeurs au même
  trimestre économique et retient le plus tardif des dépôts utilisés.
- **Hors périmètre** : sa lecture dans le mode fondamental expérimental,
  dont l'agrégation civile avant cutoff reste suivie par `DATA-056`.
  Le chemin hybride conserve sa projection historique.
- **Validation et rollback** : test de collision AAP et de mutation
  d'une période ultérieure, sonde sur les RAW existants et contrôle des
  lecteurs. Les packages précédents restent scellés.

### Détail de `DATA-072`

- **Périmètre** : rapprochement des actions et du bilan dans le package
  SEC-only strict, à période égale et avec les dates de dépôt prouvées.
- **Acceptation** : une quantité connue après le dépôt du bilan ne remplit
  pas cette ligne. Les autres valeurs gardent leur date initiale. La
  quantité reste conservée comme fait SEC avec sa date dans la lignée.
- **Hors périmètre et rollback** : série d'actions à disponibilité propre
  dans le moteur fondamental, projection hybride et publication. Le retour
  au profil historique utilise ses artefacts scellés.

### Détail de `DATA-048`

- **Origine/périmètre** : `REPORT-028` distingue les trous de cours des sorties
  économiques. NLSN reste valorisé à 27,98 dans le mensuel scellé alors que le
  registre revu source 28 USD ; ABMD conserve 381,02 sans contrepartie complète
  du cash/CVR. Auditer les champs de résolution et les lignes plates après
  l'événement, puis proposer une politique sourcée distincte.
- **Acceptation** : identité, dates d'effet et de connaissance, contreparties,
  prix non ajusté/ajusté et CVR non négociable distingués ; aucun zéro arbitraire
  pour le CVR ni liquidation au dernier cours présentée comme un fait observé.
  Le diagnostic, les hypothèses nécessitant un choix et le drift économique
  sont explicites avant une éventuelle correction de données.
- **Validations/impact** : preuve primaire et tests d'événement ; toute correction
  ultérieure crée un candidat/overlay et les replays requis, sans effacer les
  anciens snapshots, prix, positions ou rendements.
- **Rollback** : garder les références publiées et leurs hashes ; aucun nouveau
  candidat n'est promu par le repli mensuel de reporting.

Aucune suppression physique de données n'est autorisée par ce lot. Une éventuelle
politique de rétention fera l'objet d'une décision séparée après mesure des
doublons exacts et preuve de récupération.

### Détail de `DATA-047`

- **Objectif** : rendre la contrainte sectorielle testable sur tout l'historique
  Boosting sans utiliser une classification actuelle pour une décision passée.
- **Périmètre** : en-têtes des dépôts annuels SEC, archive RAW à reçus et objets
  hashés, taxonomie SIC versionnée, intervalles ticker/CIK et release DEF.
- **Hors périmètre** : modifier les scores, les rendements, les modèles, les
  snapshots de production ou promouvoir une allocation sectorielle.
- **Acceptation** : chaque secteur porte accession, SIC, URL, hash du payload,
  instant d'acceptation et identité ; aucune ligne n'est disponible avant le
  dépôt et les identités ambiguës restent absentes ou rejetées.
- **Validations** : parseur d'en-tête, taxonomie, identité réutilisée, mutation
  future, déterminisme de release, couverture réelle du replay, Ruff et docs.
- **Impact** : nouvelle donnée DEF candidate ; aucun portefeuille ni résultat
  historique n'est modifié dans cette tâche.
- **Rollback** : ignorer la nouvelle release ; la release `DATA-046`, les RAW
  antérieurs et tous les pointeurs publiés restent inchangés.

### Détail de `DATA-027`

- **Objectif** : filtrer une société et auditer tous ses faits SEC téléchargés,
  avec graphiques fiscaux trimestriels et preuve ligne à ligne.
- **Périmètre** : six Parquet SEC/référentiel, statut d'acquisition, générateur
  statique, tests et contrat SEC.
- **Hors périmètre** : sélection DEF, package modèle, prix, Portfolio et
  promotion de `latest.json`.
- **Acceptation** : run RAW obligatoire, toutes les versions conservées, HTML
  autonome sans asset réseau, filtre société, export CSV et manifeste hashé.
- **Validations** : tests unitaires du payload et des refus, syntaxe JavaScript,
  Ruff, seuils Python et validation documentaire.
- **Impact** : aucun changement data ou économique ; nouvelle vue d'audit
  régénérable sur des fichiers immuables.
- **Rollback** : revenir au générateur précédent ; aucun dataset ni pointeur
  n'est modifié par la commande.

### Détail de `DATA-029`

- **Objectif** : récupérer les séances SATS présentes sous la clé fournisseur
  ECHO sans saisir un prix ou un rendement et sans fusionner leurs anciens
  historiques homonymes.
- **Périmètre** : registre versionné, contrôle de cinq rendements communs et de
  l'ancre du 24 avril, extension du 25 avril au 31 mai, lignée, manifeste,
  publication prix et tests.
- **Hors périmètre** : modification d'une ligne déjà publiée, fusion globale de
  SATS/ECHO, changement du calendrier de l'univers ou promotion d'un snapshot.
- **Acceptation** : même CIK et CUSIP inchangé sourcés ; anciennes clés
  identiques ; chaque nouvelle ligne dérivée du rendement quotidien ECHO depuis
  l'ancre SATS ; zéro valeur manuelle ; overlay idempotent et hashé.
- **Validations** : 21 tests du recouvrement, du refus, de l'idempotence, de la
  réconciliation et de la composition ; package et snapshot réels reconstruits
  sans réseau ; Ruff et documentation verts ; aucune nouvelle dette Python, la
  gate globale restant rouge sur deux fichiers non modifiés.
- **Impact** : les observations fin avril et mai deviennent calculables sous
  SATS ; l'impact sur les signaux et portefeuilles reste inconnu avant
  `REPLAY-006`.
- **Rollback** : omettre le nouveau package ; le snapshot précédent reste
  immuable et résolvable par son manifeste.

### Détail de `DATA-030`

- **Objectif** : construire au 8 septembre 2026 un candidat data complet et
  immuable à partir de toutes les acquisitions fraîches, sans perdre une
  révision ni publier avant le replay historique.
- **Périmètre** : calendrier S&P de septembre, acquisition complète du run
  `20260908_002341`, packages prix et SEC, composition MART, snapshot candidat,
  manifestes, hashes, contrôles de fraîcheur et preuve datée.
- **Hors périmètre** : déplacement de `data/model_inputs/manifests/latest.json`,
  calcul Legacy/Boosting, comparaison économique ou suppression d'anciens runs.
- **Acceptation** : l'univers de septembre est identique à l'univers téléchargé
  ou toute différence est explicitée ; chaque source a un statut ; le candidat
  passe ses gates data et reste non promu, ou le motif bloquant exact est
  conservé sans masquer le téléchargement.
- **Validations** : 503/503 membres actifs présents ; zéro ancienne ligne prix
  modifiée et zéro clé retirée ; gates prix, mouvement, identité et fraîcheur
  vertes ; révisions SEC conservées avec revue explicite ; neuf fichiers du
  snapshot validés ; contrôles documentaires verts.
- **Impact** : nouvelle version candidate append-only ; aucune donnée publiée
  ni portefeuille historique n'est modifié dans cette tâche.
- **Rollback** : ignorer le candidat et conserver le pointeur canonique actuel ;
  les acquisitions et anciennes publications restent immuables.

### Détail de `DATA-031`

- **Objectif** : empêcher les faibles réécritures Yahoo de SPY de modifier les
  cibles relatives et le réapprentissage historique de Boosting.
- **Périmètre** : package prix, benchmark validé précédent, extension par les
  rendements postérieurs à l'ancre, audit, manifeste, tests et runbook.
- **Hors périmètre** : correction volontaire d'un rendement SPY historique,
  prix des actions, univers S&P, modèles ou promotion du candidat.
- **Acceptation** : zéro ligne historique SPY modifiée ; chaque nouvelle séance
  est raccordée à l'ancre validée et conserve le rendement fournisseur.
- **Validations** : package réel depuis `20260908_002341`, 5 441 lignes du
  préfixe strictement égales et 12 rendements ajoutés sans null ; test de
  réajustement du niveau fournisseur, 20 tests ciblés, lint et contrôles
  documentaires.
- **Impact** : les prochains replays ne réapprennent plus sur du bruit d'arrondi
  du benchmark ; les niveaux publiés antérieurement restent immuables.
- **Rollback** : conserver le dernier package déjà publié ; aucune donnée
  existante n'est réécrite par cette nouvelle politique.

### Détail de `DATA-032`

- **Objectif** : empêcher la projection d'une date SEC vers une fin de trimestre
  Legacy de créer artificiellement une violation d'intervalle d'identité.
- **Périmètre** : contrôle de composition des fondamentaux et earnings SEC,
  lignée originale, test d'intégration et runbook.
- **Hors périmètre** : modification d'une observation SEC, intervalle de cotation,
  logique Legacy, prix ou promotion du candidat.
- **Acceptation** : les prix et compositions d'indice restent contrôlés sur leur
  date de marché ; les fondamentaux sont contrôlés sur leur `period_end` de
  lignée avant toute projection de compatibilité.
- **Validations** : test SNDK_OLD du 3 avril projeté au 30 juin, suite de
  composition, Ruff et contrôles documentaires verts ; composition technique
  du RAW retenu acceptée sans modifier la ligne source. Le candidat SEC frais
  et complet relève d'une tâche distincte.
- **Impact** : aucun changement de valeur ; une fausse gate de composition est
  retirée tout en conservant le contrôle strict des identités réutilisées.
- **Rollback** : rétablir le contrôle sur les exports Legacy, au prix du faux
  blocage documenté sur SNDK_OLD.

### Détail de `DATA-033`

- **Objectif** : construire un candidat SEC complet sans interpréter le dossier
  RAW d'un run, nécessairement différentiel, comme un snapshot autonome.
- **Périmètre** : roll-forward du dernier RAW point-in-time retenu avec les cinq
  tables du run du 8 septembre, clés de version, test unitaire, manifeste et
  preuve data du refresh.
- **Hors périmètre** : modification des valeurs téléchargées, activation des
  fondamentaux SEC dans Legacy ou promotion du pointeur `latest.json`.
- **Acceptation** : Companyfacts remplace uniquement les partitions de tickers
  effectivement rafraîchies en conservant leurs versions de filing ; filing,
  calendriers, actuals et référence générale sont upsertés avec leurs clés
  métier et `ingested_at` comme ordre explicite.
- **Validations** : deux tests unitaires et Ruff verts ; le package exporte 843
  références, 558 067 lignées financières et 56 492 lignées earnings ; la
  composition stricte valide neuf fichiers et les identités.
- **Impact** : le replay à venir voit les secteurs et l'historique SEC complet,
  tandis que toutes les révisions fournisseur restent visibles dans le candidat
  de diagnostic.
- **Rollback** : conserver le package RAW point-in-time du 16 août et le
  snapshot publié ; aucun pointeur de production n'est modifié par cette tâche.

### Détail de `DATA-034`

- **Objectif** : remettre la gate de composition modifiée par `DATA-032` sous
  le plafond absolu de 80 lignes par fonction.
- **Périmètre** : extraction des contrôles datés, de la référence générale et
  des déclarations de politique en fonctions atomiques dans le même module.
- **Hors périmètre** : changement de donnée, de politique d'identité, de
  manifeste ou de résultat économique.
- **Acceptation** : suite d'intégration inchangée verte et absence de régression
  de taille attribuable à `composed_snapshot.py`.
- **Validation** : sept tests de composition, Ruff et contrôle de taille Python.
- **Rollback** : rétablir le corps monolithique, sans effet attendu sur les
  sorties mais en restaurant la violation de standard.

### Détail de `DATA-035`

- **Objectif** : reconstruire l'univers S&P 500 jusqu'en octobre 2026 avant le
  nouveau téléchargement, à partir d'événements officiels connus et datés.
- **Périmètre** : registre 2026, six changements du 21 septembre, ajout de Vylor
  le 1er octobre, remplacement de Corteva et Warner Bros. Discovery par Twilio
  le 6 octobre, snapshots mensuels, audit HTML et test de non-régression.
- **Hors périmètre** : téléchargement prix/SEC, identité économique des
  spin-offs, modèle, portefeuille et promotion du snapshot.
- **Acceptation** : septembre contient BE, P et ILMN sans TAP, TTD ni BLDR ;
  octobre contient VYLR et TWLO sans CTVA ni WBD ; chaque mois conserve 503
  titres et chaque événement porte source, observation et date effective.
- **Validations** : neuf tests d'intégration et de schéma, refresh réel jusqu'au
  1er octobre, manifestes et rapport autonome, Ruff, schémas et documentation.
- **Impact** : les prochains téléchargements couvrent le véritable univers
  courant ; aucun signal ou portefeuille n'est produit dans cette tâche.
- **Rollback** : conserver les snapshots antérieurs et retirer ces événements ;
  aucune donnée fournisseur ni publication modèle n'est modifiée.

### Détail de `DATA-037`

- **Objectif** : supprimer les deux faux blocages révélés lorsque BLDR et WBD
  quittent l'univers sans affaiblir la protection de l'historique prix publié.
- **Périmètre** : portée des clés EODHD attendues, combinaison des gates
  fournisseur/canonique, normalisation des tickers de mouvements extrêmes,
  manifestes de contrôle et tests de non-régression.
- **Hors périmètre** : approbation des mouvements extrêmes BE, modification des
  prix, écrasement des révisions Yahoo et construction du snapshot d'octobre.
- **Acceptation** : toutes les clés EODHD déjà canoniques restent obligatoires ;
  un titre auparavant Yahoo ne reçoit pas rétroactivement des clés RAW ; une
  discontinuité fournisseur n'est résolue que si la réconciliation passe et que
  le candidat canonique n'en contient aucune ; la republication différée audite
  les mêmes symboles `.US` que le run initial.
- **Validations** : 21 tests ciblés, Ruff, schémas et documentation ; préflight
  réel des 3 745 807 lignes du run `20261008_072222`, gate de révision verte et
  gate extrême encore rouge sur exactement quatre mouvements BE.
- **Impact** : aucun rendement ni portefeuille ne change ; seule la décision de
  publication cesse de confondre RAW disponible et historique déjà publié.
- **Rollback** : restaurer la portée RAW globale et le faux blocage ; aucune
  donnée acquise ou publiée n'est modifiée.

### Détail de `DATA-038`

- **Objectif** : décider si les quatre mouvements BE détectés lors de son entrée
  dans l'univers sont des séances de marché réelles ou des ruptures d'échelle.
- **Périmètre** : RAW Yahoo du run `20261008_072222`, prix adjacents, OHLC,
  volumes, absence d'ajustement, annonces publiques, registre borné et test.
- **Hors périmètre** : modifier un prix, attribuer une cause unique aux séances
  de mars 2020, construire ou promouvoir le snapshot d'octobre.
- **Acceptation** : chaque approbation vise un unique couple `ticker,date` et
  des bornes étroites ; toute dérive de prix ou de rendement reste bloquante ;
  la preuve datée distingue observation de marché et interprétation.
- **Validations** : 15 tests du module prix, schéma de configuration, Ruff,
  documentation et republication différée du run réel : 5/5 mouvements
  approuvés dont quatre BE, zéro alerte non revue et gate globale verte.
- **Impact** : les quatre rendements BE sont éligibles comme observations de
  marché ; aucun historique déjà publié ni portefeuille n'est encore modifié.
- **Rollback** : retirer ces quatre événements du registre ; le run acquis et
  ses alertes RAW restent intacts et la publication redevient bloquée.

### Détail de `DATA-036`

- **Objectif** : retélécharger toutes les sources déclarées au 8 octobre 2026
  et produire un unique snapshot candidat immuable pour les deux méthodes.
- **Périmètre** : prix Yahoo, SPY, SEC submissions/Companyfacts/documents,
  fallbacks diagnostiques, RAW SEC cumulatif, packages prix/SEC et composition.
- **Hors périmètre** : déplacer `data/model_inputs/manifests/latest.json`,
  promouvoir le candidat ou conclure à la stabilité des portefeuilles.
- **Acceptation** : les 503 membres actifs et SPY vont au 7 octobre ; les
  anciennes clés prix restent identiques ; les versions SEC sont conservées ;
  les gates prix, identité, fraîcheur et composition passent.
- **Validations** : acquisition `20261008_072222`, cinq mouvements extrêmes
  revus, zéro révision canonique ou suppression de clé, snapshot de neuf
  fichiers revalidé et pointeur production byte-identique.
- **Impact** : candidat `eac32074…e1fe6` disponible pour Legacy et Boosting ;
  aucun portefeuille économique ni vérité de production ne change encore.
- **Rollback** : ignorer le pointeur candidat local et ses outputs ; la
  production reste sur `9a2058c9…25ad` sans opération de restauration.

### Détail de `DATA-039`

- **Objectif** : empêcher qu'un titre retiré de l'indice pendant le mois de
  détention perde son rendement avant le rééquilibrage suivant.
- **Périmètre** : univers de téléchargement prix, roll-forward canonique,
  registre de persistance, manifeste, tests et runbook.
- **Hors périmètre** : modifier une ancienne clé prix validée, contourner la
  gate de rendement censuré, changer les signaux ou promouvoir un snapshot.
- **Acceptation** : les retraits officiels effectifs pendant le mois courant ou
  précédent forment une passerelle de maturité distincte de l'univers actif ;
  leurs prix sont retéléchargés et réconciliés jusqu'au cutoff, puis redeviennent
  un historique inactif immuable hors de cette fenêtre.
- **Validations** : 131 tests ingestion/prix/publication verts ; baseline Ruff,
  documentation et liens Markdown verts ; registre de 556 tests régénéré. Le
  contrôle de taille ne relève aucune régression `DATA-039`, mais reste rouge
  sur deux dettes antérieures hors périmètre dans le reporting SEC. Le registre
  réel du 8 octobre sépare 503 actifs et cinq passerelles : `BLDR`, `CTVA`,
  `TAP`, `TTD`, `WBD`.
- **Impact** : les prochains candidats peuvent compléter le rendement du mois
  de sortie sans réécrire le passé ; aucun snapshot ni portefeuille publié ne
  change dans cette tâche de code.
- **Rollback** : retirer la passerelle de maturité ; les historiques déjà
  validés restent conservés mais les replays échouent à nouveau sur les
  rendements sélectionnés censurés des sortants récents.

### Détail de `DATA-040`

- **Objectif** : retélécharger toutes les sources après `DATA-039` et produire
  un candidat unique qui couvre les 503 membres actifs ainsi que les cinq
  sortants encore nécessaires à la maturité des portefeuilles.
- **Périmètre** : acquisition réseau complète, RAW immuable, réconciliation
  prix, rebuild SEC cumulatif, répétition de contrôle du package SEC et
  composition d'un snapshot candidat local.
- **Hors périmètre** : déplacer le pointeur de production, accepter une
  révision fondamentale historique ou conclure à la stabilité des
  portefeuilles avant `REPLAY-010`.
- **Acceptation** : prix et SPY jusqu'au 7 octobre ; 503 actifs et `BLDR`,
  `CTVA`, `TAP`, `TTD`, `WBD` observés ; zéro ancienne clé prix validée
  modifiée ou supprimée ; versions SEC conservées ; snapshot de neuf fichiers
  valide et pointeur de production inchangé.
- **Validations** : run `20261008_095842` en 54 min 30 s ; 508/508 historiques
  prix acquis sans échec ; 1 200 483 clés EODHD protégées ; cinq mouvements
  extrêmes approuvés ; deux builds SEC depuis le même RAW aux hashes de sortie
  identiques ; composition `dbaac67b…e598`.
- **Impact** : le candidat final remplace seulement le candidat local antérieur
  comme entrée de replay ; aucune donnée ni aucun portefeuille publié ne
  change. Les révisions SEC restent en revue explicite.
- **Rollback** : ignorer `candidate_latest.json` sous les outputs ; le pointeur
  canonique reste sur `9a2058c9…25ad`, sans restauration ni suppression.

### Détail de `DATA-041`

- **Objectif** : empêcher qu'une micro-révision fournisseur d'une séance déjà
  vue par un candidat antérieur change rétroactivement un portefeuille formé.
- **Périmètre** : registre de première observation des prix non encore promus,
  réconciliation canonique, provenance, test WDC d'août et runbook mensuel.
- **Hors périmètre** : supprimer ou masquer le nouveau RAW, arrondir les prix,
  modifier un arbre Boosting ou promouvoir le candidat du 8 octobre.
- **Acceptation** : le RAW conserve les deux vintages et leur différence ; le
  canonique rejoué réutilise la première valeur déjà observée pour chaque clé ;
  le portefeuille d'août repasse à 78/78 lignes et poids strictement identiques.
- **Validations** : test de non-régression synthétique, reconstruction réelle du
  candidat, replay same-date puis audit prix/SEC exhaustif.
- **Impact** : stabilité inter-vintages des décisions déjà formées, sans perte
  de preuve fournisseur ni changement d'une donnée de production publiée.
- **Rollback** : conserver le candidat et la production courants ; les RAW et
  audits restent immuables et permettent de reconstruire chaque politique.

### Détail de `DATA-042`

- **Objectif** : corriger l'univers courant après le transfert de cotation de
  Paramount Skydance et son changement officiel de symbole de `PSKY` vers
  `SKYD` le 6 octobre 2026.
- **Périmètre** : registre d'événements S&P 500, reconstruction mensuelle des
  constituants, test de non-régression et runbook mensuel.
- **Hors périmètre** : inventer des prix, relier deux titres distincts, modifier
  un portefeuille ou promouvoir un snapshot.
- **Acceptation** : l'événement est sourcé par le dépôt SEC du 2 octobre ; le
  snapshot d'octobre conserve 503 membres, contient `SKYD` et exclut `PSKY` ;
  les mois antérieurs restent inchangés.
- **Validations** : test écrit d'abord en échec puis sept tests d'intégration
  verts ; reconstruction sèche d'octobre à 503 membres avec l'événement
  appliqué ; Ruff, documentation et liens Markdown verts.
- **Impact** : le prochain refresh demande le symbole négocié `SKYD` au lieu de
  traiter à tort `PSKY` comme un membre courant devenu stale.
- **Rollback** : revenir au registre antérieur ; aucune donnée publiée ni aucun
  snapshot immuable n'est supprimé.

### Détail de `DATA-043`

- **Objectif** : rafraîchir toutes les sources au 24 octobre 2026 dans le bon
  ordre et produire un unique snapshot candidat pour les replays.
- **Périmètre** : reconstruction des 503 constituants, acquisition réseau
  complète, RAW immuable, réconciliation prix, rebuild SEC cumulatif,
  composition du snapshot et preuve datée.
- **Hors périmètre** : déplacer le pointeur de production, accepter un drift
  historique ou conclure sur les portefeuilles avant le replay dédié.
- **Acceptation** : chaque source reçoit un statut explicite ; SKYD est frais ;
  aucune ancienne clé validée n'est écrasée ; le candidat de neuf fichiers est
  vérifié et `latest.json` reste inchangé.
- **Validations** : acquisition de 49 min 24 s ; 503 membres et SPY au 23
  octobre ; zéro ancienne ligne prix modifiée ; sept exports SEC reproduits
  byte pour byte ; snapshot de neuf fichiers validé, documentation et liens
  Markdown verts.
- **Impact** : aucun portefeuille publié ne change dans cette tâche ; le
  candidat devient seulement l'entrée de `REPLAY-012`.
- **Rollback** : ignorer le candidat local ; conserver tous les RAW et audits
  immuables, sans modifier le pointeur canonique.

### Détail de `DATA-044`

- **Objectif** : rafraîchir toutes les sources disponibles au 31 octobre 2026
  et produire un snapshot candidat unique pour le calcul demandé.
- **Périmètre** : univers d'octobre, acquisition réseau complète, RAW immuable,
  réconciliation prix, rebuild SEC cumulatif, composition et preuve datée.
- **Hors périmètre** : déplacer le pointeur de production, accepter un drift
  historique, calculer la performance 50/50 ou promouvoir une stratégie.
- **Acceptation** : chaque source porte un statut ; les prix et SPY atteignent
  la dernière séance disponible ; les anciennes clés validées sont conservées ;
  les neuf fichiers du candidat sont hashés et validés.
- **Validations** : huit sources explicitement statuées ; 503 membres et SPY
  au 30 octobre ; zéro rendement historique validé modifié et zéro clé prix
  supprimée ; cumul SEC lié au parent immuable du 24 octobre ; snapshot de neuf
  fichiers validé, documentation et liens Markdown.
- **Impact** : nouveau candidat data seulement ; aucune publication ni décision
  de portefeuille avant le replay dédié.
- **Rollback** : ignorer le candidat local et conserver les RAW et manifestes
  immuables ; le pointeur canonique reste inchangé.

### Détail de `DATA-045`

- **Objectif** : empêcher le moteur commun de simuler un achat d'ANDV au début
  d'octobre 2018 alors que le titre avait cessé de coter avant l'ouverture du
  1er octobre.
- **Périmètre** : registre versionné des événements terminaux, provenance du
  Form 8-K SEC et gate d'entrée appliquée avant le classement final.
- **Hors périmètre** : valoriser l'élection cash/actions des actionnaires déjà
  investis, modifier les scores, les prix ou les autres événements terminaux.
- **Acceptation** : l'ordre impossible est bloqué à partir du mois de détention
  d'octobre 2018 ; aucune valeur de rendement n'est créée ou remplacée.
- **Validations** : hash de la source SEC revérifié, tests du registre et de la
  gate, replay commun réel, Ruff, documentation et liens Markdown.
- **Impact** : une ligne ANDV censurée ne peut plus entrer dans une variante
  Boosting ; les modèles et scores restent inchangés.
- **Rollback** : revenir au registre v2 rétablit le blocage fail-closed du
  replay commun plutôt qu'un rendement inventé.

### Détail de `DATA-046`

- **Objectif** : transformer les vintages secteur déjà téléchargées en une
  histoire point-in-time exploitable sans projeter la classification actuelle
  sur les décisions passées.
- **Périmètre** : contrat machine-lisible, normalisation de taxonomie, release
  DEF immuable, manifeste, rejets et commande de matérialisation.
- **Hors périmètre** : inventer une classification absente, backdater Yahoo ou
  SEC avant l'observation, modifier un snapshot publié ou une allocation.
- **Acceptation** : chaque ligne acceptée porte source, règle, temps de
  connaissance, fichier RAW et hash ; `Unknown` reste auditable mais
  inutilisable ; une reconstruction identique résout le même identifiant.
- **Validations** : tests unitaires de causalité/lignée/immutabilité, Ruff,
  release réelle `6c9a228b…abb9c` depuis 263 deltas conservés, 10 389 lignes
  lues, 4 863 acceptées, 5 526 inconnues retenues, 653 tickers acceptés et
  502/503 membres du dernier univers couverts ; validation documentaire et
  liens Markdown.
- **Impact** : nouvelle donnée DEF seulement ; aucune prédiction, position ou
  performance historique n'est modifiée dans ce ticket.
- **Rollback** : ignorer la release DEF ; les observations RAW et snapshots
  antérieurs restent inchangés.

### Détail de `CODE-020`

- **Objectif** : rendre la vue prix détaillée du rapport de replay compatible
  avec les dates ISO conservées dans les snapshots de production sous Polars 2.
- **Périmètre** : normalisation explicite de la colonne `date` avant le filtre
  mensuel et fixture de non-régression au même type que les données réelles.
- **Hors périmètre** : modifier les prix, les rendements, les portefeuilles ou
  la logique d'attribution des ablations.
- **Acceptation** : le rapport HTML/JSON du 31 octobre est généré depuis les
  quatre scénarios sans conversion stricte obsolète.
- **Validations** : tests ciblés du rapport d'attribution, Ruff, rapport réel,
  documentation et liens Markdown.
- **Impact** : présentation uniquement ; aucun résultat économique ne change.
- **Rollback** : revenir au filtre antérieur reproduit l'échec sur les dates
  texte et n'affecte pas les artefacts de replay en amont.

## 12 bis. Lot METH — preuves économiques complémentaires

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `METH-003` | exposer rendement excédentaire annualisé, tracking error, asymétrie et kurtosis dans le moteur commun | fait | formules centralisées dans `portfolio/performance.py`, cas sans benchmark et vide testés ; aucun rendement mensuel modifié |
| `METH-004` | filtrer les prédictions Boosting par l'éligibilité PE point-in-time de Legacy avant classement | fait | registre causal de 88 948 ticker-mois, variantes Top 5/10/15/20 natives et appariées sur le même snapshot, bootstrap de 50 000 tirages et aucune promotion de Boosting |
| `METH-005` | exposer une politique Legacy sans fondamentaux SEC sans la promouvoir avant replay strict | fait | `no_sec_fundamentals_v1` construit l'univers depuis prix et membership uniquement ; CLI, manifeste et provenance enregistrent le choix ; trois tests de contrat verts ; promotion traitée séparément par `REPLAY-005` |
| `METH-006` | rendre disponible un filtre causal de tendance avant le classement Boosting | fait | registre exact de 88 950 clés, dont 40 135 éligibles ; 16 replays OOS vérifiés par hash, majorité stricte orientée, couverture complète, CLI et artefacts ; cinq tests de politique, variante non promue et natif inchangé |
| `METH-007` | exécuter le replay commun de la variante Boosting filtrée par tendance | fait | Top 5/10 sur 180 mois : CAGR 23,63 %/21,95 %, mais IC bootstrap rendement et Sharpe traversent zéro ; essai Top 15/20 bloqué causalement sur le prix manquant de SATS ; dernier Top 10, hashes et statut non promu publiés |
| `METH-008` | construire une politique d'allocation Boosting complémentaire à Legacy | fait | option de recherche, exclusion au même mois, plafond facultatif causal et journal d'éligibilité ; sélection native identique et 915 positions complémentaires sans recouvrement |
| `METH-009` | rejouer le portefeuille combiné Legacy et poche Boosting complémentaire | à faire | poids de poche préenregistrés, même snapshot et même moteur ; mesure du nombre de titres, recouvrement, concentration, corrélation, risque, coûts et performance combinée sans exiger que Boosting batte Legacy seul |
| `METH-010` | ajouter une allocation Boosting Top 5 limitée à un titre par secteur | fait | secteurs résolus à la clôture réelle, inconnus exclus avant classement et audités, scores inchangés, mois bloqué sous cinq secteurs et invariance aux mutations futures testée |
| `METH-011` | valoriser les clôtures absentes avec un scénario explicite au dernier cours connu | fait | sept régressions ajoutées, 151 tests portefeuille/reporting verts ; conservation bornée au mois détenu, capital/compositions cohérents, mode strict inchangé et années non calculables non escamotées |

### Détail de `METH-011`

- **Objectif/périmètre** : moteur commun `portfolio/daily/` et tests ; scénario
  nommé `last_observed_mark_v1` demandé par le propriétaire pour calculer les
  rendements des paniers archivés malgré des clôtures absentes.
- **Hors périmètre** : acquisition, correction des prix/snapshots, contreparties
  terminales `DATA-048`, réapprentissage, sélection ou promotion de stratégie.
- **Acceptation** : seul le titre sans cours conserve sa dernière valorisation
  disponible depuis l'ancre du mois ; aucun cours futur, passage au cash ou CVR
  inventé. La reprise de cotation conserve tout son rattrapage. Aucun repli du
  benchmark ou d'une ancre absente. Le capital suit le rendement reconstitué,
  pas un saut vers l'ancien rendement mensuel ; les écarts sont journalisés.
  Les risques portent leur statut estimé et les années aux bornes manquantes
  ne sont pas silencieusement exclues des pires années/décomptes.
- **Validations** : régressions avant correction, tests de causalité/frais/
  capital/composition et contrôle ciblé de style, types et documentation.
- **Impact/rollback** : scénario de valorisation diagnostique, pas résultat
  observé ni cash récupérable ; le mode strict et les anciennes versions restent
  disponibles sans modification.

### Détail de `METH-006`

- **Objectif** : tester si le Boosting devient réellement trend-following lorsque
  son classement mensuel est limité aux titres dont une majorité stricte des
  signaux EMA relatifs causaux indique une tendance positive.
- **Périmètre** : registre ticker-mois construit depuis les paires gagnantes de
  chaque fold, filtre optionnel du replay commun, CLI, manifeste, tests et
  contrats méthodologiques.
- **Hors périmètre** : réapprentissage du modèle, nouvelle feature, lecture de
  SHAP ou de rendement futur pendant l'allocation, changement du profil public
  natif et promotion en production.
- **Acceptation** : chaque prédiction correspond exactement à une ligne du
  registre ; une paire manquante rend le titre inéligible ; les paires inversées
  conservent le bon sens économique ; la majorité est stricte et calculée avant
  le Top-N.
- **Validations** : tests de sens EMA, couverture, majorité, absence de
  dépendance aux cibles futures, CLI, Ruff, taille Python et documentation.
- **Impact** : nouvelle variante R&D explicite ; aucun score, univers natif,
  poids Legacy ou pointeur de production n'est modifié.
- **Rollback** : omettre l'option du replay ; les sorties natives restent
  identiques et la variante disparaît sans migration de donnée.

### Détail de `METH-007`

- **Objectif** : mesurer la variante sur tout l'historique commun puis figer sa
  performance, sa stabilité et son portefeuille le plus récent.
- **Périmètre** : tentative commune Top 5/10/15/20 puis replay exploitable
  Top 5/10 depuis le run sans SEC du 28 août 2026, rapport de preuve et mise à
  jour de la roadmap.
- **Hors périmètre** : tuning sur le résultat, modification des données, choix
  d'un autre snapshot ou remplacement du Boosting natif.
- **Acceptation** : code Git propre, mêmes 180 mois, snapshot, terminal gate,
  coûts et benchmark ; toute taille sélectionnant un rendement manquant
  s'arrête ; artefacts Top 5/10 hashés ; comparaison native/filtrée ; dernier
  Top 10 détaillé ; statut de promotion explicite.
- **Validations** : replay complet, manifeste, calendrier exact, absence de
  rendement censuré sélectionné, validations documentaires et Git.
- **Impact** : preuve économique supplémentaire seulement ; l'idée du filtre
  ayant été motivée après lecture des SHAP récents, le replay reste post-hoc et
  ne constitue pas à lui seul une validation indépendante.
- **Rollback** : conserver le run comme preuve négative ou exploratoire et ne
  changer aucun profil public ni portefeuille canonique.

### Détail de `METH-008`

- **Objectif** : produire une poche Boosting dont la sélection mensuelle ajoute
  des titres absents du portefeuille Legacy connu à la même date.
- **Périmètre** : allocation après scores OOS, exclusion causalement datée des
  titres Legacy, plafonds sectoriels optionnels et journal d'éligibilité.
- **Hors périmètre** : réentraînement XGBoost, nouvelle cible, usage des SHAP,
  choix de poids entre les deux poches et promotion en production.
- **Acceptation** : aucun titre de la poche complémentaire n'appartient au
  Legacy du même mois ; modifier un Legacy futur ne change aucune sélection
  passée ; les scores natifs restent bit-à-bit identiques.
- **Validations** : tests unitaires de sélection, test de causalité par mutation
  du futur et parité des prédictions natives.
- **Impact** : nouvelle allocation R&D, aucun changement de la production
  Legacy ni du modèle Boosting.
- **Rollback** : retirer la politique optionnelle et conserver les scores et
  allocations natives inchangés.

### Détail de `METH-009`

- **Objectif** : mesurer si une poche Boosting complémentaire améliore la
  diversification du portefeuille total, sans imposer une supériorité de sa
  performance autonome.
- **Périmètre** : poids de poche figés avant replay, moteur commun, coûts,
  recouvrement, nombre effectif de positions, concentration sectorielle,
  corrélation, risque et performance du portefeuille combiné.
- **Hors périmètre** : optimisation des poids sur les résultats finaux,
  changement de Legacy, promotion automatique ou recommandation d'achat.
- **Acceptation** : comparer les poids de poche préenregistrés de 10 %, 20 % et
  30 % sur le même snapshot et calendrier ; publier les métriques de
  diversification et les compromis économiques, y compris un résultat négatif.
- **Validations** : replay commun strict, bootstrap temporel apparié, contrôle
  des coûts et rapport exhaustif des mois bloqués ou non évaluables.
- **Impact** : preuve économique R&D d'un portefeuille combiné ; aucun
  changement de production sans nouvelle porte de promotion.
- **Rollback** : conserver les deux méthodes séparées et ignorer le portefeuille
  combiné.

### Détail de `METH-010`

- **Objectif** : proposer une poche Boosting diversifiée dont aucune décision
  mensuelle ne contient plus d'une action du même secteur.
- **Périmètre** : résolution secteur point-in-time à la dernière clôture du
  mois, exclusion auditée des inconnus, sélection Top 5 après score, primitive
  d'allocation commune et commande R&D native/tendance reproductible.
- **Hors périmètre** : réentraînement, modification des scores, projection d'un
  secteur actuel sur le passé, tuning du nombre de titres ou promotion.
- **Acceptation** : cinq secteurs distincts sont obligatoires ; chaque position
  pèse 20 % ; un candidat sans secteur ne peut ni être regroupé sous `Unknown`
  ni faire entrer un titre sur la base d'un rendement futur.
- **Validations** : sélection déterministe, exclusion des inconnus, blocage si
  moins de cinq secteurs, mutation d'une classification future sans effet sur
  le passé, Ruff et contrôles documentaires.
- **Impact** : nouvelle allocation R&D après score ; les profils Boosting natif
  et tendance, Legacy et leurs résultats existants restent inchangés.
- **Rollback** : ne pas appeler la politique ; l'adaptateur natif conserve son
  comportement antérieur lorsque le plafond sectoriel est absent.

## 12 ter. Lot REPLAY — relier chaque refresh aux portefeuilles

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `REPLAY-001` | comparer baseline et candidat depuis les entrées jusqu'aux holdings Legacy et Boosting | fait | audit causal au cutoff, preuves Parquet par clé, comparaison du code/config/runtime et code retour bloquant pour tout statut autre que l'identité historique |
| `REPLAY-002` | rendre chaque écart code, configuration et runtime directement explicable | fait | chemins de run neutralisés ; valeurs avant/après listées par chemin JSON pour Git, fichiers critiques, paramètres, dépendances et seeds |
| `REPLAY-003` | conserver un statut machine-lisible pour chaque source après une gate amont | fait | prix Yahoo téléchargés/quarantinés, historiques gelés conservés et acquisitions fondamentales non démarrées distingués explicitement |
| `REPLAY-004` | produire un rapport HTML autonome qui sépare drift prix, SEC, Legacy et Boosting | fait | rapport réel `8881cac6…b971`, payload `1aaac44b…cdb1`, ablations prix/SEC, scores, Top-N, CVC, gate et hashes réunis ; 13 tests ciblés, typage, lint, navigation HTML et absence d'asset externe validés |
| `REPLAY-005` | rejouer les deux méthodes sans SEC et promouvoir la politique si les gates communes passent | fait | données fraîches au 26 août ; Legacy strict, Boosting EMA-only et replay commun sur 180 mois verts ; 7/7 hashes identiques, 8 entrées terminales bloquées, zéro rendement censuré sélectionné, `publication_eligible=true` ; `no_sec_fundamentals_v1` devient le défaut Legacy |
| `REPLAY-006` | rejouer Legacy, Boosting et la variante tendance après l'overlay SATS/ECHO | fait | snapshot `bb1f90a9…8375` ; SATS reste rang 14 sans drift de score, son rendement mai devient +4,9131 % ; Legacy et Top 5/10 inchangés, Top 15/20 tendance calculables ; rapport HTML `28c67752…b291` |
| `REPLAY-007` | distinguer l'extension de l'horizon data d'un changement de configuration | fait | `decision_data_completed_through_month` est exclu de la configuration économique stable ; le minimum de liquidité et les autres paramètres restent comparés ; 11 tests de drift verts |
| `REPLAY-008` | rejouer le candidat complet et attribuer tout drift jusqu'au dernier portefeuille commun | fait | mêmes code/config/runtime ; portefeuille fin juillet exact sur 80/80 lignes ; drift de juin exhaustivement attribué aux changements S&P connus avant décision ; rapport HTML `2df8fcc0…3087`, aucune promotion automatique |
| `REPLAY-009` | rendre obligatoire la comparaison du dernier portefeuille du run précédent à date identique | fait | date dérivée automatiquement de la baseline, comparaison titres/poids non contournable, statut explicite dans JSON/HTML et preuve réelle 80/80 ; 544 tests verts |
| `REPLAY-010` | rejouer le candidat complet du 8 octobre et attribuer tout drift inter-vintages | fait | juillet exact sur 80/80 ; août échoue sur le remplacement WDC/CHTR dans Boosting Top 10, isolé au vintage prix ; rapport HTML `eb9d675c…f6cc`, production inchangée et promotion bloquée |
| `REPLAY-011` | afficher les clés exactes du drift inter-vintages dans le rapport | fait | contrat v2 avec listes ajoutées, retirées et modifiées ; HTML réel nomme CHTR/WDC et la stratégie ; rapport `b0a74856…0587` |
| `REPLAY-012` | rejouer le candidat du 24 octobre et contrôler le dernier portefeuille | fait | décision de septembre exacte sur 126/126 ; Legacy et Boosting canoniques historiques exacts ; 23 ajouts et 23 retraits limités à l'univers diagnostique Legacy PE, exhaustivement attribués au vintage SEC ; rapport HTML `56a82a1a…d91`, production inchangée et promotion bloquée |
| `REPLAY-013` | exécuter les Top 5 Boosting sectoriels natif et tendance | fait | sept décisions calculables depuis mars 2026, 176 mois antérieurs bloqués sans backfill statique ; six rendements réalisés, derniers Top 5 et hashes publiés, aucune promotion |
| `REPLAY-014` | backtester les Top 5 sectoriels sur l'historique SEC causal reconstruit | fait | 182 mois communs d'août 2011 à septembre 2026, cinq secteurs tous les mois, coûts 10 bps et SPY total return ; CAGR 19,29 % natif sectoriel et 20,94 % tendance sectorielle, aucune promotion |
| `REPLAY-015` | réapprendre les stratégies classiques sur le nouveau candidat et contrôler les vintages | à faire | Legacy et Boosting recalculés avec paramètres/cadence scellés, calendrier complet et dernier panier précédent rapprochés, tous les écarts attribués ou signalés bloquants |
| `REPLAY-020` | rejouer le comparatif classique et livrer les paniers du 7 décembre | fait | 184 mois, 12 stratégies plus SPY, 130 lignes de panier et contrôle à date identique de 126 positions |
| `REPLAY-021` | mesurer le portefeuille mixte 2026 à la dernière clôture disponible | fait | 12 paniers, EUR et USD, décembre provisoire, comparaison au panier précédent et refus de promotion documenté |
| `REPLAY-022` | tester la pondération par Sharpe sur les sélections de `REPLAY-021` | fait | 184 mois communs, comparaison de la poche active et du portefeuille mixte, [preuve](docs/research/selection_sharpe_20261227.md). Aucun changement de production. Conserver le portefeuille initial pour revenir à la référence. |

### Détail de `REPLAY-021`

- Reconstituer les décisions mensuelles de 2026 et valoriser les paniers au
  24 décembre. Périmètre limité au diagnostic, sans ordre ni publication.
- Contrôler les sources, rejouer les modèles sur la dernière entrée mensuelle
  admissible en recherche, rapprocher les titres et poids, vérifier la parité
  journalière et le [rapport complet](docs/research/data_refresh_replay_20261226.md).
- Les résultats restent isolés. Revenir au rapport du 6 décembre ne nécessite
  aucun changement du pointeur de production.

### Détail de `REPLAY-020`

- **Objectif** : produire le rejeu classique réalisé jusqu’à novembre et son
  panier de décembre valorisé à la dernière clôture disponible.
- **Périmètre** : Legacy Frequency/Equal, H6 natif et tendance Top 5/10/15/20,
  deux sectoriels, SPY total return, coûts communs et preuves inter-vintages.
- **Acceptation et preuves** : [rejeu du 6 décembre](docs/research/data_refresh_replay_20261206.md#replay-020--rejeu-classique-et-panier-du-7-décembre).
  Le contrôle du panier du 30 septembre relève 14 substitutions sur huit
  stratégies. L’attribution des écarts et la promotion restent ouvertes.
- **Impact et rollback** : nouveau rapport candidat et scénario d’entrée
  tardive. Les archives restent consultables par version.

### Détail de `REPLAY-015`

- **Périmètre** : smoke Legacy réduit puis apprentissage classique complet,
  Boosting au même snapshot, variantes tendance et sectorielles, moteur commun,
  comparaison à la publication et au dernier run utilisé dans le dashboard.
- **Hors périmètre** : changement opportuniste des hyperparamètres, cadence de
  réapprentissage, univers ou contrainte d'allocation ; promotion implicite R&D.
- **Acceptation** : mêmes configurations, seeds et runtime pour les comparaisons
  data-only ; dernier portefeuille déjà formé dérivé automatiquement et contrôlé
  à sa date exacte, même si son rendement est immature. Historique additionnel
  séparé ; aucun écart ancien inexpliqué masqué. En cadence classique, novembre
  est le mois détenu à partir de la décision d'octobre clôturée.
- **Validations** : manifestes/replays stricts, comparaison entrées/univers/
  scores/titres/poids/rendements, JSON et HTML inter-vintages ; ablations prix/SEC
  si nécessaire et aucun titre sans rendement sélectionné silencieusement écarté.
- **Impact/rollback** : nouveaux artefacts sous racine explicite, anciens runs
  intacts ; tout blocage conserve sa cause et interdit la promotion.

### Détail de `REPLAY-014`

- **Objectif** : mesurer sur tout l'historique causal le rendement et le risque
  des allocations Boosting Top 5 limitées à une action par secteur.
- **Périmètre** : prédictions immuables du candidat du 31 octobre, release
  secteur `55fbc0c5…da84`, variantes native et tendance, références sans
  contrainte, Legacy, SPY total return et moteur portefeuille commun.
- **Hors périmètre** : réentraîner ou retuner Boosting, modifier les scores,
  déplacer `latest.json`, promouvoir une stratégie ou créer un ordre d'achat.
- **Acceptation** : 183 décisions auditées ; le mois futur explicitement
  `horizon_pending` est exclu et les 182 mois réalisés partagent le même
  calendrier ; toute absence partielle ou mature de rendement fait échouer le
  run ; chaque portefeuille contient cinq secteurs distincts.
- **Validations** : tests de frontière de maturité, calendrier commun, plafond
  sectoriel, coûts de 10 bps fois turnover, KPI et rendements annuels issus du
  package `alpharank.portfolio`, Ruff et validateurs documentaires.
- **Impact** : le natif sectoriel passe de 28,23 % à 19,29 % de CAGR et réduit
  son drawdown de -35,77 % à -27,34 % ; la tendance sectorielle passe de
  26,90 % à 20,94 % de CAGR, avec volatilité réduite de 31,54 % à 26,08 %.
  Les compromis ne dominent pas leurs références et restent R&D.
- **Rollback** : ignorer le package `REPLAY-014` ; aucune donnée, stratégie
  publique, position existante ou configuration de production n'est modifiée.

### Détail de `REPLAY-013`

- **Objectif** : vérifier sur données réelles que la politique produit cinq
  secteurs distincts et mesurer son compromis économique sans prétendre à un
  historique absent.
- **Périmètre** : prédictions du candidat du 31 octobre, release secteur
  `6c9a228b…abb9c`, Boosting natif et tendance, coûts communs, SPY et dernier
  portefeuille formé.
- **Hors périmètre** : backfill antérieur au 28 mars 2026, tuning, nouveau
  modèle, promotion ou ordre d'achat.
- **Acceptation** : les sept décisions couvertes ont cinq secteurs ; les 176
  mois sans donnée causale restent bloqués ; les deux portefeuilles de septembre
  et les performances de la fenêtre réalisée sont publiés avec leurs hashes.
- **Validations** : 89 944/41 005 candidats audités, 35 positions par variante,
  zéro doublon sectoriel, six mois simulés à 10 bps et document de preuve lié.
- **Impact** : le natif sectoriel fait -16,54 % et la tendance sectorielle
  +28,56 % contre +17,86 % pour SPY sur avril-septembre 2026 ; fenêtre trop
  courte, variante non promue.
- **Rollback** : ignorer les artefacts R&D ; aucune donnée, stratégie publique
  ou position existante n'est remplacée.

### Détail de `REPLAY-012`

- **Objectif** : recalculer toutes les stratégies avec les données du 24 octobre
  et vérifier automatiquement que le dernier portefeuille déjà formé ainsi que
  les décisions historiques communes restent reproductibles.
- **Périmètre** : même code propre sur le candidat du 8 octobre et celui du 24
  octobre, Legacy, Boosting, variante tendance, moteur commun, ablations
  prix-seuls/SEC-seuls, audit JSON/HTML et rapport de performance.
- **Hors périmètre** : déplacer `latest.json`, masquer un drift, retuner un
  modèle ou promouvoir une variante Boosting.
- **Acceptation** : date de décision dérivée automatiquement ; titres et poids
  comparés à `1e-12` ; tout écart historique porte ses clés et une attribution
  data exhaustive ; une différence bloque la promotion.
- **Validations** : paquets Legacy valides, quatre scénarios communs exécutés,
  code/config/runtime identiques, dernier portefeuille exact sur 126/126,
  rapports HTML autonomes, tests replay/reporting et contrôles documentaires.
- **Impact** : aucun changement du portefeuille formé fin septembre ni des
  historiques Legacy/Boosting canoniques. Les révisions SEC remplacent 23
  positions uniquement dans la variante R&D `Legacy PE universe`; le pointeur
  de production reste inchangé et la promotion demeure bloquée.
- **Rollback** : ignorer les nouveaux artefacts et rapports ; les snapshots
  précédents et le pointeur de production restent immuables.

### Détail de `REPLAY-008`

- **Objectif** : vérifier qu'un refresh complet ne contamine aucune décision
  passée et exposer séparément le portefeuille courant dont le rendement n'est
  pas encore mûr.
- **Périmètre** : replays Legacy, Boosting, moteur commun et tendance sur la
  baseline et le candidat, ablations prix-seuls/SEC-seuls, comparaison exacte
  fin juillet, portefeuille fin août, rapport HTML et preuve datée.
- **Hors périmètre** : déplacement du pointeur de production, acceptation
  automatique des révisions SEC historiques, tuning ou promotion d'une
  stratégie Boosting.
- **Acceptation** : même commit, configuration et runtime ; le portefeuille
  formé fin juillet est identique clé et poids ; tout drift au cutoff mûr est
  reconstitué par les ablations et relié à une information disponible avant la
  décision ; le portefeuille fin août est visible sans rendement inventé.
- **Validations** : quatre familles de replay communes passées, 17 tests
  ciblés, 44 tests replay et 540 tests complets verts ; Ruff, syntaxe
  JavaScript, HTML autonome, inventaires et contrôles documentaires verts ; le
  pointeur publié reste byte-identique.
- **Impact** : les prix partagés et les signaux SEC-only canoniques sont
  identiques ; les différences de juin viennent des événements de composition
  S&P connus à temps. Les variantes R&D `Legacy PE universe` reflètent en plus
  les révisions SEC conservées et restent non promues.
- **Rollback** : ignorer le candidat et ses rapports ; la publication
  `latest.json` et tous les snapshots précédents restent inchangés.

### Détail de `REPLAY-009`

- **Objectif** : à chaque replay complet, reprendre automatiquement le dernier
  portefeuille déjà formé par le run précédent et vérifier que le nouveau run,
  rejoué à la même date de décision, produit exactement les mêmes titres et
  poids.
- **Périmètre** : audit baseline/candidat, résolution de la date de décision,
  contrat JSON, rapport HTML, tests, runbook et régénération de la dernière
  preuve disponible.
- **Hors périmètre** : nouveau téléchargement, nouveau signal, changement de
  snapshot, de rendement, de poids, de performance ou promotion data/modèle.
- **Acceptation** : un audit complet avec replay commun ne peut pas omettre ce
  contrôle ; les dates les plus récentes Legacy et Boosting de la baseline
  doivent être alignées ; une date explicite différente est refusée ; le JSON
  et le HTML affichent la date de décision, le mois détenu, les deux nombres de
  lignes, ajouts, retraits, poids modifiés et verdict exact ; toute différence
  bloque.
- **Validations** : tests de passage, drift, date automatique, date incohérente
  et rendu HTML ; replay du dernier audit réel ; Ruff, syntaxe HTML/JavaScript,
  documentation et liens.
- **Impact** : gouvernance seulement. Aucun portefeuille ni résultat économique
  n'est recalculé autrement ; la gate empêche seulement qu'un futur run oublie
  cette preuve.
- **Rollback** : restaurer l'argument manuel optionnel de `REPLAY-008` ; les
  artefacts de replay et snapshots restent immuables.

### Détail de `REPLAY-010`

- **Objectif** : recalculer tous les portefeuilles avec les données du 8 octobre
  et vérifier automatiquement les décisions passées contre leur vintage connu.
- **Périmètre** : Legacy, Boosting, variante tendance, moteur commun, baseline
  publiée, vintage du 8 septembre, ablations prix/SEC, rapport de drift et
  rapport de performance jusqu'en septembre.
- **Hors périmètre** : déplacer `latest.json`, corriger la politique de frontière
  prix, accepter les révisions SEC ou promouvoir une stratégie R&D.
- **Acceptation** : mêmes code, modèles, configuration et runtime ; portefeuille
  fin juillet exact ; portefeuille fin août comparé ligne et poids ; toute
  différence attribuée et bloquante ; portefeuille courant d'octobre visible.
- **Validations** : quatre scénarios de replay passés ; juillet exact 80/80 ;
  août 78/78 avec un ajout et un retrait, zéro poids commun modifié ; 6 716
  positions Legacy et 88 951 scores Boosting historiques exacts ; 48 tests
  replay et 2 tests reporting verts ; HTML/JavaScript réels, documentation et
  liens Markdown validés.
- **Impact** : aucune promotion. Les 12 micro-révisions Yahoo de WDC suffisent à
  faire passer CHTR devant WDC dans Top 10 ; l'ablation SEC est exacte et les
  16 hashes de modèle sont identiques.
- **Rollback** : ignorer le candidat et ses rapports ; le pointeur de production
  reste byte-identique sur `9a2058c9…25ad`.

### Détail de `REPLAY-011`

- **Objectif** : rendre le verdict inter-vintages directement actionnable dans
  le rapport HTML, sans devoir ouvrir les Parquet de preuve.
- **Périmètre** : résumé JSON du dernier portefeuille, rendu HTML, tests,
  contrat de replay et régénération du rapport du 8 octobre.
- **Hors périmètre** : modifier une comparaison, un score, un portefeuille, la
  cause du drift ou la décision de promotion.
- **Acceptation** : chaque ajout, retrait ou poids modifié expose stratégie,
  ticker, mois de décision et mois de détention dans le JSON et le HTML ; les
  Parquet exhaustifs restent la preuve tabulaire.
- **Validations** : tests de non-régression écrits en échec puis rendus verts ;
  49 tests replay, Ruff, format, HTML/JavaScript réel, documentation et liens
  Markdown validés. Les fichiers modifiés n'ajoutent aucune violation de taille ;
  la gate globale reste rouge sur deux dettes hors périmètre dans le reporting
  SEC et son script de publication.
- **Impact** : aucun calcul économique. Le rapport nomme maintenant l'entrée
  `CHTR.US` et la sortie `WDC.US` de `Boosting Top 10` à fin août.
- **Rollback** : revenir au résumé numérique v1 ; les Parquet de différences et
  tous les artefacts de modèle restent inchangés.

### Détail de `REPLAY-007`

- **Objectif** : empêcher qu'un nouveau mois normalement acquis soit signalé
  comme une modification de configuration entre deux replays à code identique.
- **Périmètre** : normalisation de la provenance du replay et test de
  non-régression sur la borne d'observation dérivée des données.
- **Hors périmètre** : neutralisation d'un paramètre économique, modification
  des données, des signaux, des portefeuilles ou de la décision de promotion.
- **Acceptation** : deux horizons de données différents restent comparables ;
  toute différence de politique comme le minimum de liquidité reste visible.
- **Validations** : échec du nouveau test avant correction, puis 11 tests de
  `tests/replay/test_refresh_drift.py` verts.
- **Impact** : aucun impact économique ou data ; le validateur peut désormais
  atteindre et classer le drift réel au lieu de s'arrêter sur un faux positif.
- **Rollback** : rétablir la clé dans la comparaison stricte, au prix d'un faux
  statut `code_config_runtime_drift` à chaque extension mensuelle normale.

### Détail de `REPLAY-005`

- **Objectif** : retirer les fondamentaux SEC de la sélection canonique Legacy
  après un backtest complet de Legacy et Boosting sur les mêmes données fraîches.
- **Périmètre** : défaut CLI/pipeline Legacy, replay frais du 28 août 2026,
  documentation méthodologique, runbook et tests de contrat du défaut.
- **Hors périmètre** : suppression des archives SEC, modification des prix,
  promotion de Boosting en production ou modification de ses variables EMA-only.
- **Acceptation** : package Legacy strict valide ; profil Boosting public exact ;
  replay commun `comparison_eligible=true` et `publication_eligible=true` ; mêmes
  hashes d'entrée, calendrier et coûts ; aucun rendement censuré sélectionné.
- **Validations** : 30 essais sur 17 fenêtres et quatre trajectoires Legacy ;
  16 folds Boosting ; 180 mois communs d'août 2011 à juillet 2026 ; tests ciblés,
  Ruff et validations documentaires.
- **Impact** : Legacy ne filtre plus l'univers sur le market cap ou
  `0 < PE < 100` ; Boosting reste sans feature SEC mais est réappris depuis les
  EMA gagnantes du nouveau Legacy ; les archives SEC restent disponibles pour
  audit et recherche.
- **Rollback** : passer explicitement
  `--fundamental-eligibility-policy-id legacy_pe_market_cap_v1` dans un replay
  de compatibilité ; ne pas restaurer silencieusement ce filtre comme défaut.

### Détail de `REPLAY-006`

- **Objectif** : mesurer l'effet exact de la continuité SATS/ECHO après avoir
  reconstruit toutes les features, cibles et simulations, sans injecter le
  rendement de mai dans le moteur.
- **Périmètre** : snapshot composé `bb1f90a9…8375`, Legacy 30 essais sur quatre
  trajectoires de 17 fenêtres, Boosting EMA-only 16 folds, replays communs natif
  et tendance Top 5/10/15/20, rapport JSON/HTML autonome et hashé.
- **Hors périmètre** : déplacement de `data/model_inputs/manifests/latest.json`,
  promotion de la variante tendance et modification d'un snapshot antérieur.
- **Acceptation** : 24 séances SATS ajoutées et aucune ligne antérieure changée ;
  score et rang SATS identiques ; rendement avril-vers-mai évaluable ; holdings
  Legacy identiques ; Top 15/20 tendance terminés avec les mêmes données, coûts
  et moteur que Top 5/10.
- **Validations** : 5 tests prix/rapport ciblés, Ruff, format, documentation et
  liens ; deux manifestes communs `comparison_eligible=true`, mêmes sept hashes,
  huit entrées terminales bloquées et zéro rendement censuré sélectionné.
- **Impact** : SATS reste rang 14 de la décision d'avril et réalise +4,9131 % en
  mai ; le signal Boosting ne change pas, Legacy ne détenait pas SATS et ses
  holdings/performance sont identiques ; Top 15/20 ne sont plus invalides.
- **Rollback** : résoudre le snapshot précédent par son manifeste immuable ; le
  pointeur canonique n'a pas été déplacé par cette preuve.

## 12 quater. Lot REPORT — standardiser la lecture des performances

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `REPORT-001` | centraliser le rapport HTML complet et ses filtres temporels | fait | 33 KPI de chaque fenêtre annuelle calculés par le moteur commun, 11 séries dont SPY, model cards CAGR/volatilité/drawdown en Viridis, holdings exhaustifs, méthodologies, lignée et tests sans asset réseau |
| `REPORT-002` | générer le rapport sur le replay SATS/ECHO et le synchroniser vers Portfolio | fait | HTML et manifeste hashés depuis le snapshot `bb1f90a9…8375`, preuve datée versionnée, copie byte-identique dans le site au commit Portfolio `7e66fa5`, build Vite et routes HTTP validés |
| `REPORT-003` | rendre la comparaison multi-stratégie explicite dans chaque vue | fait | KPI des 11 séries côte à côte avec surperformance SPY visible, multisélection des courbes, matrices cumulées bornées par début/fin et matrices annuelles incrémentales sans nouveau calcul navigateur |
| `REPORT-004` | publier une nouvelle instance SATS/ECHO du standard enrichi | fait | HTML et manifeste hashés, preuve datée, copie site byte-identique au commit Portfolio `71a73c5`, build Vite et contrôles interactifs 11 stratégies/2015–2019 validés |
| `REPORT-005` | aligner toutes les vues sur la sélection globale et rendre le drawdown lisible | fait | cartes, tableau KPI et matrices limités aux courbes cochées ; richesse puis drawdown en graphiques pleine largeur superposés |
| `REPORT-006` | comparer une combinaison équipondérée de stratégies à SPY | fait | nouvel onglet, sélection des poches, rendements mensuels et KPI de chaque combinaison pré-calculés par `alpharank.portfolio`, règle de coûts et rééquilibrage documentée |
| `REPORT-007` | publier la correction et le laboratoire SATS/ECHO | fait | nouvel artefact hashé, copie Portfolio byte-identique au commit `4f16576`, build et QA des filtres, du drawdown et du portefeuille composé |
| `REPORT-008` | distinguer corrélation et surperformance relative dans le laboratoire | fait | corrélation mensuelle du portefeuille au SPY, matrice entre poches cochées et richesse composée divisée par la richesse SPY, toutes bornées par la fenêtre active |
| `REPORT-009` | publier les diagnostics de corrélation SATS/ECHO | fait | nouvel artefact hashé, copie Portfolio byte-identique au commit `4fdc1b5`, build et QA des corrélations et de la richesse relative |
| `REPORT-010` | afficher le portefeuille en vigueur après le dernier mois de performance réalisé | fait | panier Legacy et Boosting du mois courant exposé séparément, date de marché explicite, rendement non réalisé visible et calendrier des KPI inchangé |
| `REPORT-011` | publier le portefeuille en vigueur au 28 août dans Portfolio | fait | artefact SATS/ECHO régénéré avec preuve de marché du 28 août, copie site byte-identique, build et QA du panier courant ; preuve `docs/research/backtest_performance_report_20260830_current_portfolio.md` |
| `REPORT-012` | centraliser stratégies, composition, cartes et graphiques dans un même studio | fait | mode simple/composé sans changement de page, SPY permanent, période commune, écarts visibles et vues performance/drawdown/relative synchronisées ; payload économique inchangé, hash `a91a6f…ad3` |
| `REPORT-013` | publier le studio unifié et sa preuve dans Portfolio | fait | source, copie publique et build byte-identiques au hash `46db35…5bba` ; build et runtime DOM validés, preuve `docs/research/backtest_performance_report_20260914_studio.md` |
| `REPORT-014` | comparer les compositions multi-stratégies sur deux frontières efficientes | fait | 168 compositions longues sans levier sur 136 fenêtres, deux frontières Pareto et trois profils descriptifs dans le rapport autonome ; preuve `docs/research/strategy_frontiers_20261025.md` |
| `REPORT-015` | refondre le rapport de performance en dashboard source-backed sans perte d'information | fait | shell AlphaRank responsive, synthèse source/fraîcheur, trois modes d'analyse, audit complet et parité exacte du payload économique ; preuve `docs/research/backtest_dashboard_refactor_20261030.md` et QA desktop/mobile |
| `REPORT-016` | transformer le rapport en performance desk pleine largeur et publier le bon artefact | fait | navigation horizontale, graphique et KPI réunis sans défilement latéral, nouvel artefact ouvert dans un onglet dédié sans écraser le rapport historique du 8 octobre, parité économique et preuve `docs/research/backtest_performance_desk_20261030.md` |
| `REPORT-017` | reconstruire le desk autour du graphique et d'un scoreboard interactif | fait | dix sélecteurs visibles, quatre périodes en un clic, graphique dominant, scoreboard sans cartes KPI et preuve `docs/research/backtest_interactive_performance_desk_20261030.md` |
| `REPORT-018` | exposer les six séries de `REPLAY-014` dans le rapport standard | fait | HTML `8a75190b…7c2c`, 182 mois et 1 092 lignes mensuelles identiques, 33 KPI, cinq titres et onze secteurs documentés ; panier figé sans promotion |
| `REPORT-019` | unifier la comparaison standard et sectorielle | fait | HTML `399619d8…fff0`, 13 séries sur 182 mois, 2 184 lignes reprises à l'identique et Legacy Equal aligné aux mêmes frais |
| `REPORT-020` | mesurer les performances récentes des paniers archivés avec prix frais | fait | 33 séries jusqu'au 20 novembre, 126 positions figées inchangées, 100 % de couverture, dérive des poids et suivi hypothétique séparé du backtest ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-021` | intégrer les valorisations récentes au desk complet sans perte d'information | fait | HTML complet `a8c52aca…625d`, 48 rendements récents identiques, payload historique conservé, entrée stable et livraison obligatoire ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-022` | remplacer les graphiques maison et rendre la sélection explicite | fait | Plotly partagé, bases 1/0 corrigées sans supprimer le premier rendement, sélection par familles, HTML `d3f02bdb…e800`, 89 tests et QA desktop/mobile ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-023` | valoriser quotidiennement les positions et calculer les fenêtres libres | fait | 49 595 valorisations, 2 307 fins de mois rapprochées, 59 non observables signalées, 58 344 KPI mensuels préservés, 114 tests ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-024` | remplacer Plotly par un frontend React d'analyse financière | fait | React/Lightweight Charts hors ligne, dates libres via moteur local, QA réelle desktop/mobile, archives complètes et packaging validés ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-025` | générer et éprouver le rapport journalier complet | fait | HTML complet `7b19c3a8…fa8c6`, 58 344 KPI mensuels préservés, 146 tests Python, six JS et QA réelle desktop/mobile ; preuve dans `docs/research/sector_champion_full_backtest_20261109.md` |
| `REPORT-026` | ne pas afficher un risque nul avec une seule observation quotidienne | fait | test reproduit avant correction ; une observation donne null, deux constantes donnent zéro, convention mensuelle préservée |
| `REPORT-027` | distinguer les politiques de composition historique et récente à l'écran | fait | helper commun aux trois textes, six tests JS et QA Chrome réelle ; aucun calcul modifié |
| `REPORT-028` | rendre les risques indisponibles explicables et réutiliser la référence mensuelle | fait | 120 tests, audit titre/séance/poche, 2 366 rendements rapprochés et mode mensuel explicite ; UI suivie dans `REPORT-029`, dette terminale dans `DATA-048` |
| `REPORT-029` | livrer le diagnostic de couverture et le repli lisible dans le dashboard | fait | HTML complet `3e496314…d66d`, audit des trous, références seules et repli opt-in, 154 tests Python/11 JS et QA réelle desktop/mobile ; preuve canonique de recherche |
| `REPORT-030` | capturer et servir des versions complètes liées aux vrais runs | fait | trois vintages économiques du 8/24/31 octobre, catalogue `2621a7d3…524d`, payloads conservés, comparaison aux mêmes bornes ; 144 tests portefeuille/reporting et preuve canonique datée |
| `REPORT-031` | remplacer le choix de sources par la navigation entre versions | fait | cinq vintages août–octobre, sélecteur global et comparaison exacte, HTML `f34ac2e6…e247`, 159 tests Python/15 JS et QA desktop/mobile ; sources et ledgers inchangés, preuve canonique datée |
| `REPORT-032` | intégrer le scénario quotidien dans une nouvelle version complète | fait | HTML `1ee5b9b7…8c09`, six versions/13 stratégies ; 733 NAV estimées, 25 310 positions inchangées, 2 366 mois rapprochés ; 157 tests Python/18 JS et QA réelle desktop/mobile, preuve canonique datée |
| `REPORT-033` | livrer les paniers actualisés pour le 24 novembre dans le HTML complet | à faire | toutes les stratégies, prix du 20 novembre, dates d'apprentissage/décision/valorisation distinctes, audit inter-vintages visible et anciennes versions conservées |
| `REPORT-035` | embarquer les séries et le calcul interactif du rapport canonique | fait | 268 tests Python, 23 tests JS, CI 49 tests, 17 ledgers identiques et HTML à sept versions éprouvé hors connexion |

### Détail de `REPORT-035`

- **Objectif** : ouvrir le rapport HTML seul et recalculer les résultats à chaque
  fenêtre choisie avec toutes les séries disponibles sélectionnées par défaut.
- **Périmètre** : ledgers scellés compressés, lecteur navigateur, analyse,
  portefeuilles, composition, frontières et comparaison des versions capturées.
- **Acceptation** : mêmes dates effectives, résultats et diagnostics que le
  moteur Python, y compris les trous, au travers de tests de parité et d'une
  ouverture réelle hors ligne sur le rapport à sept versions.
- **Preuve** : [rapport de décembre et mesures](docs/research/data_refresh_replay_20261206.md#report-035--rapport-complet-hors-ligne).
- **Impact** : format de livraison et consultation. Les résultats scellés,
  conventions et archives existantes conservent leurs identités économiques.
- **Rollback** : consulter le précédent rapport avec son service de lecture.

### Détail de `REPORT-033`

- **Périmètre** : générateur canonique complet, toutes les séries et variantes,
  positions nouvelles, poids, secteurs, prix/horodatage et preuves des contrôles.
- **Hors périmètre** : ordres, quantités personnalisées sans budget/positions,
  mélange d'un suivi figé avec un backtest ou simulation intra-mois implicite.
- **Acceptation** : tableau de paniers complémentaire au HTML complet ; nouveau
  vrai panier distinct de celui d'octobre auparavant suivi jusqu'au 20 novembre.
  Si demandé, un scénario intra-mois est identifié séparément, sans changer la
  méthode mensuelle ni revendiquer un nouveau backtest scellé.
- **Validations** : parité des payloads/positions, calculs du moteur commun,
  affichage et filtres, source/couverture/cutoffs, documentation et hashes.
- **Impact/rollback** : nouvelle version immuable ; les anciens rapports,
  données et portefeuilles demeurent accessibles.

### Détail de `REPORT-032`

- **Périmètre** : adaptateur de reporting, capture immuable du scénario
  `METH-011`, React partagé, CLI existante et preuves canoniques du rapport.
- **Hors périmètre** : nouveau modèle, prix fournisseur, nouvelles allocations,
  publication de production ou changement des archives existantes.
- **Acceptation** : scénario actif identifié dans le contexte de version,
  audit par titre/séance avec date/valeur du cours conservé ; volatilité et
  drawdown calculables sur les fenêtres réparables, risques estimés annoncés
  pour les séries/compositions affectées, référence stricte conservée dans le
  catalogue et drift économique exposé. Tous les panneaux du HTML demeurent.
- **Validations** : tests de capture/API/identité économique et UI, replay de
  valorisation des positions scellées (sans rerun des signaux), rapprochement
  des holdings/poids, QA navigateur réelle, documentation/liens et hashes.
- **Impact/rollback** : nouvelle version économique de valorisation seulement ;
  revenir à la version stricte ne modifie aucune donnée ni position.

### Versions de backtest `REPORT-030` / `REPORT-031`

- **Demande** : choisir une version du backtest, pas une source technique pour
  réussir à lire sa performance ; les anciennes versions restent intactes.
- **REPORT-030 — périmètre** : capture de rapports source explicitement nommés,
  identité économique stable, catalogue de versions hashées, CLI et API locale
  de navigation/comparaison. La version regroupe snapshot, code/configuration,
  stratégies, portefeuilles, frais et résultats ; la date de rendu n'est pas
  la date du calcul modèle. Aucun parcours de dossiers par récence.
- **REPORT-030 — acceptation** : références et hashes vérifiés, identifiants
  uniques, version par défaut explicite, rejet d'un chemin/hash/version invalide.
  Les requêtes restent liées à leur version ; les comparaisons utilisent les
  mêmes bornes et fréquence, sans recadrage ni interprétation data-only implicite.
  Un rapport sans frontière ne reçoit pas de politique inventée.
- **REPORT-031 — périmètre** : composants React partagés, libellés, tests et
  rapport complet. Le sélecteur global de version pilote aussi méthodes,
  positions et sources ; début/fin et résolution restent des réglages de lecture.
- **REPORT-031 — acceptation** : historique net affiché par défaut avec sa vraie
  dernière date ; repli mensuel volontaire dans le diagnostic, suivi du panier
  archivé explicitement séparé, jamais assimilé au portefeuille du mois suivant.
  Anciennes versions consultables et comparables, limites de frais/méthodes
  visibles, toutes les fonctionnalités existantes préservées.
- **Validations** : régressions avant correctif, parité des champs économiques et
  ledgers, sécurité API, comparaison aux moteurs directs, tests UI, QA réelle
  desktop/mobile, contrôles documentaires, liens et inventaires.
- **Hors périmètre/impact** : aucun téléchargement, entraînement, promotion,
  nouvelle décision de novembre ou correction terminale `DATA-048`. Ce lot ne
  prétend pas actualiser un backtest arrêté en septembre jusqu'à novembre.
- **Rollback** : resservir `REPORT-029` et ses artefacts immuables ; aucun ancien
  rapport, dataset, snapshot ou journal n'est remplacé ou supprimé.

### Couverture et repli `REPORT-028` / `REPORT-029`

- **Demande** : expliquer les points absents dans la frontière et proposer un
  repli documenté, sans fabriquer de prix quotidien ni effacer l'audit.
- **REPORT-028 — périmètre** : moteur d'observation commun, adaptation des
  rendements mensuels scellés, audit de couverture, service et manifestes.
  Le mode `monthly_reference` est une source de recherche nommée, mesurée à
  12 observations/an ; le mode quotidien reste strict et utilise 252 séances.
- **REPORT-028 — acceptation** : une clôture absente reste absente ; l'audit
  nomme titre, poche, mois, séances et poids. Le repli ne lit que les rendements
  déjà archivés, sans cours interpolé, téléchargement ou correction de snapshot.
  Il exige des mois calendaires complets ; les sous-fenêtres ne sont jamais
  arrondies silencieusement. L'API propose les mois complets inclus et leur
  application relève d'une action explicite. Comparaison, composer et frontière
  partagent source, frais et fréquence. Tests de parité, bornes et invariance.
- **REPORT-029 — périmètre** : assets React partagés, tests, contrat de reporting,
  génération du HTML complet et preuve canonique. Conserver toute l'information.
- **REPORT-029 — acceptation** : afficher les références valides même si aucun
  mélange n'a un risque quotidien observable ; diagnostic filtré aux poches
  utilisées, bouton de repli et mise à jour explicite des bornes. Les champs
  modifiés mais non appliqués sont identifiés. Les libellés KPI/corrélations,
  source et résolution ne prétendent jamais être quotidiens en repli mensuel.
- **Hors périmètre/impact** : pas de nouveau signal, revalorisation de rachat,
  CVR valorisé arbitrairement, reclassification d'un prix comme observé ou
  promotion. Les hypothèses terminales des rendements scellés restent une dette
  de recherche séparée ; le repli mensuel ne les corrige pas.
- **Validations** : tests ciblés, hashes inchangés des sources et résultats
  mensuels, exemple 2020–août 2026, 168 points en repli, cas de milieu de mois,
  références seules en strict, Chrome desktop/mobile, documentation et liens.
- **Rollback** : réutiliser l'ancien HTML immuable et son service au commit
  antérieur ; aucune donnée ou sortie archivée n'est supprimée.

### Libellés de cohortes `REPORT-027`

- **Objectif/périmètre** : corriger la contradiction observée en QA entre la
  sidebar récente et les textes génériques de composition/frontières. Un
  helper de présentation et son test pilotent les trois textes selon la source.
- **Hors périmètre/impact** : aucune donnée ni formule ; les politiques moteur
  `monthly`/`entry` restent inchangées. **Acceptation** : aucun rééquilibrage
  mensuel ou frais nets revendiqué dans le suivi récent ; historique inchangé.
- **Validations/rollback** : test JavaScript ajouté avant correction, build,
  QA réelle des deux sources ; restaurer les assets précédents si nécessaire,
  sans remplacer un rapport archivé.

### Correctif de frontière `REPORT-026`

- **Objectif/périmètre** : dans `portfolio/daily/statistics.py`, laisser la
  volatilité annuelle à null lorsqu'une fenêtre libre contient un seul
  rendement ; ajouter le test avant correction. Hors périmètre : prix, données,
  signaux et conventions mensuelles historiques.
- **Acceptation/validations** : une séance ne vaut pas un risque de zéro ; deux
  observations identiques peuvent avoir une vraie volatilité nulle. Rendement
  total et drawdown observés conservés, tests de non-régression et reporting.
- **Impact** : affichage quotidien d'une fenêtre d'une séance seulement ; aucun
  résultat mensuel changé. **Rollback** : rétablir le module depuis son commit
  précédent, sans modifier de donnée ou sortie archivée.

### Détail du lot journalier `REPORT-023` à `REPORT-025`

- **Objectif** : exécuter la demande de journalier réel et de dates entièrement
  personnalisables, avec une interface React sans Plotly.
- **REPORT-023 — périmètre** : `portfolio/performance.py` et sous-package
  `portfolio/daily/`, valorisation des holdings figés, annualisation explicite,
  fenêtres arbitraires, compositions et couverture. Aucun entraînement, download,
  changement de snapshot, de sélection ni de rendement mensuel archivé.
- **REPORT-023 — acceptation** : sources et prix exacts, poids dérivés intra-mois,
  frais existants conservés et rapprochement aux rendements mensuels ; un trou
  reste manquant et interdit un KPI quotidien nécessitant une série complète.
  Tests de parité, de dates, de trous et d'invariance aux données futures.
- **REPORT-024 — périmètre** : frontend partagé React, bibliothèque financière,
  packaging reproductible, service local de calcul en lecture seule et CLI.
  Le HTML complet garde méthodes, holdings, KPI mensuels de référence, model
  cards et frontières ; aucune application d'exécution ni publication tierce.
- **REPORT-024 — acceptation** : dates au jour près, comparaison SPY de même
  fenêtre, base 1, drawdown sous la performance, survol et zoom synchronisés,
  sélection explicite et composition. Les KPI sont calculés dans le moteur
  Python, pas réimplémentés dans le navigateur ; dépendance au service local
  pour les requêtes personnalisées signalée, sans ancien chiffre présenté à tort.
- **REPORT-025 — périmètre/acceptation** : exécuter sur le snapshot et les
  positions du rapport `REPORT-022`, conserver toutes les séries, publier le HTML
  complet et sa preuve avec hashes, couverture et QA desktop/mobile. Aucun
  replay modèle ni garantie de causalité nouvelle n'est revendiqué.
- **Validations** : tests unitaires et d'intégration, parité mensuelle, licences,
  build React, dépendances, syntaxe, dates libres, interactions, liens et inventaires.
- **Impact** : aucun signal ni résultat mensuel archivé changé ; nouveaux KPI
  quotidiens identifiés par leur fréquence et calendrier, sans les confondre avec
  l'ancienne volatilité ou le drawdown mensuels.
- **Rollback** : conserver les artefacts archivés et relancer leur générateur au
  commit d'origine ; ne supprimer aucune entrée ni sortie historique.

### Détail de `REPORT-022`

- **Objectif** : reconstruire l'expérience frontale commune d'analyse, pas
  retoucher seulement l'artefact du 21 novembre.
- **Périmètre** : composant graphique réutilisable, studio HTML/CSS/interactions,
  projections graphiques mensuelles, packaging des assets, tests et documentation.
- **Hors périmètre** : téléchargement, signaux, entraînements, rendements ou
  formules KPI, promotion et dépôt Portfolio.
- **Acceptation** : les courbes de richesse et relative SPY partent réellement
  de 1 avant le premier rendement, le drawdown de 0 ; le premier rendement est
  conservé. Sélection explicite des séries et des bornes disponibles, sans
  raccourcis annuels arbitraires. Graphiques interactifs partagés par tous les
  rapports, composeur et frontières compris ; contenu historique intégral conservé.
- **Validations** : tests de non-régression des projections sur 2026 et autres
  fenêtres, parité du payload économique, QA navigateur desktop/mobile et hors
  ligne, zoom/survol/sélection, licences/runtime, documentation et inventaires.
- **Impact** : présentation uniquement ; aucun rendement ou KPI historique modifié.
- **Rollback** : revenir au générateur précédent ; conserver les HTML archivés.
- **Preuve** : HTML `REPORT-022_20261121_05`, parité intégrale du payload hors
  deux dates techniques et des 48 valorisations, courbes des 13 séries ancrées
  correctement, survol commun/zoom/export PNG et thème sombre hors ligne validés.
  Les bornes KPI annuelles pré-calculées sont conservées, pas élargies en JavaScript.

### Détail de `REPORT-021`

- **Objectif** : corriger la livraison Markdown seule de `REPORT-020` et rendre
  le HTML canonique complet obligatoire pour toute présentation de performances.
- **Périmètre** : valorisation partagée, générateur reporting existant, commande
  de suivi prix, tests, contrat documentaire et preuve du run.
- **Hors périmètre** : nouveaux signaux, entraînement, nouveau téléchargement,
  fusion du suivi hypothétique avec le backtest, promotion ou dépôt Portfolio.
- **Acceptation** : un même HTML expose les treize séries, le suivi des prix,
  graphiques et survols, les 33 KPI historiques, model cards, composeur,
  frontières, portefeuilles, méthodes et sources ; l'historique reste inchangé.
  La commande livre ce HTML par défaut et une entrée locale stable le désigne.
- **Validations** : parité du payload historique et des rendements récents,
  calendrier et drawdown, hashes, tests ciblés, JavaScript et QA desktop/mobile.
- **Impact** : présentation uniquement ; les nouveaux points de suivi dérivent
  des mêmes prix et paniers scellés, sans ordres ni frais fictifs.
- **Rollback** : désigner le rapport précédent, sans effacer aucun artefact.

### Détail de `REPORT-020`

- **Objectif** : répondre au suivi du 21 novembre avec des prix nouvellement
  téléchargés, sans relancer les signaux Legacy ou Boosting.
- **Périmètre** : paniers scellés de `REPORT-019`, prix Yahoo ajustés, période
  détenue puis maintien du panier au-delà de son mois prévu, SPY apparié.
- **Hors périmètre** : ingestion SEC, entraînement, nouveaux portefeuilles,
  substitution de ticker non sourcée, modification du snapshot ou promotion.
- **Acceptation** : toutes les positions et SPY partagent le même calendrier ;
  les manques font échouer la valorisation ; rendements récents et archive
  des prix distincts des KPI historiques et des signaux nouveaux.
- **Validations** : tests du calendrier et de la dérive des poids, hashes des
  paniers avant/après, concordance avec le moteur commun, preuve de refresh.
- **Impact** : valorisation uniquement ; aucun poids ni score réécrit.
- **Rollback** : ignorer le nouveau rapport, conserver les preuves précédentes.

### Détail de `REPORT-019`

- **Objectif** : comparer dans le même HTML Legacy Frequency et Equal, les
  Boosting natif et tendance Top 5/10/15/20, les deux Top 5 sectoriels et SPY.
- **Périmètre** : données et positions déjà scellées, valorisation d'Equal
  par le moteur commun sur la fenêtre et aux frais de la comparaison.
- **Hors périmètre** : nouveau signal, refresh, variantes Legacy PE
  diagnostiques, changement de production ou publication Portfolio.
- **Acceptation** : 13 séries alignées et toutes sélectionnables ; vues
  standard préservées ; composeur borné aux deux Legacy et quatre Top 5.
- **Validations** : 32 tests ciblés, parité des lignes avec les sources, coûts
  Legacy Equal, QA navigateur desktop/mobile, documentation et manifeste hashé.
- **Impact** : net Legacy Equal aligné à 10 bps × turnover dans ce rapport
  uniquement ; poids, rendements bruts et autres séries inchangés.
- **Rollback** : réutiliser le HTML figé de `REPORT-018`.

### Détail de `REPORT-018`

- **Objectif** : comparer les deux Top 5 sectoriels à leurs références, Legacy
  et SPY dans le studio existant.
- **Périmètre** : lecture des artefacts de `REPLAY-014`, profil du générateur
  canonique, documentation des secteurs et preuve HTML autonome.
- **Hors périmètre** : nouvelle donnée, réentraînement, resimulation, promotion
  ou publication dans le dépôt Portfolio.
- **Acceptation** : six séries sur 182 mois ; fenêtres 2015/2020 et départ
  effectif août 2011 ; historique, composition et provenance disponibles ; le
  panier d'octobre est séparé des KPI et identifié comme figé.
- **Validations** : hashes d'entrée, parité économique sur le run réel,
  30 tests ciblés, non-régression du profil standard, QA navigateur
  desktop/mobile et documentation. [Preuve et commande de reproduction](docs/research/sector_champion_full_backtest_20261109.md#dashboard-standard--preuve-du-15-novembre-2026-report-018).
- **Impact** : lecture seule des résultats ; aucune modification économique.
- **Rollback** : omettre le profil sectoriel et conserver le rapport standard.

### Détail de `REPORT-017`

- **Objectif** : rendre le rapport immédiatement lisible et manipulable en
  répondant d'abord à la question « quelle stratégie bat SPY, avec quel risque ? ».
- **Périmètre** : hiérarchie du premier écran, sélecteurs de stratégies visibles,
  préréglages temporels, graphique, scoreboard KPI, statut de preuve repliable,
  responsive, tests, génération réelle et QA visuelle.
- **Hors périmètre** : payload économique, formule, donnée, signal, poids,
  rendement, snapshot, portefeuille source ou promotion.
- **Acceptation** : les courbes se sélectionnent sans ouvrir de menu ; quatre
  périodes se choisissent en un clic ; le graphique est la surface dominante ;
  les six KPI forment un tableau stratégies × métriques lisible ; les 33 KPI et
  toutes les preuves restent accessibles dans les tiroirs existants.
- **Validations** : tests reporting et interactions, Ruff, format, JavaScript,
  documentation, parité du payload, QA desktop/mobile et absence de requête
  réseau ou de débordement global.
- **Impact** : rendu et interaction uniquement ; aucun impact économique/data.
- **Rollback** : restaurer le renderer `REPORT-016` au commit `bbde5ef`.

### Détail de `REPORT-016`

- **Objectif** : corriger la première refonte, trop proche du chrome historique,
  par un poste d'analyse pleine largeur réellement différent et immédiatement
  visible dans l'onglet utilisateur.
- **Périmètre** : navigation horizontale, hiérarchie du studio, grille
  graphique/KPI, densité typographique, responsive, génération réelle, preuve
  et ouverture du nouvel artefact.
- **Hors périmètre** : payload économique, formule financière, donnée, signal,
  rendement, poids, portefeuille source, promotion ou écrasement d'un ancien
  output immuable.
- **Acceptation** : le premier viewport réunit période, modes, décision,
  graphique et six KPI sans rail latéral ni scroll horizontal ; les 11 séries,
  33 KPI et toutes les vues d'audit restent accessibles ; le nouvel artefact
  servi localement est ouvert dans un onglet dédié et l'ancien output reste
  immuable.
- **Validations** : contrat HTML, 19+ tests reporting, Ruff, format, JavaScript,
  documentation, parité du payload et QA navigateur desktop/mobile avec
  capture du premier viewport.
- **Impact** : rendu et navigation seulement ; aucun impact économique ou data.
- **Rollback** : restaurer le renderer `REPORT-015` au commit `c893cca` ; les
  artefacts sources restent inchangés.

### Détail de `REPORT-015`

- **Objectif** : transformer le rapport autonome en véritable dashboard de
  pilotage, synthétique au premier écran puis explorable, sans retirer un KPI,
  une stratégie, un portefeuille, une méthodologie ou une preuve de lignée.
- **Périmètre** : shell et tokens AlphaRank, hiérarchie du studio, état de
  couverture visible, navigation, thème clair/sombre, responsive, graphiques,
  tests de complétude, génération réelle et preuve datée.
- **Hors périmètre** : nouvelle formule financière, modification du payload
  économique, signal, poids, rendement, snapshot, promotion de stratégie ou
  changement du dashboard applicatif Portfolio.
- **Acceptation** : les 11 séries, 33 KPI, trois modes, trois vues graphiques,
  deux model cards, corrélations, frontières, portefeuille courant, holdings
  historiques, pseudo-codes et lignée restent accessibles ; les cartes et
  tableaux se réconcilient avec le même payload ; aucune ressource réseau.
- **Validations** : tests reporting et contrat de complétude, Ruff, format,
  syntaxe JavaScript, génération sur le replay du 24 octobre, comparaison du
  payload avant/après et QA navigateur desktop/mobile des interactions clés.
  Trois tests ciblés et 19 tests reporting passent ; Ruff, format et syntaxe
  JavaScript sont verts ;
  le payload économique est exactement identique hors horodatage de génération.
  La QA HTTP locale valide les trois modes, la richesse relative, le thème,
  11 séries, 33 KPI et l'absence de débordement global à 390 px.
- **Impact** : rendu et interaction seulement ; aucun changement économique,
  data, modèle, portefeuille source ou statut de promotion.
- **Rollback** : restaurer le renderer de `REPORT-014` ; les artefacts du replay,
  le payload et ses hashes de source restent inchangés.

### Détail de `REPORT-001`

- **Objectif** : disposer d'une page unique pour approfondir toute performance,
  période, méthode et position historique sans créer un second moteur de KPI.
- **Périmètre** : KPI communs, toutes les fenêtres bornées par année, graphiques,
  matrices par année de départ, holdings, pseudo-codes, lignée, générateur et
  contrat canonique.
- **Hors périmètre** : recalcul des signaux, modification d'un rendement,
  promotion d'une variante, recommandation d'achat et donnée Portfolio/IBKR.
- **Acceptation** : Legacy Frequency/Equal, Boosting natif et tendance Top
  5/10/15/20 et SPY partagent 180 mois ; tout KPI affiché provient du package
  `alpharank.portfolio` ; 2011 reste partiel ; aucun asset réseau.
- **Validations** : tests unitaires moteur/payload/HTML, syntaxe JavaScript,
  Ruff, mypy strict Portfolio, plafonds Python et documentation.
- **Impact** : reporting seulement ; zéro changement de score, sélection,
  poids, rendement, snapshot ou statut de promotion.
- **Rollback** : retirer le générateur et conserver les artefacts communs ; les
  backtests et leurs hashes restent inchangés.

### Détail de `REPORT-002`

- **Objectif** : produire la première instance du standard depuis le replay
  corrigé SATS/ECHO et la rendre accessible dans le portail Portfolio.
- **Périmètre** : run explicite, manifeste du rapport, preuve datée, copie HTML
  et manifeste, navigation du site et build frontend.
- **Hors périmètre** : déplacement de `latest.json`, recomputation dans
  Portfolio, changement du dashboard IBKR ou déploiement externe.
- **Acceptation** : rapport régénéré depuis un commit AlphaRank propre, hashes
  des six entrées, statut candidat/non promu visible, tous les mois et holdings
  retrouvables, route du site fonctionnelle.
- **Validations** : génération réelle, cohérence des nombres de lignes,
  manifeste SHA-256, validation documentaire AlphaRank et build Portfolio.
- **Impact** : publication d'une preuve de lecture ; aucune modification
  économique ni garantie supplémentaire de promotion.
- **Rollback** : retirer l'onglet et la copie publique ; le rapport source reste
  reconstructible depuis ses chemins et hashes.

### Détail de `REPORT-003`

- **Objectif** : lire immédiatement chaque KPI pour toutes les stratégies,
  choisir librement les courbes et distinguer performance cumulée et année
  isolée dans la fenêtre sélectionnée.
- **Périmètre** : comparaison KPI par stratégie, référence SPY, multisélection,
  filtrage des deux matrices Viridis par début/fin et projection annuelle
  incrémentale depuis le cube de KPI existant.
- **Hors périmètre** : nouvelle formule financière, changement de rendement,
  signal, sélection, modèle, snapshot ou statut de promotion.
- **Acceptation** : les 11 séries sont visibles dans les colonnes KPI ; les
  cellules comparables indiquent surperformance/sous-performance contre SPY ;
  toute combinaison de courbes est disponible ; les deux matrices ne dépassent
  jamais les bornes choisies et utilisent exclusivement `metric_windows`.
- **Validations** : tests du payload/HTML, test des fenêtres annuelles, syntaxe
  JavaScript, Ruff, taille Python, documentation et revue navigateur.
- **Impact** : interaction et lecture seulement ; aucun artefact économique
  source n'est modifié.
- **Rollback** : republier l'HTML `REPORT-002` ; ses entrées et hashes restent
  conservés dans la preuve du 29 août.

### Détail de `REPORT-004`

- **Objectif** : rendre la version comparative accessible dans le portail
  Portfolio avec une preuve exacte de l'artefact servi.
- **Périmètre** : génération SATS/ECHO, manifeste, copie HTML, navigation déjà
  existante, build du site, QA interactive et rapport daté.
- **Hors périmètre** : déploiement Cloudflare, calcul frontend, promotion de
  modèle et modification du dashboard IBKR.
- **Acceptation** : source, copie publique et build ont les mêmes hashes ; le
  multiselect, les colonnes KPI et les matrices bornées sont vérifiés sur une
  fenêtre réduite ; le manifeste conserve le statut candidat/non promu.
- **Validations** : génération réelle, hashes, contrat du manifeste, build
  Vite, routes HTTP, absence d'erreur console et documentation AlphaRank.
- **Impact** : remplacement d'une projection statique du même replay ; zéro
  changement de portefeuille ou de performance.
- **Rollback** : restaurer la copie site de `REPORT-002` depuis le commit
  Portfolio `7e66fa5` sans toucher aux runs AlphaRank.

### Détail de `REPORT-005`

- **Objectif** : faire du multiselect l'unique filtre de stratégies visible et
  rendre le drawdown aussi lisible que la croissance composée.
- **Périmètre** : cartes de synthèse, tableau des 33 KPI, matrices cumulées et
  annuelles, mise en page des deux graphiques et documentation du filtre.
- **Hors périmètre** : calcul de KPI, rendement, signal, portefeuille source,
  snapshot, benchmark et statut de promotion.
- **Acceptation** : avec deux courbes cochées, aucune troisième stratégie
  n'apparaît dans les cartes, le tableau, les légendes ou les matrices ; le
  drawdown occupe une ligne pleine largeur sous la croissance composée.
- **Validations** : tests HTML, syntaxe JavaScript, Ruff, documentation et QA
  navigateur sur une sélection de deux courbes.
- **Impact** : correction d'affichage uniquement ; aucun chiffre source ne
  change.
- **Rollback** : restaurer le rendu de `REPORT-003`, sans toucher au payload.

### Détail de `REPORT-006`

- **Objectif** : mesurer si combiner plusieurs méthodes diversifie réellement
  la volatilité et le drawdown face à SPY.
- **Périmètre** : toutes les combinaisons équipondérées des dix stratégies hors
  SPY, rééquilibrage mensuel, KPI et rendements pré-calculés, onglet interactif
  et méthodologie visible.
- **Hors périmètre** : poids libres, optimisation de poids, coût supplémentaire
  entre poches, fusion des holdings sous-jacents et promotion d'une combinaison.
- **Acceptation** : l'utilisateur coche les poches, voit leur poids égal, la
  courbe composée, le drawdown, CAGR, rendement, volatilité, Sharpe, Sortino et
  max drawdown contre SPY sur la fenêtre active ; aucun KPI n'est calculé en
  JavaScript.
- **Validations** : test de parité d'une combinaison contre le moteur commun,
  test du payload/HTML, taille de l'artefact, syntaxe JavaScript et QA navigateur.
- **Impact** : nouveau diagnostic post-hoc ; rendements sources et méthodes
  restent inchangés.
- **Rollback** : retirer l'onglet et le payload de combinaisons ; les séries
  individuelles restent identiques.

### Détail de `REPORT-007`

- **Objectif** : remplacer dans Portfolio le rapport mal interprété par la
  version corrigée et conserver une preuve de l'artefact exact.
- **Périmètre** : génération SATS/ECHO, hashes, copie statique, build Portfolio,
  QA et preuve datée.
- **Hors périmètre** : dashboard IBKR, déploiement Cloudflare, donnée ou modèle.
- **Acceptation** : source, copie publique et build sont byte-identiques ; les
  critères `REPORT-005/006` sont rejoués sur le fichier réellement servi.
- **Validations** : manifeste, hashes, build Vite, routes locales, console et
  documentation.
- **Impact** : publication d'une nouvelle projection du même replay.
- **Rollback** : restaurer la copie Portfolio du commit `71a73c5`.

### Détail de `REPORT-008`

- **Objectif** : séparer clairement la dépendance statistique entre stratégies
  de leur surperformance composée face au SPY.
- **Périmètre** : corrélations de Pearson des rendements mensuels entre les
  poches cochées, corrélation du portefeuille composé avec SPY et richesse
  relative `richesse portefeuille / richesse SPY` sur la fenêtre active.
- **Hors périmètre** : corrélation des niveaux de prix, optimisation des poids,
  interprétation causale de la corrélation et promotion d'une combinaison.
- **Acceptation** : la matrice contient uniquement les poches cochées ; le KPI
  de corrélation au SPY provient du moteur commun ; une courbe relative au-dessus
  de 1 indique que le portefeuille a davantage composé que SPY depuis le début
  de la fenêtre, sans être appelée corrélation.
- **Validations** : test de parité des corrélations, payload/HTML, syntaxe
  JavaScript, génération réelle et QA navigateur sur deux poches Boosting.
- **Impact** : nouvelles lectures d'un même replay ; aucun rendement, poids,
  signal ou portefeuille source ne change.
- **Rollback** : retirer la matrice, le KPI et la courbe relative sans toucher
  aux six KPI et aux deux graphiques existants.

### Détail de `REPORT-009`

- **Objectif** : publier les nouveaux diagnostics dans Portfolio avec leur
  preuve exacte.
- **Périmètre** : génération SATS/ECHO, hashes, copie statique, build Portfolio,
  QA de deux poches Boosting et preuve datée.
- **Hors périmètre** : dashboard IBKR, déploiement externe, donnée ou modèle.
- **Acceptation** : source, copie publique et build sont byte-identiques ; la
  corrélation entre poches, la corrélation au SPY et la richesse relative
  réagissent à la sélection et à la fenêtre sur le fichier réellement servi.
- **Validations** : manifeste, hashes, build Vite, route locale, interactions et
  documentation.
- **Impact** : publication d'une nouvelle projection du même replay.
- **Rollback** : restaurer la copie Portfolio du commit `4f16576`.

### Détail de `REPORT-010`

- **Objectif** : ne plus masquer le portefeuille mensuel encore en vigueur
  lorsque son rendement complet n'appartient pas encore au backtest réalisé.
- **Périmètre** : holdings live Boosting, agrégations Legacy courantes, preuve
  explicite de la dernière séance observée, payload, rendu HTML, tests et
  contrat de reporting.
- **Hors périmètre** : ajout d'un rendement mensuel incomplet aux KPI,
  recalcul de signal au milieu du mois, promotion d'une stratégie ou mutation
  d'un run source.
- **Acceptation** : les courbes et KPI restent arrêtés en juillet ; le panier
  détenu en août est visible pour les dix stratégies avec décision, détention,
  date de marché et statut « rendement non réalisé » distincts.
- **Validations** : test de non-régression payload/HTML, syntaxe JavaScript,
  Ruff, plafonds Python et documentation.
- **Impact** : correction de lecture uniquement ; scores, sélections, poids,
  rendements réalisés et hashes des replays restent inchangés.
- **Rollback** : retirer la vue courante et conserver la table historique
  bornée au dernier mois réalisé.

### Détail de `REPORT-011`

- **Objectif** : rendre la correction accessible dans le portail Portfolio
  avec une preuve exacte du portefeuille en vigueur au 28 août 2026.
- **Périmètre** : génération SATS/ECHO, évidence canonique de prolongation prix
  au 28 août, hashes, copie statique, build Portfolio, QA et preuve datée.
- **Hors périmètre** : nouveau signal fondé sur le mois d'août incomplet,
  dashboard IBKR, déploiement externe, donnée ou modèle.
- **Acceptation** : source et copie publique sont byte-identiques ; juillet
  reste la fin des performances et août apparaît comme portefeuille courant
  valorisable au 28 août, sans rendement mensuel inventé.
- **Validations** : manifeste, hashes, build Vite, route locale, interactions,
  inspection du payload et documentation.
- **Impact** : publication d'une nouvelle projection du même replay ; aucun
  changement économique des stratégies.
- **Rollback** : restaurer la copie Portfolio du commit `4fdc1b5`.

### Détail de `REPORT-012`

- **Objectif** : permettre de comparer une ou plusieurs stratégies et de créer
  un portefeuille composé depuis le même panneau, sans descendre vers une vue
  redondante pour retrouver période, cartes KPI, performance ou drawdown.
- **Périmètre** : mode simple/composé, sélecteurs synchronisés, cartes avec
  écarts explicites au SPY, vues graphiques performance/drawdown/relative,
  corrélations repliables, générateur statique, tests et contrat de reporting.
- **Hors périmètre** : nouveau KPI financier, poids libres, optimisation de
  combinaison, changement de rendement, signal, snapshot ou promotion.
- **Acceptation** : SPY reste toujours la référence ; basculer de stratégies à
  portefeuille composé conserve la fenêtre ; les mêmes cartes et le même
  panneau graphique se mettent à jour ; la surperformance est lisible par sa
  valeur et son état visuel ; aucun doublon du laboratoire ne subsiste.
- **Validations** : 18 tests reporting, Ruff, format, syntaxe JavaScript,
  génération réelle et contrôles documentaires passent ; le runtime DOM local
  valide les deux modes, les trois vues, les corrélations et une fenêtre de 96
  mois. Les sections économiques avant/après sont identiques, hash canonique
  `a91a6ffc09976f0a7a4ea1957b4bf6d0062546495e384b060767bdf0247b7ad3`.
  Le gate de taille ne porte plus de régression REPORT-012 ; ses deux alertes
  restantes concernent des fichiers SEC préexistants hors diff. La QA de la
  copie réellement servie relève de `REPORT-013`.
- **Impact** : interaction et rendu seulement ; aucun calcul économique, poids,
  portefeuille source, statut de modèle ou donnée n'est modifié.
- **Rollback** : restaurer le rendu séparé de `REPORT-011` ; le payload et les
  artefacts économiques sources restent inchangés.

### Détail de `REPORT-013`

- **Objectif** : rendre le studio unifié accessible depuis l'onglet Recherche
  de Portfolio avec la preuve exacte de l'artefact servi.
- **Périmètre** : régénération depuis le replay du 9 septembre, manifeste,
  copie publique Portfolio, build, QA et preuve datée AlphaRank.
- **Hors périmètre** : dashboard IBKR, déploiement externe, donnée, modèle,
  nouvelle recommandation ou promotion de combinaison.
- **Acceptation** : HTML source, copie publique et build sont byte-identiques ;
  période, sélection, composition, cartes et graphiques répondent dans la copie
  réellement servie, sans erreur console.
- **Validations** : HTML source/public/build byte-identiques au hash
  `46db35…5bba`, manifeste source/public byte-identique, build Vite et runtime
  DOM passés. La navigation automatisée `file://` a été refusée par la politique
  du navigateur ; la preuve documente explicitement cette limite et les
  contrôles substitutifs. Le validateur Portfolio reste rouge sur le dossier
  utilisateur non suivi `frontend/public/research/downloads/`, hors commit.
- **Impact** : publication d'une nouvelle projection du même replay ; aucun
  résultat économique source ne change.
- **Rollback** : restaurer la copie publique précédente ; le rapport source
  reste reproductible depuis ses chemins explicites.

### Détail de `REPORT-014`

- **Objectif** : proposer des compositions lisibles entre méthodes distinctes
  et visualiser les compromis rendement/volatilité et rendement/drawdown sur
  plusieurs fenêtres historiques comparables.
- **Périmètre** : Legacy Frequency, Boosting Top 5 et Boosting tendance Top 5 ;
  poids longs par pas de 5 %, somme à 100 %, plafond de 70 % par poche,
  rééquilibrage mensuel, KPI canoniques, points Pareto, profils volatilité
  minimale/Sharpe/Calmar, payload et HTML autonomes.
- **Hors périmètre** : levier, vente à découvert, optimisation sur les titres,
  variantes PE diagnostiques, nouveau signal, promotion d'une composition ou
  publication dans le dépôt Portfolio.
- **Acceptation** : le moteur Python pré-calcule chaque composition et chaque
  fenêtre ; JavaScript ne recalcule aucun KPI ; les stratégies seules et SPY
  restent visibles comme références ; 2010 est explicitement ramené au premier
  mois comparable d'août 2011 ; toute recommandation est qualifiée post-hoc.
- **Validations** : tests du simplexe, des frontières et des profils ; parité
  avec les KPI communs ; tests payload/HTML, syntaxe JavaScript, génération sur
  le replay du 24 octobre, contrôles documentaires et qualité ciblée. Quatre
  tests ciblés, Ruff, format Ruff, mypy et `node --check` sont verts ; la QA
  navigateur `file://` a été refusée par sa politique et n'a pas été contournée.
- **Impact** : nouveau diagnostic de composition uniquement ; aucun rendement,
  score, portefeuille source, snapshot ou statut de promotion n'est modifié.
- **Rollback** : retirer le mode frontières et son payload ; les modes
  stratégies et portefeuille composé de `REPORT-012` restent inchangés.

## 13. Lot RUN — remettre de l'ordre dans résultats et journaux

| ID | Action | Statut | Critère de fin |
| --- | --- | --- | --- |
| `RUNORG-001` | inventorier les 346 dossiers racine de `outputs/` par famille, date, statut et taille | fait | registre de 346 racines, 33,82 Go et 17 familles, sans inférence de statut depuis le nom |
| `RUNORG-002` | définir un chemin unique `outputs/<famille>/<run_id>/` | fait | convention `lower_snake_case` + identifiant UTC documentée et validée à exactement deux niveaux |
| `RUNORG-003` | séparer `candidate`, `validated`, `published` et `failed` dans le manifeste, pas dans des noms libres | fait | manifeste obligatoire dès l'initialisation, historique et transitions contrôlés, statut interdit dans le chemin |
| `RUNORG-004` | relier chaque journal au manifeste du run | fait | nouveaux journaux hashés dans le manifeste avec sidecar de retour ; 74 journaux historiques préservés sans appariement inventé |
| `RUNORG-005` | produire des pointeurs `latest` atomiques sans copier les résultats | fait | pointeur atomique vers un run publié, manifeste et arbre hashés, copie immuable du pointeur, zéro copie de résultat |
| `RUNORG-006` | mesurer les doublons exacts et proposer une rétention réversible | fait | 3 866 groupes SHA-256, 10 404 copies et 11,32 Go récupérables mesurés ; proposition réversible, zéro suppression |

## 13 bis. Remédiations de l'audit du 28 novembre 2026

Les priorités sont la reprise de `DATA-050`/`REPLAY-015`/`REPORT-033` sur le
calendrier mensuel déjà demandé, puis la référence causale. L'acquisition et
les corrections de code indépendantes avancent en parallèle. `DATA-048`
reste le rapprochement économique des sorties terminales et constitue un
prérequis de `REPLAY-017` avec `DATA-053/054` et `METH-012/013`. `METH-008/009`
restent les tâches existantes pour la poche complémentaire. Les stratégies
historiques servent de témoins scellés. Toute qualification prospective exige
une fenêtre nouvelle et mûre, définie avant observation.

| ID | Périmètre et limite | Acceptation et validation | Impact et retour arrière |
| --- | --- | --- | --- |
| `DOC-023` | Roadmap et runbook, suivi des remédiations et provenance des rapports | lots atomiques, dépendances et distinction production/candidat/suivi, contrôle documentaire et liens | documentation seule, revert ciblé |
| `QUAL-017` | configuration pytest et régression de collecte | la commande standard ignore les copies Python présentes dans `outputs/`, suites nommées toujours exécutables | tests seuls, revert configuration |
| `QUAL-018` | inventaires générés code, lecteurs de données et dossiers Python | validateurs des trois inventaires verts, génération au HEAD courant, aucun changement de moteur | métadonnées, restaurer les inventaires précédents |
| `QUAL-019` | typage de la validation du registre terminal | mypy et tests du registre verts, mêmes erreurs et valeurs observables | parité économique, revert code |
| `QUAL-020` | dépassements de taille actifs, comportement métier préservé | revue du diff et contrôle de taille vert sans relâcher les seuils, tests de caractérisation | parité économique, revert des extractions |
| `QUAL-021` | garde de type de la dernière séance du calendrier METH-013 | borne Date explicite, mypy et tests d'exécution verts | typage du replay candidat, parité des dates |
| `CODE-021` | défaut du CLI Boosting générique, CPCV explicite diagnostique, profil H6 intact | un run standard tient train et validation avant son test, garde de calendrier et tests de route | nouveaux runs R&D, anciens runs scellés conservés, revert du défaut |
| `CODE-022` | univers de prédiction du Boosting générique | supprimer une cotation future laisse scores et sélection à la décision inchangés, évaluation mûre et trous conservés | population scorée R&D, revert du découplage |
| `DATA-052` | reconstruction cumulative SEC et reprises transactionnelles | régression d'un delta SEC partiel, vérification des clés historiques et du cutoff, contrôle réel avant composition | nouveau candidat audité, archives conservées, retour à la dernière composition validée |
| `DATA-057` | branchement de la reprise cumulative dans le chemin nocturne, parent immuable explicite | le delta suit le parent hashé, révisions contrôlées avant export, reprise et rollback testés | comportement d'acquisition, conserver les reçus et l'ancien pointeur |
| `DATA-058` | rapprocher les sorties de successeur et documenter la preuve existante | inventaire de chaque refus, cours à l'ouverture et pièces des opérations, diagnostic des sources absentes | audit seulement, preuves datées |
| `METH-019` | porter la contrepartie terminale scellée à l'ouverture dans le journal et les poids prétrade | parts et cash réconciliés, aucune révision comptée deux fois, absence de source bloquante, parité historique conservée | nouveau scénario candidat, conserver la version strictement bloquante |
| `DATA-053` | membership daté, résolution au cutoff dans Legacy et Boosting | preuve primaire par événement, tests TSLA/ABNB/BX et mutation future, différentiel d'univers par mois | univers candidat, garder le CSV historique pour réplication |
| `DATA-054` | prix et alias liés à l'instrument, aucune imputation non sourcée | rapprocher chaque membre-mois sans prix, quantifier le résiduel et rejouer les cas matériels | données candidates, revenir à la carte d'identités précédente |
| `DATA-055` | protéger le chemin par défaut du Boosting générique, conserver la compatibilité de recherche explicite | déclarer l'absence de versions SEC et d'acceptation horodatée, tester le défaut sans ces entrées et le statut diagnostique du chemin large | features des nouveaux runs génériques, H6 commun et archives stables |
| `DATA-056` | reconstruire et sceller les versions historiques de filing, puis les brancher à la décision | un re-filing futur laisse les features passées identiques, horodatage SEC et délai opérationnel testés, couverture publiée | nouvel input fondamental candidat, profil prix conservé comme référence |
| `METH-012` | ordre causal v2, journal des refus, hypothèse de rendement inchangée | une mutation de cotation ou de suspension post-décision laisse rang et poids d'intention identiques, preuve de refus au cutoff d'exécution | aucun nouveau résultat publié, conserver la version v2 précédente |
| `METH-013` | comptabilité à l'ouverture pour titres et SPY | prix d'entrée/sortie cohérents, variation nocturne des titres sortants incluse, frais et NAV réconciliés | nouveaux rendements candidats, restaurer le scénario existant |
| `METH-014` | branchement du secteur historique dans un profil Legacy distinct | secteur résolu au signal exact, invariance au futur, attribution des changements de positions | variante candidate, garder le profil historique |
| `REPLAY-016` | frontière de publication, migration identique toujours vérifiable | imposer un reçu éligible lié à l'ancien et au nouveau snapshot, au cutoff et aux deux replays, refuser un reçu invalide | garde de publication, rollback par pointeur scellé |
| `REPLAY-017` | replay causal complet Legacy/Boosting/SPY et rapport canonique | poids, rendements, frais, couverture et écarts de vintage rapprochés, preuve HTML, résultats bloquants conservés | référence de recherche, promotion soumise aux gates |
| `METH-015` | momentum 12–1 sur le même univers causal | mutation du futur sans effet, calendrier et coûts identiques, référence ajoutée au replay | nouvelle référence R&D, ignorer la variante |
| `METH-016` | option de rétention en rang sur le replay candidat, même classement et équipondération | Top 10/20 et seuil de rétention configurables, sélection invariante aux rendements futurs, référence native conservée | règle R&D, désactiver l'option pour retrouver la référence |
| `METH-020` | replay de largeur et tampon sur la référence qualifiée | comparaison nette à risque, coûts et calendrier communs, détail concentration, risque et turnover | évaluation R&D, conserver les règles initiales |
| `METH-021` | remplacer les titres de Legacy par rang Boosting sur l'univers commun, avec les mêmes places et poids par secteur à chaque décision | parité du témoin Legacy, sélections indépendantes du réalisé, rapprochement des substitutions brut et net, replay et HTML canonique ou blocage sourcé | diagnostic R&D à données, modèle et production constants. Pour revenir à la référence, retirer le package de recherche de la comparaison. |
| `METH-022` | apprendre et comparer hors échantillon les classements H6 Ridge, CNN et LSTM sur les mêmes séquences de marché dans un package de recherche dédié | dates et maturité des cibles prouvées, mutation du futur, même univers, allocations et coûts, ordres appariés, HTML si valorisation complète ou reçu du refus | R&D sur une référence scellée. Utiliser le package de référence pour relire METH-021. |
| `DATA-074` | qualifier et calculer la rentabilité brute depuis des faits SEC/GAAP immuables, avec disponibilité, périodes comparables et identité explicites | mutations de révisions et de dépôts futurs, clés et unités contrôlées, couverture par mois et reçu hashé même si les sources sont insuffisantes | preuve de recherche sans publication. Le protocole prix reste autonome. |
| `METH-023` | comparer l'ajout du signal SEC aux mêmes modèles sur les mêmes clés, calendriers, poids et frais | ablation causale, journal des données manquantes, attribution et HTML canonique ou preuve de blocage économique | R&D. Rejouer le profil prix seul pour revenir au témoin. |
| `DATA-075` | conserver une release SEC des faits annuels directs et des intervalles d'identité avant dédoublonnage des révisions | provenance par accession, contrôles d'identité, de délais et de couverture, mutation du futur sans effet | préparer une source candidate pour `METH-023`. Conserver les exports SEC courants et leur historique. |
| `METH-024` | retirer le volume des entrées Ridge, CNN et LSTM et conserver le filtre commun de liquidité | séquences invariantes à l'absence de volume, mêmes clés et cibles H6, diagnostic apparié, journal des ouvertures et sorties s'il y a blocage | R&D sur le même snapshot. `METH-022` conserve la preuve antérieure prix et volume. |
| `METH-025` | tester le cash non rémunéré pour les achats refusés et une valorisation terminale documentée des positions détenues sur les ordres scellés `METH-024` | aucun achat fictif, poids et frais réconciliés, mêmes mois sur cinq bras et SPY, exceptions versionnées, journaux, validation et HTML canonique | scénario R&D. Rejouer `METH-024` pour le contrôle strict. |
| `METH-026` | allouer une union de signaux mensuels par Sharpe estimé | entrée générique à la décision, poids positifs ou nuls, 10 % maximum, doublons, causalité et schéma testés | recherche uniquement, sans changement des signaux. Retirer cette politique pour revenir aux poids sources. |
| `METH-017` | coûts dérivés des ordres nets, spread, liquidité et taille | rapprocher ordres/positions/cash et chiffrer des scénarios de coûts et de capacité | nouveaux coûts R&D, conserver la référence 10 pb |
| `METH-018` | protocole prospectif, variantes et critères figés | sceller le code, la fenêtre, les paramètres, les mesures et le traitement des essais multiples avant première décision | protocole R&D, toute révision ouvre une autre fenêtre |
| `REPLAY-018` | confirmation sur la période prospective mûre | résultats nets, bootstrap temporel, facteurs, attribution et rapport canonique avec critères de décision | preuve prospective, publication conditionnelle |
| `REPORT-034` | provenance visible dans le HTML et le service d'analyse | distinguer identités, dates et statuts du snapshot, des décisions et du suivi, parité des KPI et tests d'affichage | lecture uniquement, revert du rendu |

## 14. Ordre d'exécution et portes de décision

1. **Documentation** : terminer `DOC-*`, sans code ni donnée.
2. **Validation des normes** : le propriétaire approuve ou modifie
   `CONTRIBUTING.md`.
3. **Garde-fous** : exécuter `QUAL-*` avant les gros déplacements.
4. **Code et tests** : traiter `CODE-*` et `TESTORG-*` par risque, avec parité
   fonctionnelle et même collecte de tests.
5. **Données** : traiter `DATA-*` avec inventaires, hashes et retour arrière.
6. **Résultats** : traiter `RUNORG-*` une fois les nouveaux contrats stables.

La remise en ordre est terminée seulement lorsqu'un nouvel humain peut :

- trouver en moins de cinq minutes comment lancer Legacy ou Boosting ;
- identifier sans ambiguïté la donnée de production courante ;
- expliquer le trajet d'une valeur de sa source au portefeuille ;
- retrouver un run et ses journaux par un seul identifiant ;
- modifier un composant sans lire un fichier monolithique sans rapport avec sa
  tâche ;
- exécuter localement les mêmes contrôles que la CI.
