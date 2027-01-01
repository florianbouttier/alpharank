# Roadmap AlphaRank

Seule source des priorités actives. Les numéros restent stables pour retrouver
les critères dans la [roadmap archivée](docs/archive/roadmap_20261227.md).
Les travaux terminés figurent dans le [journal d’activité](docs/activity.md).
Le [registre méthodologique](METHODOLOGY_AUDIT_ROADMAP.md) explique les audits passés.

## 1. Par où reprendre

**Objectif des travaux de portefeuille.** Mesurer la surperformance nette face
au SPY et le risque de perte qu’elle exige. Pour les comparaisons de méthodes
et de poids, appliquer les [critères de décision](docs/research_governance.md#objectif-économique)
sur la référence causale. Conserver les tests préenregistrés tels quels.

Suivre d’abord la demande en cours. L’ordre de l’audit du 28 novembre distingue
deux chantiers. Les travaux de décembre, dont `REPORT-035`, concernent d’autres dates.

1. **Millésime de novembre.** `DATA-050` bloque `REPLAY-015` puis `REPORT-033`.
   Confirmer que le cutoff du 20 novembre reste demandé avant de relancer ce lot.
2. **Référence causale.** Les rapprochements `DATA-048`, `DATA-053` et `DATA-054`
   peuvent avancer en parallèle. Ils conditionnent `REPLAY-017`. Traiter les coûts
   avant les comparaisons nettes et réserver `REPLAY-018` aux nouvelles observations.

Les travaux indépendants gardent leurs propres critères. En particulier, `DATA-075`
conditionne `METH-023`. Les essais de diversification de décembre ne clôturent pas `METH-009`.

## 2. Priorités actives

| N° | TASK-ID | Travail | Prochaine vérification ou dépendance | Statut |
| ---: | --- | --- | --- | --- |
| 46 | `METH-009` | rejouer le portefeuille combiné comme alternative de diversification | Après METH-008, comparer les poches de 10, 20 et 30 % à snapshot et frais communs avec bootstrap apparié. | à faire |
| 77 | `DATA-041` | figer la première observation de la frontière prix non publiée | Cas WDC, conserver les deux RAW et retrouver à la première observation les 78 lignes et poids exacts du panier d’août. | à faire |
| 78 | `QUAL-016` | rendre `nightly_ingestion.py --help` strictement sans effet | Tester la sortie de l’aide sans réseau, verrou ni écriture. | à faire |
| 114 | `DATA-048` | rapprocher les sorties terminales scellées de leurs contreparties sourcées | Rapprocher le cash NLSN déjà sourcé et les montants archivés. Établir la valeur du droit ABMD, la preuve de cotation SIVB/SIVBQ et les [autres sorties](docs/research/sector_champion_full_backtest_20261109.md#28-novembre-2026--ouvertures-des-successeurs-et-sorties-terminales-data-058). | à faire |
| 121 | `DATA-050` | rafraîchir et composer le candidat SEC-only, prix arrêtés au 20 novembre | Revoir avec DATA-064 le rejet de cinq tables SEC et justifier chaque révision du candidat au 20/11/2026. | bloqué |
| 122 | `REPLAY-015` | réapprendre les méthodes classiques et auditer les anciens paniers | Après DATA-050, rejouer la clôture d’octobre pour novembre. Dériver la dernière décision formée du run précédent et comparer titres et poids. Le [24 novembre](docs/research/data_refresh_replay_20261123.md#verdict-du-24-novembre) était la date d’achat envisagée. | à faire |
| 123 | `REPORT-033` | livrer tous les paniers actualisés et le rapport complet | Après REPLAY-015, livrer le HTML complet avec le panier figé et ses justificatifs. | à faire |
| 132 | `DATA-053` | reconstruire le membership S&P 500 à la décision | Sourcer les événements TSLA, ABNB et BX et tester qu’un changement futur préserve les univers passés. | à faire |
| 133 | `DATA-054` | rapprocher les lacunes historiques au grain instrument | Rapprocher prix et alias pour chaque instrument et mois, quantifier les lacunes sans imputation. | à faire |
| 139 | `REPLAY-017` | sceller la référence commune à exécution causale | Après DATA-048, DATA-053 et DATA-054, rapprocher Legacy, Boosting et SPY avec les frais et les écarts entre millésimes. Livrer le HTML. | à faire |
| 142 | `METH-017` | simuler les coûts par ordre et la capacité du portefeuille | Comparer les coûts nets par ordre à plusieurs encours sous contraintes de liquidité. | à faire |
| 144 | `REPLAY-018` | évaluer les règles verrouillées sur des décisions nouvelles mûres | Après qualification de REPLAY-017, sceller le reçu du [protocole METH-018](docs/research/sector_champion_full_backtest_20261109.md#test-unique-et-scellement) avant la première décision. Attendre 36 décisions consécutives arrivées à maturité. | à faire |
| 146 | `DATA-056` | sélectionner les versions fondamentales disponibles à la décision | Tester qu’un amendement SEC futur laisse les variables passées intactes. Mesurer les délais et la couverture. | à faire |
| 151 | `METH-020` | comparer largeur et tampon de rotation à coûts comparables | Sur référence qualifiée, mesurer concentration et rotation à risque, calendrier et coûts communs. | à faire |
| 173 | `METH-023` | isoler l'apport de la rentabilité brute aux modèles de séquence | Attend les contextes annuels et identités historiques de DATA-075 avant comparaison à méthode constante. | bloqué |
| 174 | `DATA-075` | sceller les contextes annuels SEC versionnés par accession | Vérifier GrossProfit et Assets par accession, date de disponibilité et émetteur sur la grille METH-022. | à faire |
| 215 | `REPORT-038` | compléter le [bilan des pertes face au SPY](docs/common_portfolio_backtest_engine.md#risque-de-perte-face-au-spy) dans le moteur commun et le HTML | Dater les pires mois et années en absolu et en écart au SPY, les drawdowns en capital et en richesse relative et les récupérations. Tester la parité Python et navigateur sur minima décalés, périodes partielles et lacunes. | à faire |

## 3. Suivre une réalisation

Inscrire la tâche avant de commencer. Pour choisir son numéro et son identifiant,
vérifier les deux tableaux et [l’historique Git](docs/architecture/evolution.md#retrouver-un-ancien-changement).
Conserver le détail du périmètre et des validations
dans le contrat concerné ou sous le tableau pendant le travail. À la clôture,
transférer la ligne dans le [journal](docs/activity.md) avec sa preuve et l’état `fait`.
Appliquer le [standard Git](docs/standards/git.md) pour le commit unique, le push
immédiat sur `main` et la vérification distante.
