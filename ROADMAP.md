# Roadmap AlphaRank

Seule source des priorités actives. Les numéros restent stables pour retrouver
les critères dans la [roadmap archivée](docs/archive/roadmap_20261227.md).
Les travaux terminés figurent dans le [journal d’activité](docs/activity.md).
Le [registre méthodologique](METHODOLOGY_AUDIT_ROADMAP.md) explique les audits passés.

## 1. Par où reprendre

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
| 114 | `DATA-048` | rapprocher les sorties terminales scellées de leurs contreparties sourcées | Sourcer les montants, droits conditionnels et dates de NLSN et ABMD. | à faire |
| 121 | `DATA-050` | rafraîchir et composer le candidat SEC-only, prix arrêtés au 20 novembre | Revoir avec DATA-064 le rejet de cinq tables SEC et justifier chaque révision du candidat au 20/11/2026. | bloqué |
| 122 | `REPLAY-015` | réapprendre les méthodes classiques et auditer les anciens paniers | Après DATA-050, comparer titres et poids entre millésimes y compris le panier du 24/11/2026. | à faire |
| 123 | `REPORT-033` | livrer tous les paniers actualisés et le rapport complet | Après REPLAY-015, livrer le HTML complet avec le panier figé et ses justificatifs. | à faire |
| 132 | `DATA-053` | reconstruire le membership S&P 500 à la décision | Sourcer les événements TSLA, ABNB et BX et tester qu’un changement futur préserve les univers passés. | à faire |
| 133 | `DATA-054` | rapprocher les lacunes historiques au grain instrument | Rapprocher prix et alias pour chaque instrument et mois, quantifier les lacunes sans imputation. | à faire |
| 139 | `REPLAY-017` | sceller la référence commune à exécution causale | Après DATA-048, DATA-053 et DATA-054, rapprocher Legacy, Boosting et SPY avec les frais et les écarts entre millésimes. Livrer le HTML. | à faire |
| 142 | `METH-017` | simuler les coûts par ordre et la capacité du portefeuille | Comparer les coûts nets par ordre à plusieurs encours sous contraintes de liquidité. | à faire |
| 144 | `REPLAY-018` | évaluer les règles verrouillées sur des décisions nouvelles mûres | Préenregistrer la fenêtre et les règles, puis attendre la maturité des décisions inédites. | à faire |
| 146 | `DATA-056` | sélectionner les versions fondamentales disponibles à la décision | Tester qu’un amendement SEC futur laisse les variables passées intactes. Mesurer les délais et la couverture. | à faire |
| 151 | `METH-020` | comparer largeur et tampon de rotation à coûts comparables | Sur référence qualifiée, mesurer concentration et rotation à risque, calendrier et coûts communs. | à faire |
| 173 | `METH-023` | isoler l'apport de la rentabilité brute aux modèles de séquence | Attend les contextes annuels et identités historiques de DATA-075 avant comparaison à méthode constante. | bloqué |
| 174 | `DATA-075` | sceller les contextes annuels SEC versionnés par accession | Vérifier GrossProfit et Assets par accession, date de disponibilité et émetteur sur la grille METH-022. | à faire |
| 202 | `DOC-026` | retracer les grandes étapes techniques | lier chaque étape aux tâches et aux sources suivies | à faire |
| 203 | `DOC-027` | expliquer les décisions structurantes | relier chaque choix à sa raison et aux conséquences pour le code | à faire |
| 204 | `DOC-028` | guider la reprise sur un clone ou un poste configuré | tester la procédure sans données et détailler les prérequis locaux | à faire |
| 205 | `DOC-029` | aligner la procédure mensuelle sur la résolution de la source officielle | vérifier le chemin par défaut, isoler les exemples historiques SEC et les replays | à faire |
| 206 | `DOC-030` | aligner les contrats du rapport et du moteur de portefeuille | contrôler les chemins actifs et la frontière entre le navigateur et Python | à faire |
| 207 | `DOC-031` | organiser la prise en main en quinze minutes | contrôler la navigation, les liens et la reprise sur un clone propre | à faire |

## 3. Suivre une réalisation

Inscrire la tâche avant de commencer. Pour choisir son numéro et son identifiant,
vérifier les deux tableaux. Conserver le détail du périmètre et des validations
dans le contrat concerné ou sous le tableau pendant le travail. À la clôture,
transférer la ligne dans le [journal](docs/activity.md) avec sa preuve et l’état `fait`.
Appliquer le [standard Git](docs/standards/git.md) pour le commit unique, le push
immédiat sur `main` et la vérification distante.

### Passation et suivi d’activité

Les vérifications portent sur Git, les liens et les contrats. Ce lot ne change
aucune méthode économique, donnée ni priorité métier.

- `DOC-026` — Architecture et index. Vérifier la chronologie par Git. Retour à la carte seule.
- `DOC-027` — Architecture et index. Comparer les contrats au code. Retour aux contrats individuels.
- `DOC-028` — Procédures et liens, sans exécution de production. Retour aux commandes existantes.
- `DOC-029` — Runbook et index des données. Revue du code et tests ciblés. Retour à la procédure précédente.
- `DOC-030` — Documentation portefeuille et reporting. Vérifier les lecteurs, sans changer le moteur. Retour aux documents précédents.
- `DOC-031` — Entrées du dépôt et README de tests. Retour au parcours antérieur.
