# Standard de reporting des backtests AlphaRank

**Rôle : contrat canonique.** Ce document définit le rapport de performance
interactif commun à Legacy, Boosting et SPY. Les formules restent définies dans
[`common_portfolio_backtest_engine.md`](common_portfolio_backtest_engine.md).

## Objectif

Un rapport de backtest doit permettre de répondre dans une seule page à cinq
questions : quelle méthode est mesurée, sur quelle période, avec quelles
performances, avec quels portefeuilles et à partir de quelles données. Il ne
doit jamais transformer une variante R&D en recommandation ou en méthode
promue par la seule qualité de son affichage.

Pour conclure une comparaison, appliquer l’[objectif économique](research_governance.md#objectif-économique).
Présenter d’abord l’écart de CAGR net au SPY, puis les pertes absolues et
relatives, leurs dates et les corrélations. Expliquer le risque supplémentaire
pris pour le rendement obtenu. Les profils de frontière et le classement par
Sharpe restent descriptifs.

**Livrable utilisateur obligatoire : le HTML canonique complet.** Une demande
de performances, y compris un simple suivi prix, régénère ce rapport sans
perdre ses méthodes, filtres, KPI historiques, portefeuilles, composeur ou
frontières. Le tableau de chat, Markdown, CSV et JSON sont des compléments
techniques ; ils ne remplacent jamais le HTML. Réutiliser le générateur du
dépôt, pas une page réduite ou un second moteur de reporting.

## Architecture du dashboard

Le générateur commun utilise **React et Lightweight Charts**, sans Plotly.
Le même panneau réunit sélection des séries, dates libres, capital ou richesse
relative au SPY, drawdown quotidien en dessous, résumé KPI, tableaux complets,
model cards, composition et frontières. Les onglets Portefeuilles, Méthodes et
Sources gardent toutes les informations d'audit, sans obliger à redescendre une
longue page. Les HTML déjà archivés restent inchangés.

Le sélecteur global **Version du backtest** pilote l'ensemble du rapport :
analyse, portefeuilles, méthodes et sources. Il propose les vrais runs du
catalogue, pas les refontes du HTML. La dernière date de performance est visible
à côté du sélecteur ; la date de prix d'un suivi ne la remplace jamais.
Cette ligne affiche aussi le statut de recherche, l'identifiant de composition
et la dernière date des cours du snapshot. L'en-tête du panier figé expose
directement le mois de décision, le mois détenu et la date de valorisation.
Début/fin et Jour/Semaine/Mois restent des réglages de lecture dans la version.
L'onglet Versions expose les dates du replay central, du snapshot, de ses prix,
le code, les frais et les exceptions, puis la comparaison de deux archives
aux mêmes dates. Les chiffres et les fiches restent attachés à la dernière
comparaison appliquée quand le formulaire est modifié.

Toutes les stratégies disponibles et SPY sont visibles par défaut sur tout
l'historique de la version. La sélection par familles ou recherche permet de
réduire l'affichage. SPY reste fixe. L'onglet Portefeuilles affiche par défaut
toutes les positions du mois choisi avec leur stratégie et leurs poids.
Début et fin sont des champs calendrier au jour près, toujours visibles :
aucun preset annuel arbitraire ni menu limité aux années. Jour/semaine/mois
change la résolution visuelle, pas la fenêtre ou les KPI quotidiens.

Le survol expose simultanément les séries et le jour, capital et drawdown sont
synchronisés, et le zoom dispose d'une action explicite « Analyser cette plage »
pour appliquer ses dates aux KPI. Tant que cette action n'est pas effectuée,
le zoom n'est qu'une loupe et le filtre reste affiché. Les erreurs de requête
ne laissent jamais d'anciens chiffres présentés comme ceux des nouvelles dates.

### Frontend partagé et calcul hors ligne (`REPORT-035`)

`reporting/analysis_ui/` possède les sources React, CSS, bibliothèque financière,
notices et build verrouillé. Le bundle est embarqué, sans CDN, police distante
ou dépendance Node à l'ouverture. Le logo/lien TradingView et sa notice sont
conservés. Les anciens adaptateurs/scripts/styles Python du frontend ont été
retirés après inventaire des lecteurs ; ils sont récupérables dans Git,
notamment au commit `b658363`, et dans les anciens HTML autonomes.

`reporting/strategy_analysis/` embarque dans le HTML les ledgers scellés dans
un format compact, avec un calendrier commun par source. Le navigateur mesure
les fenêtres de dates libres, les compositions, corrélations et frontières
à partir de ces seules données. Les modules navigateur vivent sous
`portfolio/daily/` et leurs résultats sont comparés au moteur Python de référence.
Les séances sans observation, les clôtures estimées et la référence mensuelle
restent identifiables dans le calcul et dans l'interface.

Le fichier HTML suffit au calcul, y compris ouvert directement sans serveur.
L'API en lecture seule reste disponible pour la vérification et les anciens
rapports. Elle charge uniquement les ledgers hashés de la version, avec une
écoute limitée à `127.0.0.1` et un contrôle de l'en-tête Host. L'ouverture du
HTML et la navigation n'effectuent aucun appel réseau.

Sur mobile, la sélection se replie et les tables défilent localement. La page
reste complète, sans débordement global. Labels, focus clavier, états de
sélection, contrastes et thèmes clair/sombre font partie de la validation.

### Versions économiques et catalogue (`REPORT-030`)

Une version correspond à un ensemble cohérent de runs, snapshot, code,
configuration, stratégies, positions, frais et résultats scellés. Sa clé
économique ne dépend ni de la date de rendu du HTML, ni de son style, ni d'une
valorisation ultérieure d'un panier figé. Un téléchargement de prix destiné
seulement au suivi n'est donc pas un nouveau backtest.

Le générateur reçoit la version par défaut avec `--source-report` et les
archives explicitement retenues avec `--archive-report`, répétable. Il produit
un nouveau dossier immuable contenant les rapports complets, leurs ledgers,
leurs manifestes et `versions_catalog.json`. Il ne modifie pas les anciens
rapports. Aucune découverte par nom de dossier, récence ou pointeur de données
mutable ne remplace cette liste. Deux rendus de la même version sont refusés
comme doublon économique.

Le catalogue lie les chemins relatifs et les hashes des HTML et manifestes.
Le service vérifie ces liens, les identités économiques et la cohérence des
métadonnées embarquées avant d'ouvrir son port local. `?version=<identifiant>`
choisit uniquement une version déjà capturée ; chaque requête API porte le
même identifiant. Le catalogue complet doit être servi depuis son dossier
racine, pas depuis une de ses archives enfants isolée.

Le HTML racine embarque aussi les versions capturées sous forme compressée.
Il décompresse une version sur demande, sans charger de fichier voisin. Le
sélecteur et la comparaison de versions fonctionnent dans ce même fichier.
Les HTML enfants restent consultables et calculent leurs propres fenêtres.

`/api/version-comparison` appelle le moteur commun sur les **mêmes dates
demandées et effectives**, avec la même fréquence quotidienne ou mensuelle.
Une borne hors couverture ou un calendrier effectif différent est refusé,
jamais recadré silencieusement. Le suivi hypothétique n'entre pas dans cette
comparaison. Les seules stratégies communes sont comparées, les autres sont
nommées ; les titres/poids cibles différents sont comptés par panier/mois.
Ces rapprochements d'archives ne sont ni un réentraînement, ni l'audit causal
inter-vintages exigé lors d'un refresh.

Les différences de snapshot, code, conventions et frais sont visibles : une
différence n'est jamais attribuée automatiquement aux seules données. Les
archives sans politique de frontière ne reçoivent pas une politique inventée.
Date du replay central, date du snapshot, dernière séance prix et fin de
performance restent quatre repères distincts ; un rendu du 22 novembre ne
transforme pas un backtest arrêté au 30 septembre en backtest de novembre.

### Version de valorisation avec repli quotidien (`REPORT-032`)

La demande explicite du propriétaire active un **scénario estimé**, distinct du
run strict : `--valuation-policy last_observed_mark_v1` dans le générateur
existant. La convention versionnée `contracts.daily_valuation` entre dans
l'identité économique ; la date du replay central, les positions, poids, coûts
et données sources ne deviennent pas ceux d'un nouveau modèle. Le sélecteur
distingue « Repli quotidien (estimé) » de « Strict », y compris lorsque ces deux
versions proviennent du même replay. Les anciennes versions restent intactes.

Les règles de calcul sont celles du
[moteur commun](common_portfolio_backtest_engine.md#explicit-last-observed-mark-scenario-meth-011).
Seul le titre sans clôture conserve son dernier cours déjà connu pendant le
mois ; les autres varient. Ce n'est ni une vente réelle, ni une garantie de
cash récupérable, ni la valeur d'un droit conditionnel. Les risques peuvent
être sous-estimés, notamment lors d'une faillite ; `DATA-048` reste la correction
sourcée des contreparties, hors de ce scénario de reporting.

Le diagnostic se limite aux séries affichées et aux séances de la fenêtre,
ancre comprise. Il expose titre, poche, poids, séances, cours ajusté conservé
et date d'observation, avec journal détaillé et rapprochement des fins de mois.
Les lignes de KPI touchées portent « avec repli » ; compositions et frontières
utilisent le même ledger et conservent ce statut estimé. Le retour au strict
se fait par la version, pas par un sélecteur technique de données. Une sélection
sans point imputé n'est pas marquée comme affectée.

`daily_price_gaps.parquet` et `monthly_reconciliation.parquet` sont capturés et
hashés dans `analysis_manifest.json.audit_artifacts`. Le service revérifie leurs
hashes avant de servir les marques et écarts : aucun journal reconstruit depuis
une source mutable. Les rendements et KPI mensuels initiaux demeurent dans les
archives Sources ; ils ne remplacent pas les résultats journaliers du scénario.

La CLI applique la politique à la seule source par défaut ; chaque archive
conserve sa propre politique. Une source et sa copie stricte peuvent donc être
explicitement capturées ensemble sans être des doublons économiques. Aucun
téléchargement, entraînement ni signal supplémentaire n'est effectué par ce
replay de valorisation des positions scellées.

## Entrées obligatoires

Le générateur reçoit quatre chemins explicites :

1. un replay commun contenant `comparison_common_monthly.parquet`,
   `comparison_common_holdings.parquet` et son `manifest.json` ;
2. le run Legacy correspondant, afin d'exposer aussi l'agrégation
   `Combined_Equal` ;
3. le manifeste du snapshot immuable consommé par ce run ;
4. une preuve de prolongation prix explicitement nommée dont la dernière date
   de marché borne le portefeuille présenté comme « en vigueur ».

Aucun de ces chemins n'est résolu par récence, par nom de dossier ou par un
pointeur `latest`. Les fichiers et leurs hashes sont recopiés dans le manifeste
du rapport.

Le profil unifié `REPORT-019` ajoute deux chemins explicites,
`--sector-backtest-dir` et `--sector-history-dir`. Il montre les onze séries
standard plus les deux Top 5 sectoriels de `REPLAY-014` : Legacy Frequency et
Equal, Boosting natif et tendance en Top 5/10/15/20, Boosting natif et tendance
Top 5 sectoriel, et SPY total return. Les variantes Legacy PE expérimentales
du replay commun ne font pas partie du comparatif standard.

Les hashes du replay commun, des sorties sectorielles et des allocations
sources sont vérifiés. Les quatre références de `REPLAY-014` doivent être
identiques au replay commun avant de n'ajouter que les deux séries sectorielles.
La commande prépare `legacy_equal_common_monthly.parquet` en valorisant les
positions Equal figées au même calendrier, au même benchmark SPY et au même
coût par turnover que le replay commun. Cette étape précède le rendu et ne
reconstruit aucun signal. Le profil standard sans les deux options sectorielles
conserve son ancienne source Equal, à 0 bps dans ce run historique.

Les allocations non valorisées viennent des Parquet scellés du même run,
séparément des positions historiques. Un secteur absent du référentiel de
positions ne vaut jamais une concentration de 0 %.

`--rank-match-dir` ajoute la série historique de `METH-021` aux séries
habituelles. Le générateur vérifie les empreintes des données et la parité du
calendrier avec le replay commun. L'analyse et le service local utilisent la
référence mensuelle scellée, avec ses hypothèses de valorisation terminale.
La série appariée n'entre pas dans l'onglet du panier en vigueur.
Le [journal de recherche](research/legacy_boosting_rank_match_20261201.md)
documente les substitutions et les écarts de frais.

`METH-025` utilise le même rapport mensuel et son API locale sur une mart
de scénario séparée. Les filtres, KPI, compositions et combinaisons lisent
les rendements nets du moteur commun. La vue des sources indique les ordres
figés, les exceptions de cash et les hypothèses de sortie. La vue des
versions nomme la valorisation estimée, et le lot ne rejoint pas le catalogue
publié. [Recette METH-025](research/sequence_research_20261203.md#rejeu-cash-et-sorties-terminales-meth-025).

## KPI et filtres temporels

Les bornes sont personnalisables au jour près **dans la couverture annoncée
de la source choisie**. Le début est inclusif pour les rendements : le repère
initial est la clôture observée précédente, capital et richesse relative à 1,
drawdown à 0. Le premier rendement n'est jamais supprimé pour fabriquer ce
départ. Dates demandées, dates des séances effectives et date de base sont
distinguées ; fêtes et week-ends ne deviennent pas de fausses observations.

Les valorisations proviennent des prix ajustés et des positions scellées du même
snapshot, avec frais et poids dérivés explicités dans le
[contrat quotidien](common_portfolio_backtest_engine.md#daily-research-valuation-and-free-date-windows-report-023).
Aucun rendement mensuel n'est interpolé. En version stricte, les trous restent
visibles et rendent les risques quotidiens indisponibles, pas égaux à zéro.
La version explicitement estimée ci-dessus conserve ces trous dans son audit
et calcule les mesures sous l'hypothèse annoncée, sans réécrire les prix.

Les KPI quotidiens utilisent la même fenêtre que le graphique : CAGR sur durée
calendaire réelle, volatilité et statistiques de rendement sur 252 séances/an,
drawdown avec capital initial. Ils peuvent différer des anciens risques
mensuels, même lorsque le rendement total est identique. Les jours positifs et
VaR/CVaR sont bien journaliers ; ils ne sont pas étiquetés « mois ».

L'analyse affiche par défaut l'historique réalisé net de frais. Le suivi du
panier archivé est une action séparée dans le contexte de version, intitulée
« hors backtest » ; il conserve les prix des paniers figés, bruts de frais.
Un maintien au-delà du mois prévu est hypothétique. Aucun suivi récent n'est
ajouté aux rendements mensuels historiques ou présenté comme un nouveau signal.

Le résumé présente en premier l’écart de CAGR au SPY, puis le CAGR, le drawdown
maximal, la pire année en absolu et face au SPY, la corrélation et le nombre
d’années devant SPY. Le rendement cumulé et la volatilité complètent cette
lecture. Les années partielles restent
visibles mais ne déterminent pas les pires années complètes ni leur décompte.
Les indicateurs détaillés et leurs définitions restent accessibles dans le
même panneau. Un écart au SPY compare deux KPI de même fréquence et période ;
les mesures descriptives sans ordre économique restent neutres.

Une année complète dont les bornes sont manquantes reste comptée dans le nombre
d'années attendues ; elle ne disparaît pas pour rendre le ratio gagnant plus
favorable. Le résumé des pires années et années devant SPY est alors indisponible
avec le nombre d'années non calculables. En scénario réparable, les mêmes années
redeviennent calculables sous l'hypothèse de valorisation, explicitement estimée.

### Bilan des pertes face au SPY

En comparaison et en composition, sélectionner la série à examiner parmi les
courbes actives. Le panneau reprend les [mesures du moteur commun](common_portfolio_backtest_engine.md#risque-de-perte-face-au-spy)
sur la fenêtre choisie. Il précise la fréquence des rendements corrélés, les
frais simulés ou le suivi brut et signale les valorisations avec repli.

- Lire séparément les pertes du portefeuille, celles du SPY et la baisse du
  ratio des deux capitaux. L’écart des drawdowns maximaux est en points.
  Le bouton « Vs SPY » synchronise le graphique du ratio et son drawdown.
- « Plus forte baisse » et « Plus longue durée » peuvent désigner deux épisodes
  différents. La durée court du sommet au retour, en jours calendaires.
  « En cours » indique le minimum de jours observé à la dernière clôture.
- Pour le mois civil, l’année civile et les douze mois glissants, une ligne
  date le pire rendement, une autre date la plus forte sous-performance.
  Chaque ligne montre les deux rendements aux mêmes dates et leur écart en
  points. Les mois de baisse du SPY font aussi l’objet d’un décompte et
  d’une comparaison des rendements moyens.
- Les périodes de bord incomplètes sont exclues. Une borne manquante sur
  une période attendue laisse le minimum concerné indisponible. Une vue
  mensuelle peut masquer des pertes survenues en cours de mois.

Le 1er janvier 2027, `REPORT-038` a été contrôlé par des tests de parité
Python et navigateur, dont des minima décalés, une récupération inachevée,
des clôtures manquantes et une archive arrêtée le 15 décembre. Le rapport
autonome reprend les 13 séries sur 184 mois de la version de recherche
`bt-430dbb30cdf4b623` et les huit autres versions du catalogue. Les données
décompressées de la version principale et les huit archives embarquées sont
identiques à la source. Cette vérification ne rejoue aucune stratégie et ne
modifie ni les frais, ni les positions, ni le snapshot publié.

### Référence mensuelle conservée

Le cube historique `metric_windows` et ses 33 champs ne sont ni supprimés ni
recalculés côté navigateur. Il contient les fenêtres annuelles pré-calculées,
avec premier/dernier mois partiels. La vue « Archive mensuelle » est nommée
comme référence scellée distincte, jamais substituée à la sélection quotidienne.
Les API historiques peuvent demander le profil explicite `monthly_archive` ;
les CLI de reporting produisent désormais le journalier par défaut.

### Diagnostic des trous et repli explicite (`REPORT-028/029`)

Une mesure quotidienne indisponible ne signifie pas que toute l'histoire manque.
Le diagnostic nomme, pour les seules poches utilisées, le titre, le mois détenu,
les séances exactes absentes et le poids cible. Dans Frontières, les trois
poches du simplex définissent cette sélection ; dans Composer, les poches
cochées la définissent. Les références complètes, notamment SPY, restent
affichées même si aucun mélange n'est quotidiennement optimisable.

La lecture **Référence mensuelle · repli** de la même version mesure les rendements
mensuels déjà scellés selon le
[contrat commun](common_portfolio_backtest_engine.md#sealed-monthly-reference-report-028).
Son activation est volontaire, jamais automatique à la première donnée manquante.
Elle est proposée dans le diagnostic de couverture, pas dans un menu de versions
ou un sélecteur technique « Données ». L'action « Revenir au journalier » garde
les bornes choisies ; elle ne réinitialise pas la période à tout l'historique.
Elle conserve les portefeuilles et le snapshot mais ne crée aucun prix quotidien
et ne corrige pas les anciennes hypothèses de valorisation terminale.

Le bouton affiche ses bornes avant le clic : soit les mêmes bornes calendaires
complètes, soit uniquement les mois complets inclus dans une sélection partielle.
Le service refuse un intervalle mensuel non conforme, sans l'arrondir. Aucun
changement de source/période n'est appliqué par simple survol ou découverte du
trou. Les dates de formulaire modifiées mais non appliquées sont signalées,
distinctement de la fenêtre des résultats déjà calculés.

En repli, graphiques, KPI, model cards, composition et corrélations utilisent
la même grille mensuelle à 12 observations/an. Les labels VaR/CVaR, jours/mois
positifs et Pearson suivent cette fréquence ; aucun faux journalier ni bouton
« Analyser cette plage » au jour près n'est proposé pour un zoom mensuel.
Le journalier strict conserve ses dates libres et son ancienne absence de risque
sur un chemin incomplet. L'audit des trous reste consultable dans les deux modes.

## Laboratoire de portefeuille composé

Le composeur du panneau Analyse permet de cocher plusieurs
stratégies puis de comparer leur portefeuille au SPY. Chaque mois, 100 % du capital est réparti à parts
égales entre les poches cochées ; le poids de chaque poche vaut donc `1 / N` et
le rééquilibrage est mensuel. Les rendements d'entrée sont les `net_return` de
chaque stratégie, déjà diminués des frais facturés dans son propre replay.
Aucun coût supplémentaire de transfert entre poches n'est modélisé dans cette
première version ; cette limite doit rester visible à côté du sélecteur. Les
poches ne sont pas fusionnées au niveau des titres : si deux stratégies
détiennent la même action, cette exposition existe dans chacune de leurs
poches et contribue deux fois selon leurs poids respectifs.

Le profil standard compose dix poches (1 023 combinaisons). Le profil unifié
compose les deux Legacy et les quatre Top 5 (63 combinaisons), limitant le poids
du HTML autonome ; les Top 10/15/20 restent sélectionnables dans « Comparer ».
Les archives annuelles de `equal_weight_strategy_combination_grid()` restent
accessibles. Pour la vue quotidienne, `combine_daily_sleeves()` et
`daily_period_analysis()` définissent le calcul Python sur les dates choisies.
Dans le HTML autonome, [browser_sleeves.mjs](../src/alpharank/portfolio/daily/browser_sleeves.mjs)
compose les poches et [browser_analysis.mjs](../src/alpharank/portfolio/daily/browser_analysis.mjs)
mesure la fenêtre sur les mêmes données scellées. Les poids dérivent entre
rééquilibrages. En suivi récent, l’équipondération intervient à l’entrée du
panier figé, sans inventer de rééquilibrage mensuel.
Les textes de la sidebar, du bandeau de composition et des frontières suivent
cette même source via un helper de présentation partagé : le suivi récent ne
revendique jamais le rééquilibrage mensuel ni les frais nets de l'historique.
Ce laboratoire reste un diagnostic post-hoc non promu : il mesure la
diversification entre méthodes, il ne constitue ni une optimisation de poids
ni une nouvelle stratégie de production.

Deux lectures complémentaires sont obligatoires dans ce laboratoire :

- la corrélation de Pearson porte sur les rendements quotidiens, jamais sur les
  niveaux de richesse cumulée. Une matrice bornée par la fenêtre active contient
  uniquement les poches cochées ; le KPI du portefeuille composé mesure de la
  même façon sa corrélation avec les rendements du SPY. Une seconde matrice porte
  sur les rendements actifs `rendement poche - rendement SPY`. L'archive conserve
  séparément ses corrélations mensuelles ;
- la richesse relative n'est pas une corrélation. Pour chaque jour `t`, elle
  vaut `produit(1 + rendement portefeuille) / produit(1 + rendement SPY)` depuis
  le début de la fenêtre. Elle commence à 1 ; au-dessus de 1 le portefeuille a
  davantage composé que SPY, et sa pente indique la direction récente de la
  performance relative. Les pourcentages de performance ne sont jamais divisés
  directement entre eux.

Une corrélation faible ou négative signale une diversification historique plus
forte mais ne prouve ni la robustesse future ni l'intérêt économique de la
poche. Rendement, drawdown, coûts et concentration restent nécessaires pour
l'interprétation.

## Frontières efficientes entre stratégies

Le troisième mode du studio compare des pondérations entre trois poches
méthodologiquement distinctes : `Legacy · Frequency`, `Boosting · Top 5` et
`Boosting tendance · Top 5`. Il ne mélange pas les variantes Top 10/15/20, qui
sont des déclinaisons de concentration des mêmes signaux, ni les variantes PE
diagnostiques. Les contraintes sont fixes : poids longs, somme à 100 %, aucun
levier, pas de 5 %, plafond de 70 % par poche et rééquilibrage mensuel. Les
rendements d'entrée sont déjà nets des frais propres à chaque stratégie ; aucun
coût inter-poche supplémentaire n'est ajouté.

`daily_strategy_frontier()` évalue les 168 pondérations admissibles sur la
fenêtre quotidienne exacte. Dans le HTML autonome, `strategyFrontier()`
recalcule les indicateurs et les profils de cette grille. Le
[test de parité](../tests/unit/reporting/test_daily_analysis_service.py)
compare les résultats à Python sur la même fenêtre. L’archive conserve aussi
la grille mensuelle `constrained_strategy_frontier_grid()` et ses fenêtres annuelles.
Le premier graphique montre le CAGR face à la valeur absolue du drawdown
maximal, le second face à la volatilité annualisée. Un point appartient à la
frontière si aucune autre composition n'offre simultanément un risque inférieur
ou égal et un CAGR supérieur ou égal, avec au moins une inégalité stricte.

Trois profils descriptifs sont présentés sur chaque fenêtre : volatilité
minimale, Sharpe maximal et Calmar maximal, lorsque ces métriques sont définies
(aucun faux Calmar si le drawdown est nul). Les égalités sont départagées de
façon déterministe par le second critère de risque puis par l'ordre des poids.
Ces profils sont sélectionnés après observation de la fenêtre : ils constituent
un diagnostic post-hoc, pas une règle causale, un conseil d'investissement ou
une promotion. Une allocation promouvable exigerait une sélection walk-forward
sur la seule histoire disponible à chaque décision, des frais de transfert
inter-poches et une validation temporelle scellée.

Le tableau multi-horizon expose 2010, 2015, 2020, 2023 et 2025 jusqu'au dernier
mois commun lorsque ces fenêtres existent. L'historique comparable commence en
août 2011 : la ligne demandée « 2010 à aujourd'hui » affiche donc explicitement
août 2011 comme début effectif et n'invente aucun mois antérieur.

Les mêmes cartes, graphiques, tiroirs KPI et model cards sont alimentés par la
combinaison active et SPY. La matrice de corrélation entre poches reste dans un
tiroir propre au mode composé. Le rapport expose au minimum :

- rendement total, CAGR, volatilité, Sharpe, drawdown et jours positifs ;
- Sortino, Calmar, alpha, bêta, corrélation, tracking error et information ratio ;
- VaR, CVaR, Omega, captures haussière et baissière, asymétrie et kurtosis ;
- turnover, coûts facturés, nombre de positions et concentrations maximales.

Une concentration sectorielle n'est affichée que si chaque holding de la
stratégie porte un secteur observable. Une colonne secteur absente ou nulle
produit `indisponible`, jamais un faux secteur unique à 100 %.

## Model cards cumulées et annuelles

Deux matrices restent disponibles pour CAGR, volatilité et max drawdown :
cumul depuis chaque année jusqu'à la fin choisie, puis chaque année isolée.
Elles utilisent uniquement les stratégies cochées, SPY et les années de la
fenêtre active. La première et la dernière année respectent les bornes exactes
personnalisées ; aucun janvier ou décembre hors fenêtre n'est réintroduit.

Dans le rapport autonome, [browser_statistics.mjs](../src/alpharank/portfolio/daily/browser_statistics.mjs)
calcule les matrices selon la référence Python. En annuel isolé, la lecture
rendement/CAGR affiche le rendement effectivement composé de l'année, sans
extrapoler une année de bord partielle. Les mesures de risque restent
quotidiennes et deviennent null si le chemin nécessaire est incomplet.

La palette Viridis reste un encodage visuel, avec valeur numérique dans chaque
cellule. Les anciennes matrices mensuelles restent dans l'archive de référence.
L'histoire comparable commence en août 2011 : aucun mois OOS antérieur n'est
inventé pour répondre à une demande « depuis 2010 ».

## Portefeuille en vigueur

Le dernier mois de performance entièrement réalisé et le portefeuille encore
détenu sont deux objets distincts. Le rapport conserve les courbes, KPI et
model cards jusqu'au dernier mois complet, puis affiche séparément le panier en
vigueur lorsque son `holding_month` est postérieur.

Cette vue expose obligatoirement la dernière séance observée, le mois de
décision, le mois de détention et le statut `rendement mensuel non réalisé`.
Elle lit les holdings live Boosting et les agrégations courantes Legacy du run
explicitement fourni. La date « en vigueur au » provient du maximum de la
preuve prix explicite et doit appartenir au mois de détention ; elle n'est
jamais déduite de l'heure du navigateur ou du nom d'un dossier. Aucun rendement
partiel du mois n'entre dans les KPI et aucun nouveau signal de milieu de mois
n'est inventé.

Dans le profil sectoriel, « Dernier panier du replay » désigne un panier figé
et non un portefeuille en vigueur au moment de la consultation. L'état
`archived_replay_return_pending` signifie seulement que son rendement n'a pas
été évalué par ce replay ; des prix plus récents n'étendent pas ses KPI.

Un suivi prix seul utilise `scripts/research/value_frozen_portfolios.py`, un
rapport source et un reçu RAW nommés explicitement. Il produit par défaut un
nouveau `backtest_performance_report.html` complet et son manifeste, ainsi que
les compléments Markdown/CSV/Parquet, sans réécrire le HTML source historique.
Le [contrat de valorisation](common_portfolio_backtest_engine.md#frozen-basket-price-valuation)
impose les poids dérivés depuis l'entrée, les dates communes à SPY et le libellé
« maintien hypothétique » après le mois prévu. Ce suivi ne remplace ni un
refresh complet des entrées modèles, ni le contrôle inter-vintages obligatoire
lors d'un tel refresh.

Dans le même studio, le suivi séparé du panier archivé choisit une fenêtre datée et les
mêmes courbes que le comparateur. Performance, drawdown quotidien et richesse
relative au SPY sont pré-calculés par le moteur portefeuille ; le survol donne
le jour exact. Les KPI de ce suivi utilisent la fréquence quotidienne et
signalent la brièveté de l'échantillon ; un CAGR annualisé n'est pas une
prévision. Cette source reste brute de frais, hypothétique après le mois prévu,
et séparée du backtest historique net de frais et de ses 33 KPI mensuels archivés.
Une carte Méthodes expose aussi le pseudo-code du suivi prix et ses limites.

`outputs/performance_reports/index.html` est l'entrée locale stable : elle
désigne le dernier HTML complet généré par le suivi, sans écraser les rapports
datés. Seul cet index identifié comme appartenant au générateur est remplacé,
atomiquement ; une page préexistante étrangère fait échouer sa mise à jour.
Le lien stable renvoie au HTML complet. Une fenêtre quotidienne renseignée
dans ce fichier se calcule dans le navigateur, même sans connexion.

## Portefeuilles historiques

Chaque panier affiche la stratégie, le mois de décision, le mois de détention,
le ticker, le poids cible, le rang et le score lorsqu'ils existent, le secteur,
le nombre de votes Legacy et le rendement réalisé. Le rendement réalisé est une
information d'audit affichée après la sélection ; il ne sert jamais à choisir
les positions.

Les filtres stratégie, mois et ticker doivent permettre de retrouver toute
ligne du Parquet de holdings source. L'export CSV est construit depuis ces
lignes sans enrichissement externe.

## Méthodologies et statuts

La page décrit au minimum Legacy Frequency, Legacy Equal, Boosting natif,
Boosting filtré par tendance et SPY. Elle rappelle le pseudo-code, le statut de
promotion, la décision en `t`, la détention en `t+1`, le coût de 10 points de
base multiplié par le turnover et la règle d'arrêt sur rendement sélectionné
manquant.

La source détaillée des signaux reste
[`legacy_boosting_methodology.md`](legacy_boosting_methodology.md). Le rapport
est une projection de lecture, pas une nouvelle définition de la méthode.
Le profil sectoriel ajoute une carte qui reprend la règle des cinq titres de
cinq secteurs et affiche les onze libellés lus dans la taxonomie versionnée.
Le [contrat portefeuille](common_portfolio_backtest_engine.md#canonical-holdings-contract)
définit cette règle et liste les secteurs autorisés.

## Publication dans le site Portfolio

AlphaRank génère le HTML complet, ses manifestes et ses ledgers hashés sous
`outputs/performance_reports/<run_id>/`. Le service local charge uniquement ces
artefacts immuables. Portfolio peut afficher une copie du HTML autonome, qui
emporte le même lecteur de ledgers et les mêmes règles de dates libres. Le site
consommateur n'a pas d'implémentation financière propre. La publication distante
reste une opération distincte.

Commande canonique :

```bash
python scripts/research/build_backtest_performance_report.py \
  --common-replay-dir <replay-commun> \
  --legacy-run-dir <run-legacy> \
  --snapshot-manifest <snapshot-manifest.json> \
  --portfolio-as-of-evidence <price-return-extension-audit.parquet> \
  --output-dir outputs/performance_reports/<run-id>
```

Pour reconstruire l'analyse quotidienne depuis un rapport complet scellé,
sans téléchargement ni relance des modèles :

```bash
python scripts/research/build_daily_performance_report.py \
  --source-report outputs/performance_reports/<source>/backtest_performance_report.html \
  --archive-report outputs/performance_reports/<ancienne-version>/backtest_performance_report.html \
  --output-dir outputs/performance_reports/<nouveau-run>
python scripts/research/serve_performance_report.py \
  --report-dir outputs/performance_reports/<nouveau-run> --port 8765
```

Ouvrir `http://127.0.0.1:8765/`. Les CLI de génération et de suivi prix utilisent
`--analysis-frequency daily` par défaut ; `monthly_archive` est un profil
historique nommé, pas un repli silencieux sur une fenêtre annuelle.

## Validation et preuve

Un nouveau standard ou une nouvelle version du payload exige : tests du moteur
de KPI, test du payload, vérification de la syntaxe JavaScript, génération sur
un replay réel, manifeste hashé, vérification des combinaisons et changements
de fenêtre dans le vrai service et le navigateur, build React verrouillé,
validation documentaire et contrôle des licences embarquées. La QA vérifie
dates de milieu de mois, base 1, journalier, composition, frontières, source
récente distincte, erreurs sans chiffres périmés, archives complètes et mobile.
Elle vérifie aussi le passage aller-retour entre versions dans tous les onglets,
l'identifiant envoyé et reçu par l'API, la comparaison quotidienne/mensuelle,
ses exceptions de frais et le refus d'une borne hors couverture sans ancien
chiffre substitué. Un ancien run sans frontière ne propose pas une politique
inventée et son archive mensuelle reste lisible.
Un build consommateur est requis si ce consommateur change ; une tâche locale
ne modifie pas Portfolio. L'artefact généré reste ignoré par Git dans AlphaRank ; son run,
son snapshot, ses hashes et son statut sont conservés dans un rapport daté sous
`docs/research/`.

## Avant achat

Le [générateur](../src/alpharank/reporting/purchase_review.py)
`write_purchase_review(source_report, market_json, destination, local_scenario=...)`
joint la simulation en tête d’un nouveau HTML complet. Le HTML source scellé,
ses méthodes, filtres, indicateurs, versions et dates restent intacts. Le
répertoire de destination doit être neuf. Pour le jeu de décembre, voir
[les sources et contrôles](research/data_refresh_replay_20261226.md#lecture-avant-achat-du-28-décembre-2026).

- Le marché fournit la date, trois bornes, SPY, le change de référence et les
  données par instrument. Chaque ligne porte un poids, une devise de cotation,
  une clôture brute, une série ajustée et les comptes datés ou la composition
  du fonds. Un poids nul identifie une ligne à conserver, exclue de l’arrondi.
- Le scénario local indique `asOf` au format ISO, `budget` et `reserve` en EUR,
  `fx` en USD par EUR et `locked`, dictionnaire des quantités par symbole.
  Le moteur [de simulation](../src/alpharank/portfolio/daily/browser_purchase.mjs)
  utilise le budget hors réserve pour les achats en unités entières. Il retient
  parmi les deux entiers voisins de chaque cible le panier finançable qui
  minimise la somme des écarts au carré en euros, solde inutilisé compris.
  Le calcul est limité à vingt achats et ne transmet aucun ordre.
- Le poids direct a pour dénominateur le budget complet plus les positions
  conservées. La décomposition sectorielle remplace chaque ETF par ses
  sous-jacents. La colonne « Avec ETF » ajoute à l’émetteur ses parts
  indirectes. Ne jamais la sommer avec le poids des fonds.
- Les données du compte restent dans `mon_portefeuille.html` et
  `backtest_performance_report.html` locaux. `avant_achat.html` est la seule
  copie partageable. Elle s’ouvre sur un exemple et accepte un fichier privé
  lu en mémoire. Aucun scénario personnel ne doit rejoindre Git ou le site.

## Journaliser une recommandation

Le [journal des recommandations](research/recommendations.md) conserve les
décisions AlphaRank communiquées, y compris dans le chat. La première fiche
reprend la cible du 28 décembre 2026 à partir de ses preuves. Les études
antérieures restent dans le [catalogue de recherche](research/README.md).
Le [panier bloqué en novembre](research/data_refresh_replay_20261123.md#verdict-du-24-novembre),
les [scénarios du 7 décembre](research/data_refresh_replay_20261206.md#rapport-et-entrée-hypothétique-du-lundi)
et les mois reconstruits par un backtest ne constituent pas une suite de
recommandations émises à ces dates.

### Avant de décider

1. Identifier la demande, le périmètre, la devise et la date de décision.
   Relire les fiches liées au même mandat, leurs corrections et les preuves
   dans le [journal d’activité](activity.md). Une consultation cite la fiche.
   Une nouvelle décision prend un identifiant `RECO-*` libre dans la
   [roadmap](../ROADMAP.md), y compris si elle confirme les mêmes poids.
2. Distinguer la [production mensuelle Legacy](monthly_portfolio_runbook.md)
   d’une étude anticipée ou mixte. Pour cette dernière, vérifier séparément
   les [signaux Legacy et Boosting](legacy_boosting_methodology.md), les dates
   de disponibilité, l’univers, les exclusions, les votes, les rangs et les
   [règles d’allocation](common_portfolio_backtest_engine.md). Comparer les
   variantes à données, calendrier et coûts identiques selon les
   [critères de décision](research_governance.md#objectif-économique).
   Une étude de plafond, de corrélation ou de Sharpe ne modifie pas à elle
   seule la méthode retenue.
3. Vérifier les manifestes, les empreintes des reçus et le statut des contrôles
   du [replay](data_refresh_replay_contract.md). Conserver les pièces de chaque
   tentative dans un emplacement distinct, y compris après un échec. Si une
   preuve manque, consigner le blocage et le prochain contrôle dans la roadmap.
   Ne pas déduire une nouvelle décision de l’accueil, de la date d’un fichier
   ou des achats du compte.

### Conserver la décision

Ajouter en fin de journal une ligne vide, puis un titre `## RECO-...` identique
à la tâche. Reprendre les dix champs de la [première fiche](research/recommendations.md#reco-001)
dans le même ordre, une puce par champ. Réserver les sous-titres de niveau
trois au détail de la fiche.

| Champ | Information à conserver |
| --- | --- |
| Diffusion | Date de la proposition au format AAAA-MM-JJ. Pour une reprise historique, préciser aussi la date de reconstitution dans le détail. |
| Signal | Instant économique avec fuseau, date de connaissance, calendrier, horizon et entrée envisagée. |
| Statut | Production ou recherche, provisoire ou validée, restrictions de publication. |
| Filiation | Après la fiche d’origine, écrire `succède à RECO-001`, `confirme RECO-001`, `corrige RECO-001` ou `retire RECO-001` avec l’identifiant réellement visé. |
| Motif | Objectif, justification, options écartées et écarts de titres ou de poids par rapport à la fiche visée. |
| Méthode | Versions des stratégies, paramètres, contraintes, devise, benchmark, frais et règles de consolidation. |
| Cible | Détail complet avant arrondi par instrument et par source, ETF et liquidités inclus. Un retrait explicite indique la portée du retrait. |
| Sources | Liens vers les preuves datées, code, snapshot ou candidat, run, modèle et reçus identifiables sans pointeur mobile. |
| Empreinte | SHA-256 du reçu de décision en minuscules entre accents graves. Pour un retrait, identifier et sceller aussi la justification. |
| Limites | Données tardives, contrôles échoués, hypothèses d’exécution, risques et résultats encore inconnus. |

Rapprocher chaque ligne du reçu, les doublons, les totaux par poche et le
total de 100 % avec les liquidités. Vérifier séparément la concentration et
les corrélations des rendements bruts et relatifs à SPY. Conserver les poids
exacts ou leur règle de calcul. Garder hors Git les montants personnels,
positions du compte, ordres, identifiants et relevés. Leur rapprochement et
le débrief quotidien relèvent du dépôt Portfolio.

Appliquer le [cycle Git](standards/git.md#16-contrôle-du-lien-entre-tâche-et-commit)
avec un lien vers la fiche dans le journal d’activité. Vérifier le push et la
clôture avant de citer la fiche comme publiée. Si une erreur apparaît, ajouter
une fiche liée, même à date identique. Pour revenir à une cible antérieure,
documenter explicitement la nouvelle décision et sa justification. Conserver
les reçus, fichiers et fiches d’origine. Un nouveau rendu à cible inchangée
se trace dans sa tâche de rapport sans dupliquer la décision.

## Accueil public AlphaRank

[AlphaRank](https://alpharank.net/) présente en premier la dernière cible de
recherche vérifiée. Le suivi du compte s’ouvre uniquement sur demande.
Le portefeuille proposé réunit 20 % de Legacy Frequency, 20 % de Boosting H6
Top 10, 40 % de S&P 500 et 20 % d’Europe. Les votes et rangs des deux sélections
sont rapprochés ligne à ligne des poids de la vue avant achat. Une action
commune ne forme qu’une ligne. Les mouvements ne comptent pas la substitution
des ETF SPY et VGK du test par les deux supports européens.

### Mettre à jour la rubrique

Pour une nouvelle cible, [journaliser la décision](#journaliser-une-recommandation)
et rapprocher la fiche des pièces publiées avant la synchronisation du site.

1. Préparer explicitement le replay, le reçu de sélection anticipée et la
   [vue avant achat](#avant-achat) du même candidat. Le quatrième paquet,
   facultatif, donne le point provisoire du mois en cours. Aucun choix selon
   la date d’un fichier. Les horloges, la composition et les empreintes des
   entrées doivent correspondre. Une autre politique de sélection ou de
   calendrier nécessite son propre contrat avant publication.
2. Après modification de l’interface, exécuter `npm run build`, `npm test` et
   `npm run format:check` depuis `src/alpharank/reporting/analysis_ui/`.
   Lancer ensuite [le générateur](../scripts/research/build_portfolio_portal.py)
   suivant [l’exemple contrôlé](research/data_refresh_replay_20261226.md#accueil-alpharank-du-28-décembre-2026).
3. Dans le dépôt consommateur Portfolio, exécuter
   `.venv/bin/python scripts/sync_alpharank_portal.py`. Le build du site
   appelle aussi cette commande après Vite. La synchronisation installe le
   rapport et le ZIP vérifiés avant de remplacer `/research/index.html`.
   Contrôler les trois empreintes servies, les onglets et le retour au compte.
   La date change à chaque publication validée, sans relancer de modèle
   lorsqu’un lecteur ouvre la page.

### Fichiers et reprise

`outputs/alpharank_portal/current.json` est un pointeur de présentation
indépendant du manifeste de production. Il référence une page autonome
`accueil-*.html`, le rapport complet `backtest-*.html` et l’archive
`donnees-*.zip`. Conserver les fichiers versionnés et leurs reçus à côté
du pointeur. Le générateur refuse un retour de date et vérifie les fichiers
déjà présents. Pour une restauration explicite, vérifier le reçu
`accueil-*.json` précédent et les trois SHA-256, puis réinstaller ce reçu
comme `current.json` par remplacement atomique et resynchroniser le site.

Le rapport complet conserve les versions économiques et l’analyse interactive.
Le ZIP ne contient que les CSV de recherche autorisés, leurs empreintes et
la date du signal. Aucun répertoire de travail ne doit être publié en bloc.
Le navigateur lit la simulation sans scénario individuel. Les imports de
positions, montants, quantités et feuilles d’ordres restent privés.

Le moteur quotidien produit les statistiques et les fenêtres mensuelles.
Une clôture estimée conserve son indicateur. Un mois encore ouvert garde un
rendement final nul au sens de `null`, distinct de 0 %. Si un point provisoire
est fourni, vérifier le mois, la date de décision, chaque poids et la devise
avant de le montrer à part. Ni ce point ni le signal anticipé ne prolongent
la courbe de performance clôturée.
