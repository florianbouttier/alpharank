# Composant frontal d'analyse de stratégies

Responsabilité : interface React d'analyse des stratégies, graphiques financiers
Lightweight Charts, tableaux et navigation du rapport canonique.

Entrées : payload source complet, ledgers scellés, état initial du moteur Python
et versions compressées. Le module expose `AlphaRankAnalysis.mount(element,
payload)` et transmet les fenêtres au moteur navigateur de `portfolio/daily/`.

Sorties : bundle autonome, styles, survol/zoom et filtres. Aucun Plotly, CDN ou
police distante. `client.jsx`, `charts.jsx`, `tables.jsx`, `audit.jsx` et
`format.js` séparent état, graphiques, mesures, audit et formatage ;
`losses.jsx` présente les baisses, récupérations et pires périodes face au SPY
pour chaque série ou portefeuille composé. `controls.jsx` porte les
bornes/fréquences et `coverage.jsx` le diagnostic
titre/séance et le choix explicite du repli mensuel. `versions.jsx` porte le
sélecteur global des vrais runs, leurs fiches de provenance, la navigation
HTTP/fichier et leur comparaison aux mêmes dates. `offline_versions.js` ouvre
une version embarquée à la demande. Le suivi
du panier figé reste explicitement hors backtest ; aucun menu de sources
techniques ne remplace le choix de version. Le bundle
construit est versionné pour que le rendu Python et la wheel fonctionnent sans
Node ni réseau ; le code maintenu reste dans ces sources.

Construction reproductible : `npm ci`, `npm test`, `npm run format:check`,
`npm run build`. Versions exactes dans `package.json` et `package-lock.json` ;
notices complètes dans `THIRD_PARTY_LICENSES.txt`, attribution TradingView visible.

Dossiers enfants : aucun.

Interdit ici : acquisition, sélection de titres, formules financières dans les
composants, interpolation d'un trou ou changement de données. Jour/semaine/mois
ne changent que la résolution d'affichage.
Une référence mensuelle reçue du moteur reste mensuelle à l'écran : son repli
ne produit ni des cours quotidiens ni une estimation silencieuse d'un risque.

`purchase.jsx` affiche la rubrique facultative [Avant achat](../../../../docs/performance_reporting_standard.md#avant-achat).
Le même composant sert la copie anonyme et la simulation privée. Les mesures
et le dimensionnement proviennent du moteur quotidien. Aucune saisie du
compte ne rejoint le stockage du navigateur ou le réseau.

`portal.jsx` affiche la dernière cible, les mois, les résultats du moteur et la
bibliothèque. `portal.js` prépare les statuts, les mouvements des actions et
les exports. La simulation `purchase.jsx` reste montée après ouverture afin de
conserver la saisie locale entre rubriques. Le [contrat de publication](../../../../docs/performance_reporting_standard.md#accueil-public-alpharank)
décrit les fichiers transmis au site et les données strictement locales.
