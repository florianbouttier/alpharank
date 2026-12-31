# Recherche reproductible

Ce dossier contient le registre chronologique Boosting et des packages
d'expérience datés. Il ne remplace pas les contrats méthodologiques courants.

- [Historique des recommandations](recommendations.md) pour retrouver chaque
  cible communiquée, ses origines et ses éventuelles corrections.
- `boosting_signal_copy_model_catalog.md` : synthèse courante et index des
  décisions Boosting/Legacy-copy.
- `boosting_signal_copy_log_20260614_20260627.md` : premiers diagnostics,
  modèles teacher et allocation autonome.
- `boosting_signal_copy_log_20260725_20260726.md` : correction anti-fuite et
  challengers verrouillés.
- `boosting_signal_copy_log_20260727_20260812.md` : dashboards, moteur commun et
  replays alignés.
- `boosting_signal_copy_log_20260820.md` : convention de clôture, SHAP et
  anomalie d'identité SNDK.
- `data_refresh_replay_20260824_20260825.md` : refresh intégral bloqué sur les
  révisions Yahoo et preuve d'identité des replays Legacy/Boosting sur le
  snapshot publié.
- `data_refresh_replay_20260827.md` : refresh intégral jusqu'au 26 août,
  replays same-code et ablation qui attribue le blocage `CVC.US` au package
  SEC candidat, sans promotion.
- `data_refresh_replay_20260909.md` : refresh complet au 4 septembre, replays
  same-code, parité exacte du portefeuille fin juillet et attribution causale
  du drift de juin aux changements S&P connus avant décision.
- `sats_echo_replay_20260829.md` : continuité SATS/ECHO sans valeur manuelle,
  replay Legacy/Boosting/tendance complet et résolution causale de Top 15/20.
- `backtest_performance_report_20260829.md` : première exécution du standard de
  performance sur SATS/ECHO, hashes du rapport et preuve de publication site.
- `backtest_performance_report_20260830.md` : republication comparative avec
  onze stratégies en colonnes, multiselect et model cards cumulées/annuelles
  strictement bornées par la fenêtre choisie.
- `backtest_performance_report_20260830_composer.md` : correction des vues pour
  qu'elles suivent les courbes affichées, drawdown pleine largeur et
  laboratoire équipondéré de 1 023 combinaisons comparées au SPY.
- `backtest_performance_report_20260830_correlation.md` : corrélations mensuelles
  entre poches et avec SPY, richesse relative au benchmark et publication du
  diagnostic sur les deux Boosting Top 5.
- `backtest_performance_report_20260830_current_portfolio.md` : séparation entre
  les performances réalisées jusqu'en juillet et le portefeuille d'août encore
  en vigueur au 28 août, avec lignée, parité et preuve de publication.
- `backtest_performance_report_20260914_studio.md` : studio unifié pour comparer
  stratégies et compositions dans le même panneau, avec écarts SPY, trois vues
  graphiques synchronisées et preuve de publication byte-identique.
- `portfolio_vintage_stability_20261004.md` : réexécution du dernier contrôle
  inter-vintages, portefeuille fin juillet strictement identique sur 80/80
  lignes, et règle automatique obligatoire pour tous les futurs replays.
- `sp500_constituents_20261008.md` : reconstruction officielle des univers de
  septembre et octobre avant le nouveau refresh, avec événements, dates de
  connaissance, hashes et audit à 503 titres par mois.
- `extreme_price_moves_be_20261008.md` : revue des quatre séances BE qui
  dépassent le seuil automatique, avec OHLC, volumes, absence d'ajustement,
  contexte public et bornes exactes du registre.
- `data_refresh_candidate_20261008.md` : téléchargement final du 8 octobre sur
  503 actifs et cinq passerelles de maturité, reconstruction SEC cumulative,
  contrôle de déterminisme et snapshot candidat commun laissé non promu.
- `data_refresh_replay_20261008.md` : replays Legacy, Boosting et moteur commun,
  juillet exact, drift WDC/CHTR d'août attribué au vintage prix, portefeuille
  courant, performances et blocage explicite de la promotion.
- `data_refresh_replay_20261024.md` : replays same-code du candidat du 24
  octobre, portefeuille de septembre exact sur 126/126, historiques canoniques
  stables et drift de l'univers diagnostique Legacy PE attribué aux SEC.
- `data_refresh_candidate_20261031.md` : refresh complet jusqu'au 30 octobre,
  prix réconciliés sans réécriture historique et snapshot candidat SEC-only
  commun laissé non promu avant le replay inter-vintages.
- `data_refresh_replay_20261123.md` : demande de nouvelles données et de tous les
  paniers pour le 24 novembre, univers officiel de novembre et journal des
  acquisitions, apprentissages et contrôles effectivement réalisés.
- [Refresh classique du 6 décembre](data_refresh_replay_20261206.md)
  (`DATA-076`) : compositions séparées par calendrier, cotations des sortants
  reprises depuis l’archive scellée et export SEC récent refusé.
- [Portefeuilles 2026 au 24 décembre](data_refresh_replay_20261226.md)
  (`REPLAY-021`). Rejeu classique isolé, contrôle des paniers historiques et
  mesure du portefeuille mixte face à SPY en EUR et USD.
- [Pondération de l’union Legacy et Boosting](selection_sharpe_20261227.md)
  (`REPLAY-022`). Comparaison des poids historiques, égaux et optimisés
  sur 184 mois avec attribution, poche active et portefeuille mixte.
- [Diversification de la sélection](diversification_20261227.md)
  (`REPLAY-023`). Effets du plafond par titre et des trois pénalités sur les
  mêmes mois et les mêmes titres que la comparaison précédente.
- `strategy_frontiers_20261025.md` : 168 compositions longues entre Legacy,
  Boosting et Boosting tendance, deux frontières efficientes et profils de
  risque sur cinq horizons jusqu'en septembre 2026.
- `sector_champion_replay_20261109.md` : historique secteur point-in-time,
  allocations Top 5 limitées à un titre par secteur, portefeuille de septembre
  et diagnostic économique strictement limité aux six mois observables.
- `historical_sector_history_20261109.md` : reconstruction causale 2009-2026
  depuis les SIC des en-têtes SEC, identités bornées, hashes RAW/DEF et
  couverture effective des 183 mois Boosting sans backfill courant.
- `sector_champion_full_backtest_20261109.md` : replay complet des Top 5
  sectoriels natif et tendance sur 182 mois réalisés, KPI communs, profils
  multi-départs, dashboard unifié et suivi prix des paniers figés au 21 novembre
  (`REPORT-020`), puis intégration au HTML complet obligatoire (`REPORT-021`),
  et refonte du composant frontal partagé Plotly avec ancrage initial corrigé
  et preuve de parité (`REPORT-022`), puis reconstitution journalière et fenêtres
  libres avec couverture et parité mensuelle (`REPORT-023`), puis frontend React
  sans Plotly et service local des dates libres (`REPORT-024`), puis livraison
  complète vérifiée desktop/mobile (`REPORT-025`, correctifs `REPORT-026/027`),
  puis audit des trous et repli mensuel explicite (`REPORT-028/029`, dette
  terminale `DATA-048`), sans nouveau signal ni promotion automatique.
- [Comparaison du classement à allocation Legacy constante](legacy_boosting_rank_match_20261201.md)
  (`METH-021`) : 182 mois communs, 906 substitutions et attribution brute et nette.
- [Comparaison des modèles sur séquences](sequence_research_20261203.md)
  (`METH-022`) : protocole H6, scores et valorisation stricte des ordres appariés.
- [Couverture de la rentabilité brute SEC](sequence_profitability_20261203.md)
  (`DATA-074`) : contrat point-in-time et preuve du refus sur l'archive d'octobre.

- `exact_legacy_ema_20260725/` : reproduction exacte du signal EMA Legacy.
- `legacy_ema_data_integrity_audit_20260726/` : audit d'identité et de prix.
- `legacy_ema_risk_overlay_long_history_20260725/` : premier overlay risque.
- `legacy_ema_risk_overlay_long_history_clean_v2_20260726/` : variante nettoyée.
- `locked_challenger_confirmation_20260725/` : confirmation du challenger figé.
- `multihorizon_boosting_20260725/` : package initial du Boosting multi-horizon.

Ces packages servent à reproduire une étape de recherche. Le statut actif des
modèles doit être résumé dans `boosting_signal_copy_model_catalog.md`, chaque
nouvelle preuve va dans un journal daté et la méthodologie courante reste dans
`../legacy_boosting_methodology.md`.
