# Résultats des baselines sur Juliet (F1-macro)

Modèles de référence d'Oxford, entraînés sur **toutes les données d'entraînement** (partition `train`), serveur Juliet (MesoNET), GPU NVIDIA A100 80 Go.

| Tâche | Seed | Validation | Test | Hasard (val / test) | Référence article | Temps d'entraînement |
|---|---|---|---|---|---|---|
| Détection de la parole | 42 | **60,29 %** | **61,16 %** | 46,12 % / 45,24 % | 68,04 % | 8 min |
| Classification des phonèmes (signaux moyennés par 100) | 42 | à venir | à venir | | 60,39 % | |

Remarque : le score de référence de l'article est mesuré sur le *holdout* (données secrètes de la compétition), nos scores sur la validation et le test.
