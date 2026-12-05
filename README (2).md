# L'IA décode la parole depuis le cerveau

Projet de 5e année – ENSIM (Le Mans Université)
**Étudiantes :** Hanaa MORINE, Hajer BOUAZIZ
**Encadrants :** Meysam SHAMSI, Kais HASSAN

Basé sur la compétition **LibriBrain 2025** (Oxford, NeurIPS 2025) : décoder des signaux MEG du cerveau.

| Tâche | Responsable | Score de référence (F1-macro) |
|---|---|---|
| Détection de la parole (parole / silence) | Hajer | 68,04 % |
| Classification des phonèmes (39 classes) | Hanaa | 60,39 % (signaux moyennés par 100) |

## Organisation du dépôt

```
notebooks/   notebooks Colab (versions de départ)
scripts/     scripts Python et scripts Slurm pour le serveur Juliet (MesoNET)
results/     scores obtenus (tableaux, fichiers .json)
docs/        présentations, fiches et comptes rendus
```

Les **données** (≈ 55 Go) ne sont **pas** dans ce dépôt : elles sont téléchargées par la bibliothèque `pnpl`
depuis https://huggingface.co/datasets/pnpl/LibriBrain

## Liens utiles
- Compétition : https://neural-processing-lab.github.io/2025-libribrain-competition/
- Article de la compétition : https://arxiv.org/abs/2506.10165
- Équipe gagnante phonèmes (neural2speech) : https://github.com/neural2speech/libribrain-experiments
