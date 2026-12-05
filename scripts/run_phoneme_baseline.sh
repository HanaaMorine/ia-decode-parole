#!/bin/bash
#SBATCH --job-name=phoneme_baseline
#SBATCH --partition=mesonet
#SBATCH --account=m26111
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out

# --- Activation de l'environnement Python (cree avec scripts/setup_env.sh)
source ~/miniforge3/bin/activate libribrain

# --- Dossier des donnees LibriBrain (dans ton Home : /project n existe pas sur Juliet)
DATA=$HOME/libribrain_data

SEED=${1:-42}
echo "Noeud : $(hostname)  |  GPU : $CUDA_VISIBLE_DEVICES  |  Seed : $SEED"
nvidia-smi

python scripts/phoneme_baseline.py --data_path "$DATA" --seed "$SEED" --out_dir results
