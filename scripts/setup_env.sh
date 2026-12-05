#!/bin/bash
# ------------------------------------------------------------------
# Installation de l'environnement Python sur Juliet (UNE SEULE FOIS)
# A lancer sur juliet1 :   bash scripts/setup_env.sh
# Cree un environnement "libribrain" avec Python 3.11, PyTorch (GPU), pnpl...
# ------------------------------------------------------------------
set -e

# 1. Installer Miniforge (Python + conda) dans ton dossier, s'il n'existe pas deja
if [ ! -d "$HOME/miniforge3" ]; then
    echo "== Installation de Miniforge =="
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge_$USER.sh
    bash /tmp/miniforge_$USER.sh -b -p "$HOME/miniforge3"
    rm /tmp/miniforge_$USER.sh
fi
source "$HOME/miniforge3/bin/activate"

# 2. Creer l'environnement "libribrain" avec Python 3.11
if ! conda env list | grep -q "^libribrain "; then
    echo "== Creation de l'environnement libribrain =="
    conda create -y -n libribrain python=3.11
fi
conda activate libribrain

# 3. Installer les bibliotheques
echo "== Installation de PyTorch (version GPU) et des autres bibliotheques =="
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install lightning torchmetrics scikit-learn numpy matplotlib pnpl

# 4. Verification
python -c "import torch, lightning, pnpl; print('torch', torch.__version__, '| lightning', lightning.__version__, '| OK')"
echo "== Environnement pret. Pour l'activer : source ~/miniforge3/bin/activate libribrain =="
