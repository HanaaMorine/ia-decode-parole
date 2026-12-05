"""
Telechargement de TOUTES les donnees LibriBrain (UNE SEULE FOIS, environ 55 Go).
Les fichiers servent aux deux taches (phonemes ET detection de la parole).

Utilisation (sur juliet1, environnement active) :
  python scripts/download_data.py --data_path /project/m26111/libribrain/data
"""
import argparse
import os

from pnpl.datasets import LibriBrainPhoneme, LibriBrainSpeech

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", required=True)
args = parser.parse_args()
os.makedirs(args.data_path, exist_ok=True)

for partition in ["train", "validation", "test"]:
    print(f"== Telechargement : {partition} ==", flush=True)
    ds = LibriBrainPhoneme(data_path=args.data_path, partition=partition, tmin=0.0, tmax=0.5)
    print(f"   {len(ds)} phonemes", flush=True)

# Verifie aussi que la detection de la parole trouve ses fichiers (rien a retelecharger normalement)
ds = LibriBrainSpeech(data_path=args.data_path, partition="validation", tmin=0.0, tmax=0.8)
print(f"== Detection de la parole OK : {len(ds)} fenetres en validation ==", flush=True)
print("== Telechargement termine ==", flush=True)
