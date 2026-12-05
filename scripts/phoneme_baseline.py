"""
Baseline officielle (Oxford) - Classification des phonemes - LibriBrain 2025
Version script pour Juliet (MesoNET), sur TOUTES les donnees d'entrainement.

Meme modele et memes reglages que le notebook officiel :
  Conv1d(306->128, taille 1) -> ReLU -> Flatten -> Linear(16000->39)
  Adam lr=0.0005, batch 16, 15 epochs, entrainement sur signaux moyennes par 100.

Utilisation :
  python phoneme_baseline.py --data_path /chemin/vers/data --seed 42
"""
import argparse
import json
import os
import time

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from pnpl.datasets import GroupedDataset, LibriBrainPhoneme
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import F1Score


# ---------------------------------------------------------------- arguments
parser = argparse.ArgumentParser()
parser.add_argument("--data_path", required=True, help="dossier des donnees LibriBrain")
parser.add_argument("--out_dir", default="results", help="dossier des resultats")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--cache_dir", default=os.path.expanduser("~/libribrain_cache"),
                    help="dossier ou on garde les moyennes deja calculees (pour aller plus vite)")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
debut_total = time.time()


# ---------------------------------------------------------------- donnees
def charger(partition):
    return LibriBrainPhoneme(data_path=args.data_path, partition=partition, tmin=0.0, tmax=0.5)

print("Chargement des donnees...", flush=True)
train_dataset = charger("train")
val_dataset = charger("validation")
test_dataset = charger("test")

averaged_train_dataset = GroupedDataset(train_dataset, grouped_samples=100)
averaged_val_dataset = GroupedDataset(val_dataset, grouped_samples=100)
averaged_test_dataset = GroupedDataset(test_dataset, grouped_samples=100)

print(f"Train : {len(train_dataset)} signaux -> {len(averaged_train_dataset)} moyennes", flush=True)
print(f"Validation : {len(val_dataset)} signaux -> {len(averaged_val_dataset)} moyennes", flush=True)
print(f"Test : {len(test_dataset)} signaux -> {len(averaged_test_dataset)} moyennes", flush=True)


# ---------------------------------------------------------------- calcul des moyennes UNE SEULE FOIS
# Les groupes de 100 sont toujours les memes (comme dans le notebook). On calcule donc les moyennes
# une fois, on les enregistre, et les epochs suivantes vont beaucoup plus vite. Le resultat est identique.
from torch.utils.data import TensorDataset

def figer(ds, nom):
    os.makedirs(args.cache_dir, exist_ok=True)
    chemin = os.path.join(args.cache_dir, f"{nom}.pt")
    if os.path.exists(chemin):
        x, y = torch.load(chemin)
        print(f"  {nom} : charge depuis {chemin}", flush=True)
    else:
        debut = time.time()
        xs, ys = [], []
        for xb, yb in DataLoader(ds, batch_size=64, shuffle=False, num_workers=args.num_workers):
            xs.append(xb.float())
            ys.append(yb)
        x, y = torch.cat(xs), torch.cat(ys)
        torch.save((x, y), chemin)
        print(f"  {nom} : calcule en {(time.time()-debut)/60:.1f} min et enregistre", flush=True)
    return TensorDataset(x, y)

print("Preparation des donnees (la premiere fois, cela peut prendre du temps)...", flush=True)
averaged_train_dataset = figer(averaged_train_dataset, "train_moyennes")
averaged_val_dataset = figer(averaged_val_dataset, "val_moyennes")
averaged_test_dataset = figer(averaged_test_dataset, "test_moyennes")
val_dataset = figer(val_dataset, "val_seuls")
test_dataset = figer(test_dataset, "test_seuls")


# ---------------------------------------------------------------- modele (identique au notebook)
class PhonemeClassificationModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(306, 128, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16000, 39),
        )
        self.criterion = nn.CrossEntropyLoss()
        self.f1_macro = F1Score(num_classes=39, average="macro", task="multiclass")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_f1_macro", self.f1_macro(y_hat, y))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        self.log("val_loss", self.criterion(y_hat, y))
        self.log("val_f1_macro", self.f1_macro(y_hat, y), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=0.0005)


# ---------------------------------------------------------------- entrainement
L.seed_everything(args.seed)
w = args.num_workers
train_loader = DataLoader(averaged_train_dataset, batch_size=16, shuffle=True, num_workers=w)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=w)

model = PhonemeClassificationModel()
trainer = L.Trainer(
    devices=1,
    accelerator="auto",
    max_epochs=args.epochs,
    logger=CSVLogger(save_dir=args.out_dir, name=f"seed{args.seed}"),
    enable_checkpointing=True,
    enable_progress_bar=False,
)

debut_train = time.time()
trainer.fit(model, train_loader, val_loader)
duree_train = time.time() - debut_train
print(f"Temps d'entrainement : {duree_train/60:.1f} min", flush=True)


# ---------------------------------------------------------------- evaluation (comme le notebook)
def validate(loader, module, nb_classes=39):
    module.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(module.device), y.to(module.device)
            preds.append(torch.argmax(module(x), dim=1))
            trues.append(y)
    preds, trues = torch.cat(preds), torch.cat(trues)
    f1 = F1Score(task="multiclass", average="macro", num_classes=nb_classes).to(module.device)
    hasard = torch.randint(0, nb_classes, (len(trues),), device=module.device)
    return f1(preds, trues).item(), f1(hasard, trues).item()

resultats = {"seed": args.seed, "epochs": args.epochs,
             "train_signaux": len(train_dataset), "train_moyennes": len(averaged_train_dataset),
             "val_signaux": len(val_dataset), "test_signaux": len(test_dataset),
             "temps_entrainement_min": round(duree_train / 60, 1)}

for nom, ds in [("val_seuls", val_dataset), ("val_moyennes", averaged_val_dataset),
                ("test_seuls", test_dataset), ("test_moyennes", averaged_test_dataset)]:
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=w)
    f1_modele, f1_hasard = validate(loader, model)
    resultats[f"{nom}_f1_modele"] = round(100 * f1_modele, 2)
    resultats[f"{nom}_f1_hasard"] = round(100 * f1_hasard, 2)
    print(f"{nom:14s} : F1-macro modele = {100*f1_modele:.2f} %   (hasard = {100*f1_hasard:.2f} %)", flush=True)

if torch.cuda.is_available():
    resultats["gpu"] = torch.cuda.get_device_name(0)
    resultats["memoire_gpu_max_Go"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
resultats["temps_total_min"] = round((time.time() - debut_total) / 60, 1)

fichier = os.path.join(args.out_dir, f"phoneme_baseline_seed{args.seed}.json")
with open(fichier, "w") as f:
    json.dump(resultats, f, indent=2, ensure_ascii=False)
print("Resultats enregistres dans", fichier, flush=True)
