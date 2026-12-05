"""
Baseline officielle (Oxford) - Detection de la parole - LibriBrain 2025
Version script pour Juliet (MesoNET), sur TOUTES les donnees d'entrainement.

Meme modele et memes reglages que le notebook officiel :
  23 capteurs -> Conv1d(23->100, taille 3) -> Dropout 0.5 -> LSTM (2 couches) -> Linear(100->1)
  Fenetre 0.8 s (200 points), on predit l'instant du MILIEU.
  Perte BCE avec lissage 0.1, AdamW lr=0.001 wd=0.01, batch 32, 15 epochs max, arret anticipe.

Utilisation :
  python speech_baseline.py --data_path /chemin/vers/data --seed 42
"""
import argparse
import json
import os
import random
import time

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from pnpl.datasets import LibriBrainSpeech
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics import F1Score


# ---------------------------------------------------------------- arguments
parser = argparse.ArgumentParser()
parser.add_argument("--data_path", required=True, help="dossier des donnees LibriBrain")
parser.add_argument("--out_dir", default="results", help="dossier des resultats")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--num_workers", type=int, default=8)
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
debut_total = time.time()


# ---------------------------------------------------------------- donnees
def charger(partition):
    return LibriBrainSpeech(data_path=args.data_path, partition=partition,
                            tmin=0.0, tmax=0.8, standardize=True, preload_files=True)

print("Chargement des donnees...", flush=True)
train_data = charger("train")
val_data = charger("validation")
test_data = charger("test")

# Les 23 capteurs choisis par Oxford (les plus actifs pendant la parole)
SENSORS_SPEECH_MASK = [18, 20, 22, 23, 45, 120, 138, 140, 142, 143, 145,
                       146, 147, 149, 175, 176, 177, 179, 180, 198, 271, 272, 275]


class FilteredDataset(Dataset):
    """Garde les 23 capteurs et seulement le label de l'instant du milieu (comme le notebook)."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.indices = random.sample(range(len(dataset.samples)), len(dataset.samples))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        x, y = self.dataset[self.indices[index]]
        return [x[SENSORS_SPEECH_MASK], y[y.shape[0] // 2]]


L.seed_everything(args.seed)
train_f, val_f, test_f = FilteredDataset(train_data), FilteredDataset(val_data), FilteredDataset(test_data)
print(f"Train : {len(train_f)} fenetres | Validation : {len(val_f)} | Test : {len(test_f)}", flush=True)


# ---------------------------------------------------------------- modele (identique au notebook)
class SpeechModel(nn.Module):
    def __init__(self, input_dim, model_dim, dropout_rate=0.5, lstm_layers=2):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, model_dim, kernel_size=3, padding=1)
        self.conv_dropout = nn.Dropout(p=dropout_rate)
        self.lstm = nn.LSTM(input_size=model_dim, hidden_size=model_dim, num_layers=lstm_layers,
                            dropout=dropout_rate, batch_first=True)
        self.lstm_dropout = nn.Dropout(p=dropout_rate)
        self.speech_classifier = nn.Linear(model_dim, 1)

    def forward(self, x):
        x = self.conv_dropout(self.conv(x))
        _, (h_n, _) = self.lstm(x.permute(0, 2, 1))
        h = self.lstm_dropout(h_n[-1])          # etat cache de la derniere couche LSTM
        return self.speech_classifier(h)


class BCEWithLogitsLossWithSmoothing(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        target = target.float() * (1 - self.smoothing) + self.smoothing * 0.5
        return self.bce(logits, target)


class SpeechClassifier(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = SpeechModel(len(SENSORS_SPEECH_MASK), 100)
        self.loss_fn = BCEWithLogitsLossWithSmoothing(0.1)

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        x, y = batch
        loss = self.loss_fn(self(x), y.unsqueeze(1).float())
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, batch_size=32)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=0.01)


# ---------------------------------------------------------------- entrainement
w = args.num_workers
train_loader = DataLoader(train_f, batch_size=32, shuffle=True, num_workers=w)
val_loader = DataLoader(val_f, batch_size=32, shuffle=False, num_workers=w)

model = SpeechClassifier()
trainer = L.Trainer(
    devices=1,
    accelerator="auto",
    max_epochs=args.epochs,
    logger=CSVLogger(save_dir=args.out_dir, name=f"speech_seed{args.seed}"),
    callbacks=[EarlyStopping(monitor="val_loss", patience=10, mode="min")],
    enable_progress_bar=False,
)

debut_train = time.time()
trainer.fit(model, train_loader, val_loader)
duree_train = time.time() - debut_train
print(f"Temps d'entrainement : {duree_train/60:.1f} min", flush=True)


# ---------------------------------------------------------------- evaluation (seuil 0.5, F1-macro)
def evaluer(loader, module):
    module.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.sigmoid(module(x.to(module.device))).squeeze(1)
            preds.append((p >= 0.5).long().cpu())
            trues.append(y.long())
    preds, trues = torch.cat(preds), torch.cat(trues)
    f1 = F1Score(task="multiclass", num_classes=2, average="macro")
    hasard = torch.randint(0, 2, (len(trues),))
    toujours_parole = torch.ones_like(trues)
    return f1(preds, trues).item(), f1(hasard, trues).item(), f1(toujours_parole, trues).item()

resultats = {"seed": args.seed, "max_epochs": args.epochs,
             "epochs_faites": trainer.current_epoch,
             "train_fenetres": len(train_f),
             "temps_entrainement_min": round(duree_train / 60, 1)}

for nom, ds in [("val", val_f), ("test", test_f)]:
    f1_m, f1_h, f1_p = evaluer(DataLoader(ds, batch_size=32, shuffle=False, num_workers=w), model)
    resultats[f"{nom}_f1_modele"] = round(100 * f1_m, 2)
    resultats[f"{nom}_f1_hasard"] = round(100 * f1_h, 2)
    resultats[f"{nom}_f1_toujours_parole"] = round(100 * f1_p, 2)
    print(f"{nom:5s} : F1-macro modele = {100*f1_m:.2f} %  (hasard = {100*f1_h:.2f} %, "
          f"toujours parole = {100*f1_p:.2f} %)", flush=True)

if torch.cuda.is_available():
    resultats["gpu"] = torch.cuda.get_device_name(0)
    resultats["memoire_gpu_max_Go"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
resultats["temps_total_min"] = round((time.time() - debut_total) / 60, 1)

fichier = os.path.join(args.out_dir, f"speech_baseline_seed{args.seed}.json")
with open(fichier, "w") as f:
    json.dump(resultats, f, indent=2, ensure_ascii=False)
print("Resultats enregistres dans", fichier, flush=True)
