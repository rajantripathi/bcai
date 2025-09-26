# scripts/train_resnet50.py
import torch, torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

# --------------------
# 1. Setup
# --------------------
ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
PROC = ROOT / "data/processed"

df = pd.read_csv(PROC / "labels.csv")
print(f"Loaded {len(df)} rows")

# --------------------
# 2. Train/Val/Test split
# --------------------
train_df, tmp = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=42)

print(f"Train {len(train_df)}, Val {len(val_df)}, Test {len(test_df)}")

# --------------------
# 3. Dataset & Transforms
# --------------------
IMG_SIZE = 512
BATCH = 16
NUM_WORK = 8

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class DFImageDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df.reset_index(drop=True)
        self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row.image_path).convert("RGB")
        return self.tfm(img), torch.tensor(row.label, dtype=torch.long)

train_ds = DFImageDataset(train_df, train_tfms)
val_ds   = DFImageDataset(val_df,   eval_tfms)
test_ds  = DFImageDataset(test_df,  eval_tfms)

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=NUM_WORK, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=NUM_WORK, pin_memory=True)
test_dl  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=NUM_WORK, pin_memory=True)

# --------------------
# 4. Model
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

# --------------------
# 5. Training Loop
# --------------------
def run_epoch(dl, train=True):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in tqdm(dl, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        loss_sum += float(loss) * y.size(0)
        pred = logits.argmax(1)
        correct += int((pred == y).sum())
        total += y.size(0)
    return loss_sum/total, correct/total

EPOCHS = 5
best_val = 0.0
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True, parents=True)
CKPT = MODEL_DIR / "resnet50_cbis.pt"

for ep in range(1, EPOCHS+1):
    train_loss, train_acc = run_epoch(train_dl, train=True)
    val_loss,   val_acc   = run_epoch(val_dl,   train=False)
    scheduler.step()
    print(f"[{ep:02d}] train loss {train_loss:.4f} acc {train_acc:.3f} | "
          f"val loss {val_loss:.4f} acc {val_acc:.3f}")
    if val_acc > best_val:
        best_val = val_acc
        torch.save({"model": model.state_dict()}, CKPT)
        print("  ↳ saved:", CKPT)

print("Training done. Best val acc:", best_val)
