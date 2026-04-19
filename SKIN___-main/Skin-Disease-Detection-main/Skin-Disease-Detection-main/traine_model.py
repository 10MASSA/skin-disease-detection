import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
from tqdm import tqdm
import os
from PIL import Image
import io

from datasets import load_dataset

# ====================== 1. Configuration ======================
model_save_path = "checkpoints"
checkpoint_file = "last_training_state.pth"

if not os.path.exists(model_save_path):
    os.makedirs(model_save_path)

# ====================== 2. Transformations ======================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ====================== 3. Chargement du Dataset HF ======================
print("--- Chargement du dataset ahmed-ai/skin-lesions-classification-dataset ---")
ds = load_dataset("ahmed-ai/skin-lesions-classification-dataset", split="train")

# Split train/validation (20%)
ds = ds.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")

train_hf = ds["train"]
val_hf = ds["test"]

print(f"Train samples: {len(train_hf)} | Validation samples: {len(val_hf)}")

# ====================== 4. Classe Dataset (corrigée) ======================
class SkinLesionDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        example = self.hf_dataset[idx]
        
        # Gestion robuste de la colonne 'image' (peut être list, dict avec bytes, ou PIL)
        img = example['image']
        
        if isinstance(img, list):
            img = img[0] if img else None
            
        if isinstance(img, dict):
            if 'bytes' in img:
                img = Image.open(io.BytesIO(img['bytes'])).convert("RGB")
            else:
                # Cas rare
                img = Image.fromarray(img).convert("RGB")
        elif isinstance(img, (bytes, bytearray)):
            img = Image.open(io.BytesIO(img)).convert("RGB")
        elif not isinstance(img, Image.Image):
            # Dernier recours
            img = Image.fromarray(img).convert("RGB")

        if self.transform:
            img = self.transform(img)
        
        label = example['label']
        return img, label


# Création des datasets
train_dataset = SkinLesionDataset(train_hf, transform=train_transform)
val_dataset   = SkinLesionDataset(val_hf,   transform=train_transform)

# ====================== 5. WeightedRandomSampler ======================
labels = [example['label'] for example in train_hf]
targets = torch.tensor(labels)
counts = Counter(labels)
weights = 1. / torch.tensor([counts[i] for i in range(len(counts))], dtype=torch.float)
samples_weights = weights[targets]

sampler = WeightedRandomSampler(samples_weights, len(samples_weights))

train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, 
                         num_workers=2, pin_memory=True, persistent_workers=True)

val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, 
                       num_workers=2, pin_memory=True)

# ====================== 6. Modèle ======================
model = models.mobilenet_v2(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.last_channel, 14)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # mieux que "cpu" fixe
model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# ====================== 7. Resume Training ======================
start_epoch = 0
best_acc = 0.0

if os.path.exists(checkpoint_file):
    print(f"--- Checkpoint trouvé ({checkpoint_file}), chargement... ---")
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint.get('epoch', 0)
    best_acc = checkpoint.get('best_acc', 0.0)
    print(f"--- Reprise à partir de l'Epoch {start_epoch + 1} ---")
else:
    print("--- Aucun checkpoint, début du nouvel entraînement ---")

# ====================== 8. Boucle d'entraînement ======================
num_epochs = 20

for epoch in range(start_epoch, num_epochs):
    model.train()
    correct, total = 0, 0
    
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
    
    for imgs, lbls in loop:
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        
        _, predicted = torch.max(outputs, 1)
        total += lbls.size(0)
        correct += (predicted == lbls).sum().item()
        
        loop.set_postfix(acc=f"{100 * correct / total:.2f}%")

    epoch_acc = 100 * correct / total

    # Sauvegardes
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
    }, checkpoint_file)

    save_name = f"{model_save_path}/model_epoch_{epoch+1}_acc_{epoch_acc:.2f}.pth"
    torch.save(model.state_dict(), save_name)

    if epoch_acc > best_acc:
        best_acc = epoch_acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"--- Nouveau record ! Meilleur modèle sauvegardé : {best_acc:.2f}% ---")

print("Entraînement terminé !")
