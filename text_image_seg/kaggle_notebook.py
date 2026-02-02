# Text-Image Segmentation - Kaggle Notebook Guide

# This notebook shows how to train the Text-Image Segmentation model on Kaggle.

# ============================================================================
# CELL 1: Install Dependencies
# ============================================================================

# Install CLIP
!pip install git+https://github.com/openai/CLIP.git -q

# Install other dependencies
!pip install imgaug pyyaml tensorboard -q

# ============================================================================
# CELL 2: Upload and Setup Data
# ============================================================================

# Option A: Upload your dataset to Kaggle Datasets
# Then add it to the notebook as a data source

# Option B: Mount from Google Drive (if using Colab)
# from google.colab import drive
# drive.mount('/content/drive')

# For Kaggle, your data will be in /kaggle/input/your-dataset-name/
import os
import pandas as pd

# Define paths - YOUR KAGGLE SETUP
TRAIN_CSV = "/kaggle/input/csvfiles/train_list_fixed.csv"
VAL_CSV = "/kaggle/input/csvfiles/val_list_fixed.csv"
DATA_DIR = "/kaggle/input/data-hats-umair/reconstructed_HATs_data"  # train/ and val/ are here
CAPTIONS_PATH = "/kaggle/working/HATs-main/text_image_seg/data/captions.txt"

# IMPORTANT: The CSV contains local paths like /media/iml1/umair/...
# We need to replace them with Kaggle paths
OLD_PATH_PREFIX = "/media/iml1/umair/reconstructed_HATs_data"
NEW_PATH_PREFIX = DATA_DIR

def fix_csv_paths(csv_path, output_path):
    """Replace local paths with Kaggle paths in CSV."""
    df = pd.read_csv(csv_path, sep='\t')
    df['image_path'] = df['image_path'].str.replace(OLD_PATH_PREFIX, NEW_PATH_PREFIX)
    df['label_path'] = df['label_path'].str.replace(OLD_PATH_PREFIX, NEW_PATH_PREFIX)
    df.to_csv(output_path, sep='\t', index=False)
    print(f"Fixed paths in {csv_path} -> {output_path}")
    return output_path

# Working directory for outputs
WORK_DIR = "/kaggle/working"
SAVE_DIR = f"{WORK_DIR}/snapshots"
LOG_DIR = f"{WORK_DIR}/logs"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Fix the CSV paths
TRAIN_CSV_FIXED = f"{WORK_DIR}/train_list_kaggle.csv"
VAL_CSV_FIXED = f"{WORK_DIR}/val_list_kaggle.csv"
fix_csv_paths(TRAIN_CSV, TRAIN_CSV_FIXED)
fix_csv_paths(VAL_CSV, VAL_CSV_FIXED)

# Use the fixed CSVs
TRAIN_CSV = TRAIN_CSV_FIXED
VAL_CSV = VAL_CSV_FIXED

# ============================================================================
# CELL 3: Clone/Copy Code
# ============================================================================

# Option A: Clone from GitHub
# !git clone https://github.com/your-repo/HATs-main.git
# %cd HATs-main

# Option B: Upload as Kaggle Dataset and copy
!cp -r /kaggle/input/your-code-dataset/HATs-main /kaggle/working/
%cd /kaggle/working/HATs-main

# ============================================================================
# CELL 4: Import Modules
# ============================================================================

import sys
sys.path.insert(0, '/kaggle/working/HATs-main')
sys.path.insert(0, '/kaggle/working/HATs-main/text_image_seg')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm.notebook import tqdm

# Import model and dataset
from text_image_seg.models import create_model
from text_image_seg.datasets import TextImageDataset, TextImageValDataset, collate_fn
from text_image_seg.losses import CombinedLoss

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# CELL 5: Configuration
# ============================================================================

class Config:
    # Paths
    train_csv = TRAIN_CSV
    val_csv = VAL_CSV
    captions_path = CAPTIONS_PATH
    save_dir = SAVE_DIR
    
    # Model
    model_type = "lite"  # "lite" (faster) or "full" (uses CLIP)
    fusion_type = "cross_attention"  # cross_attention, film, cosine, hybrid
    num_classes = 4  # DT, PT, CAP, TUFT
    num_scales = 2   # 5x, 10x
    task_ids = [0, 1, 2, 3]  # Which classes to train
    
    # Training
    batch_size = 4  # Reduce if OOM
    num_epochs = 50
    learning_rate = 1e-4
    weight_decay = 5e-4
    warmup_epochs = 5
    
    # Loss
    bce_weight = 0.5
    dice_weight = 0.5
    
    # Hardware
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = 2  # Kaggle has limited CPU cores
    
config = Config()

# ============================================================================
# CELL 6: Create Datasets
# ============================================================================

print("Creating datasets...")

train_dataset = TextImageDataset(
    csv_path=config.train_csv,
    captions_path=config.captions_path,
    augment=True,
    task_ids=config.task_ids
)

val_dataset = TextImageValDataset(
    csv_path=config.val_csv,
    captions_path=config.captions_path,
    task_ids=config.task_ids
)

train_loader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,
    num_workers=config.num_workers,
    collate_fn=collate_fn,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=config.num_workers,
    collate_fn=collate_fn,
    pin_memory=True
)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")

# ============================================================================
# CELL 7: Create Model
# ============================================================================

print("Creating model...")

model = create_model(
    model_type=config.model_type,
    num_classes=config.num_classes,
    num_scales=config.num_scales,
    fusion_type=config.fusion_type
)
model = model.to(config.device)

# Count parameters
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters: {num_params:,}")

# ============================================================================
# CELL 8: Loss and Optimizer
# ============================================================================

criterion = CombinedLoss(
    bce_weight=config.bce_weight,
    dice_weight=config.dice_weight
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
    weight_decay=config.weight_decay
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, 
    T_max=config.num_epochs - config.warmup_epochs,
    eta_min=1e-6
)

# ============================================================================
# CELL 9: Training Functions
# ============================================================================

def dice_score(pred, target, smooth=1.0):
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * intersection + smooth) / (union + smooth)

def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss, total_dice = 0.0, 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        weights = batch['weight'].to(device)
        task_ids = batch['task_id'].to(device)
        scale_ids = batch['scale_id'].to(device)
        stains = batch['stain']
        
        optimizer.zero_grad()
        outputs = model(images, task_ids, scale_ids, stains)
        
        loss_dict = criterion(outputs, labels, weights, task_ids)
        loss = loss_dict['total']
        
        loss.backward()
        optimizer.step()
        
        logits = outputs['logits']
        if logits.dim() == 4 and logits.shape[1] == 2:
            logits = logits[:, 1]
        
        batch_dice = dice_score(logits, labels).item()
        total_loss += loss.item()
        total_dice += batch_dice
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{batch_dice:.4f}")
    
    n = len(loader)
    return {'loss': total_loss/n, 'dice': total_dice/n}

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_dice = 0.0, 0.0
    
    for batch in tqdm(loader, desc="Validation"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        weights = batch['weight'].to(device)
        task_ids = batch['task_id'].to(device)
        scale_ids = batch['scale_id'].to(device)
        stains = batch['stain']
        
        outputs = model(images, task_ids, scale_ids, stains)
        loss_dict = criterion(outputs, labels, weights, task_ids)
        
        logits = outputs['logits']
        if logits.dim() == 4 and logits.shape[1] == 2:
            logits = logits[:, 1]
        
        total_loss += loss_dict['total'].item()
        total_dice += dice_score(logits, labels).item()
    
    n = len(loader)
    return {'loss': total_loss/n, 'dice': total_dice/n}

# ============================================================================
# CELL 10: Training Loop
# ============================================================================

best_dice = 0.0
history = {'train_loss': [], 'train_dice': [], 'val_loss': [], 'val_dice': []}

print(f"\nStarting training for {config.num_epochs} epochs...")

for epoch in range(config.num_epochs):
    # Warmup
    if epoch < config.warmup_epochs:
        lr = config.learning_rate * (epoch + 1) / config.warmup_epochs
        for pg in optimizer.param_groups:
            pg['lr'] = lr
    
    # Train
    train_metrics = train_epoch(
        model, train_loader, criterion, optimizer, 
        config.device, epoch
    )
    
    # Update scheduler after warmup
    if epoch >= config.warmup_epochs:
        scheduler.step()
    
    # Validate every 5 epochs
    if (epoch + 1) % 5 == 0:
        val_metrics = validate(model, val_loader, criterion, config.device)
        
        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
              f"train_dice={train_metrics['dice']:.4f}, "
              f"val_loss={val_metrics['loss']:.4f}, "
              f"val_dice={val_metrics['dice']:.4f}")
        
        # Save best
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save(model.state_dict(), f"{config.save_dir}/best_model.pth")
            print(f"  Saved best model (dice={best_dice:.4f})")
        
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
    
    history['train_loss'].append(train_metrics['loss'])
    history['train_dice'].append(train_metrics['dice'])

# Save final model
torch.save(model.state_dict(), f"{config.save_dir}/final_model.pth")
print(f"\nTraining complete! Best Dice: {best_dice:.4f}")

# ============================================================================
# CELL 11: Plot Training History
# ============================================================================

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history['train_loss'], label='Train')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss')
axes[0].legend()

axes[1].plot(history['train_dice'], label='Train')
val_epochs = [i*5-1 for i in range(1, len(history['val_dice'])+1)]
axes[1].plot(val_epochs, history['val_dice'], 'o-', label='Val')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Dice Score')
axes[1].set_title('Dice Score')
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{config.save_dir}/training_history.png")
plt.show()

# ============================================================================
# CELL 12: Download Model
# ============================================================================

# For Kaggle - models are saved in /kaggle/working/snapshots/
# You can download them from the Output tab

print(f"Models saved to: {config.save_dir}")
!ls -la {config.save_dir}
