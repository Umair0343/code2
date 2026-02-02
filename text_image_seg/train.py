"""
Training script for Text-Image Segmentation.

Usage:
    python train.py --config configs/config.yaml
    python train.py --train_csv /path/to/train.csv --val_csv /path/to/val.csv
"""

import argparse
import os
import sys
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TextImageUNet, create_model
from datasets import TextImageDataset, TextImageValDataset, collate_fn
from losses import CombinedLoss


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Text-Image Segmentation")

    # Config file
    parser.add_argument("--config", type=str, default=None, help="Path to config file")

    # Data paths
    parser.add_argument("--train_csv", type=str, help="Path to training CSV")
    parser.add_argument("--val_csv", type=str, help="Path to validation CSV")
    parser.add_argument("--captions_path", type=str, default="data/captions.txt")
    parser.add_argument("--embeddings_path", type=str, default="data/text_embeddings.pt")

    # Model
    parser.add_argument("--model_type", type=str, default="full", choices=["full", "lite"])
    parser.add_argument("--fusion_type", type=str, default="cross_attention",
                       choices=["cross_attention", "cosine", "film", "hybrid", "none"])
    parser.add_argument("--num_classes", type=int, default=4)  # DT, PT, CAP, TUFT
    parser.add_argument("--num_scales", type=int, default=2)   # 5x, 10x
    parser.add_argument("--task_ids", type=int, nargs='+', default=[0, 1, 2, 3],
                       help="Task IDs to train on (default: 0,1,2,3 for DT,PT,CAP,TUFT)")

    # Training
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)

    # Loss
    parser.add_argument("--bce_weight", type=float, default=0.5)
    parser.add_argument("--dice_weight", type=float, default=0.5)
    parser.add_argument("--use_contrastive", action="store_true")

    # Hardware
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)

    # Checkpointing
    parser.add_argument("--save_dir", type=str, default="snapshots/text_image_seg")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")

    # Logging
    parser.add_argument("--log_dir", type=str, default="logs/text_image_seg")
    parser.add_argument("--log_every", type=int, default=10)

    args = parser.parse_args()

    # Load config file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        # Override with config values (command line takes precedence)
        for section in config.values():
            if isinstance(section, dict):
                for key, value in section.items():
                    if not hasattr(args, key) or getattr(args, key) is None:
                        setattr(args, key, value)

    return args


def lr_poly(base_lr: float, epoch: int, max_epochs: int, power: float = 0.9) -> float:
    """Polynomial learning rate decay."""
    return base_lr * ((1 - epoch / max_epochs) ** power)


def warmup_lr(base_lr: float, epoch: int, warmup_epochs: int) -> float:
    """Linear warmup."""
    return base_lr * (epoch + 1) / warmup_epochs


def adjust_learning_rate(
    optimizer: optim.Optimizer,
    epoch: int,
    base_lr: float,
    max_epochs: int,
    warmup_epochs: int = 5,
    power: float = 0.9
):
    """Adjust learning rate with warmup and poly decay."""
    if epoch < warmup_epochs:
        lr = warmup_lr(base_lr, epoch, warmup_epochs)
    else:
        lr = lr_poly(base_lr, epoch - warmup_epochs, max_epochs - warmup_epochs, power)

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> float:
    """Compute Dice score."""
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> float:
    """Compute IoU score."""
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
    log_every: int = 10,
    writer: Optional[SummaryWriter] = None
) -> Dict[str, float]:
    """Train for one epoch."""

    model.train()
    total_loss = 0.0
    total_dice = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        weights = batch['weight'].to(device)
        task_ids = batch['task_id'].to(device)
        scale_ids = batch['scale_id'].to(device)
        stains = batch['stain']

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, task_ids, scale_ids, stains)

        # Compute loss
        loss_dict = criterion(outputs, labels, weights, task_ids)
        loss = loss_dict['total']

        # Backward pass
        loss.backward()
        optimizer.step()

        # Compute metrics
        logits = outputs['logits']
        if logits.dim() == 4 and logits.shape[1] == 2:
            logits = logits[:, 1]

        batch_dice = dice_score(logits, labels)

        # Update statistics
        total_loss += loss.item()
        total_dice += batch_dice
        num_batches += 1

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dice': f"{batch_dice:.4f}"
        })

        # Log to tensorboard
        if writer and batch_idx % log_every == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/dice', batch_dice, global_step)

    return {
        'loss': total_loss / num_batches,
        'dice': total_dice / num_batches
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
    epoch: int,
    writer: Optional[SummaryWriter] = None
) -> Dict[str, float]:
    """Validate the model."""

    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    num_batches = 0

    # Per-class metrics (use actual task_ids from args)
    class_dice = {i: [] for i in range(6)}  # Still track all possible classes

    for batch in tqdm(dataloader, desc="Validation"):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        weights = batch['weight'].to(device)
        task_ids = batch['task_id'].to(device)
        scale_ids = batch['scale_id'].to(device)
        stains = batch['stain']

        # Forward pass
        outputs = model(images, task_ids, scale_ids, stains)

        # Compute loss
        loss_dict = criterion(outputs, labels, weights, task_ids)

        # Compute metrics
        logits = outputs['logits']
        if logits.dim() == 4 and logits.shape[1] == 2:
            logits = logits[:, 1]

        batch_dice = dice_score(logits, labels)
        batch_iou = iou_score(logits, labels)

        # Update per-class metrics
        for i, tid in enumerate(task_ids):
            class_dice[tid.item()].append(
                dice_score(logits[i:i+1], labels[i:i+1])
            )

        total_loss += loss_dict['total'].item()
        total_dice += batch_dice
        total_iou += batch_iou
        num_batches += 1

    # Compute averages
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    avg_iou = total_iou / num_batches

    # Per-class averages
    class_metrics = {}
    for tid, scores in class_dice.items():
        if scores:
            class_metrics[f'dice_class_{tid}'] = np.mean(scores)

    # Log to tensorboard
    if writer:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/dice', avg_dice, epoch)
        writer.add_scalar('val/iou', avg_iou, epoch)
        for name, value in class_metrics.items():
            writer.add_scalar(f'val/{name}', value, epoch)

    return {
        'loss': avg_loss,
        'dice': avg_dice,
        'iou': avg_iou,
        **class_metrics
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str
):
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }, save_path)
    print(f"Saved checkpoint to {save_path}")


def load_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    checkpoint_path: str,
    device: str
) -> int:
    """Load model checkpoint. Returns starting epoch."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Loaded checkpoint from {checkpoint_path}, epoch {checkpoint['epoch']}")
    return checkpoint['epoch'] + 1


def main():
    args = get_args()

    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create model
    print("Creating model...")
    model = create_model(
        model_type=args.model_type,
        num_classes=args.num_classes,
        num_scales=args.num_scales,
        pretrained_embeddings_path=args.embeddings_path,
        fusion_type=args.fusion_type
    )
    model = model.to(device)

    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Create datasets with task_id filtering
    print("Creating datasets...")
    print(f"  Task IDs: {args.task_ids}")
    train_dataset = TextImageDataset(
        csv_path=args.train_csv,
        captions_path=args.captions_path,
        augment=True,
        task_ids=args.task_ids
    )
    val_dataset = TextImageValDataset(
        csv_path=args.val_csv,
        captions_path=args.captions_path,
        task_ids=args.task_ids
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    # Create loss function
    criterion = CombinedLoss(
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        use_contrastive=args.use_contrastive
    )

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        start_epoch = load_checkpoint(model, optimizer, args.resume, device)

    # Create tensorboard writer
    writer = SummaryWriter(log_dir=args.log_dir)

    # Training loop
    best_dice = 0.0

    print(f"\nStarting training for {args.num_epochs} epochs...")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Fusion type: {args.fusion_type}")
    print()

    for epoch in range(start_epoch, args.num_epochs):
        # Adjust learning rate
        lr = adjust_learning_rate(
            optimizer, epoch, args.learning_rate,
            args.num_epochs, args.warmup_epochs
        )
        writer.add_scalar('train/lr', lr, epoch)

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, args.log_every, writer
        )
        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
              f"train_dice={train_metrics['dice']:.4f}")

        # Validate
        if (epoch + 1) % args.val_every == 0:
            val_metrics = validate(model, val_loader, criterion, device, epoch, writer)
            print(f"  val_loss={val_metrics['loss']:.4f}, "
                  f"val_dice={val_metrics['dice']:.4f}, "
                  f"val_iou={val_metrics['iou']:.4f}")

            # Save best model
            if val_metrics['dice'] > best_dice:
                best_dice = val_metrics['dice']
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    os.path.join(args.save_dir, 'best_model.pth')
                )

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model, optimizer, epoch, train_metrics,
                os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pth')
            )

    # Save final model
    save_checkpoint(
        model, optimizer, args.num_epochs - 1, train_metrics,
        os.path.join(args.save_dir, 'final_model.pth')
    )

    writer.close()
    print(f"\nTraining complete! Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
