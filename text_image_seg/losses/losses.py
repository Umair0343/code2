"""
Loss functions for Text-Image Segmentation.
Includes Dice loss, BCE loss, and optional contrastive loss for text-image alignment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class DiceLoss(nn.Module):
    """
    Binary Dice Loss for segmentation.

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice

    Args:
        smooth: Smoothing factor to prevent division by zero
        apply_sigmoid: Whether to apply sigmoid to predictions
    """

    def __init__(self, smooth: float = 1.0, apply_sigmoid: bool = True):
        super().__init__()
        self.smooth = smooth
        self.apply_sigmoid = apply_sigmoid

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            pred: Predictions [B, H, W] or [B, C, H, W]
            target: Ground truth [B, H, W]
            weight: Optional pixel weights [B, H, W]

        Returns:
            Dice loss value
        """
        if self.apply_sigmoid:
            pred = torch.sigmoid(pred)

        # Flatten spatial dimensions
        pred_flat = pred.contiguous().view(pred.shape[0], -1)
        target_flat = target.contiguous().view(target.shape[0], -1)

        if weight is not None:
            weight_flat = weight.contiguous().view(weight.shape[0], -1)
            intersection = (pred_flat * target_flat * weight_flat).sum(dim=1)
        else:
            intersection = (pred_flat * target_flat).sum(dim=1)

        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice

        return loss.mean()


class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy and Dice Loss.

    Total = alpha * BCE + beta * Dice

    Args:
        alpha: Weight for BCE loss
        beta: Weight for Dice loss
        smooth: Smoothing factor for Dice
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.dice = DiceLoss(smooth=smooth, apply_sigmoid=False)
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined BCE + Dice loss.

        Args:
            pred: Predictions [B, H, W] or [B, 2, H, W] (for 2-class)
            target: Ground truth [B, H, W]
            weight: Optional pixel weights [B, H, W]

        Returns:
            Dictionary with 'total', 'bce', and 'dice' losses
        """
        # Handle 2-channel output (background, foreground)
        if pred.dim() == 4 and pred.shape[1] == 2:
            pred = pred[:, 1]  # Take foreground channel

        # BCE loss
        bce_loss = self.bce(pred, target)
        if weight is not None:
            bce_loss = bce_loss * weight
        bce_loss = bce_loss.mean()

        # Dice loss
        dice_loss = self.dice(torch.sigmoid(pred), target, weight)

        # Combined loss
        total_loss = self.alpha * bce_loss + self.beta * dice_loss

        return {
            'total': total_loss,
            'bce': bce_loss,
            'dice': dice_loss
        }


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for text-image alignment.

    Encourages image features of the same class to be close to their text embedding
    and far from other class embeddings.

    Args:
        temperature: Temperature for scaling similarities
        margin: Margin for negative pairs
    """

    def __init__(self, temperature: float = 0.07, margin: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.margin = margin

    def forward(
        self,
        image_features: torch.Tensor,
        text_embeddings: torch.Tensor,
        task_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute contrastive loss.

        Args:
            image_features: Global image features [B, D]
            text_embeddings: Text embeddings for each sample [B, D]
            task_ids: Task IDs for each sample [B]

        Returns:
            Contrastive loss value
        """
        B = image_features.shape[0]

        # Normalize features
        image_norm = F.normalize(image_features, dim=1)
        text_norm = F.normalize(text_embeddings, dim=1)

        # Compute similarity matrix [B, B]
        sim_matrix = torch.matmul(image_norm, text_norm.T) / self.temperature

        # Create labels: positive pairs are on diagonal
        labels = torch.arange(B, device=image_features.device)

        # InfoNCE loss (image -> text direction)
        loss_i2t = F.cross_entropy(sim_matrix, labels)

        # InfoNCE loss (text -> image direction)
        loss_t2i = F.cross_entropy(sim_matrix.T, labels)

        # Symmetric loss
        loss = (loss_i2t + loss_t2i) / 2

        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for text-image segmentation.

    Combines:
    - Segmentation loss (BCE + Dice)
    - Optional contrastive loss for text-image alignment

    Args:
        seg_weight: Weight for segmentation loss
        contrast_weight: Weight for contrastive loss
        bce_weight: Weight for BCE within segmentation loss
        dice_weight: Weight for Dice within segmentation loss
        use_contrastive: Whether to use contrastive loss
    """

    def __init__(
        self,
        seg_weight: float = 1.0,
        contrast_weight: float = 0.1,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        use_contrastive: bool = False
    ):
        super().__init__()
        self.seg_weight = seg_weight
        self.contrast_weight = contrast_weight
        self.use_contrastive = use_contrastive

        self.seg_loss = BCEDiceLoss(alpha=bce_weight, beta=dice_weight)
        self.contrastive_loss = ContrastiveLoss() if use_contrastive else None

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            outputs: Model outputs containing 'logits' and optionally 'text_embedding'
            targets: Ground truth masks [B, H, W]
            weights: Optional edge weights [B, H, W]
            task_ids: Task IDs for contrastive loss [B]

        Returns:
            Dictionary with all loss components
        """
        logits = outputs['logits']

        # Segmentation loss
        seg_losses = self.seg_loss(logits, targets, weights)

        total_loss = self.seg_weight * seg_losses['total']

        result = {
            'total': total_loss,
            'seg': seg_losses['total'],
            'bce': seg_losses['bce'],
            'dice': seg_losses['dice']
        }

        # Contrastive loss (if enabled and features available)
        if self.use_contrastive and 'text_embedding' in outputs and 'similarity' in outputs:
            # Use GAP features as image representation
            text_emb = outputs['text_embedding']
            similarity = outputs['similarity']

            # Simple alignment loss based on similarity
            contrast_loss = 1.0 - similarity.mean()
            total_loss = total_loss + self.contrast_weight * contrast_loss

            result['contrastive'] = contrast_loss
            result['total'] = total_loss

        return result


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL = -alpha * (1 - p)^gamma * log(p)

    Args:
        alpha: Weighting factor for positive class
        gamma: Focusing parameter
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Focal loss.

        Args:
            pred: Predictions (logits) [B, H, W]
            target: Ground truth [B, H, W]

        Returns:
            Focal loss value
        """
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')

        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)

        alpha_factor = self.alpha * target + (1 - self.alpha) * (1 - target)
        modulating_factor = (1 - p_t) ** self.gamma

        focal_loss = alpha_factor * modulating_factor * bce

        return focal_loss.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary-aware loss that emphasizes edges of structures.

    Uses distance transform to weight loss near boundaries.
    """

    def __init__(self, theta: float = 0.1):
        super().__init__()
        self.theta = theta

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        dist_map: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute boundary loss.

        Args:
            pred: Predictions [B, H, W]
            target: Ground truth [B, H, W]
            dist_map: Distance transform map [B, H, W]

        Returns:
            Boundary loss value
        """
        pred_prob = torch.sigmoid(pred)
        boundary_loss = (pred_prob - target) ** 2 * dist_map

        return self.theta * boundary_loss.mean()
