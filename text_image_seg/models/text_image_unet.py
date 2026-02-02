"""
Main Text-Image UNet model combining text embeddings with image segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from .text_encoder import CLIPTextEncoder, TextEmbeddingLookup
from .image_encoder import UNet2DEncoder, DynamicHead
from .fusion import CrossAttentionFusion, CosineSimilarityFusion, FiLMFusion, HybridFusion


class TextImageUNet(nn.Module):
    """
    Text-Image UNet for semantic segmentation guided by text descriptions.

    This model combines:
    1. CLIP text encoder for generating text embeddings from captions
    2. UNet image encoder with text token injection at each layer
    3. Fusion module for combining image and text features
    4. Dynamic head for generating segmentation masks

    Args:
        num_classes: Number of output segmentation classes
        num_scales: Number of magnification scales
        text_embed_dim: CLIP text embedding dimension
        use_clip: Whether to use CLIP (True) or learnable embeddings (False)
        pretrained_embeddings_path: Path to pre-computed CLIP embeddings
        fusion_type: Type of fusion ('cross_attention', 'cosine', 'film', 'hybrid', 'none')
        freeze_text_encoder: Whether to freeze text encoder weights
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_scales: int = 4,
        text_embed_dim: int = 512,
        projection_dim: int = 768,
        use_clip: bool = True,
        pretrained_embeddings_path: Optional[str] = None,
        fusion_type: str = 'cross_attention',
        freeze_text_encoder: bool = True
    ):
        super(TextImageUNet, self).__init__()

        self.num_classes = num_classes
        self.num_scales = num_scales
        self.fusion_type = fusion_type

        # Text encoder
        if use_clip:
            self.text_encoder = CLIPTextEncoder(
                embed_dim=text_embed_dim,
                projection_dim=projection_dim,
                pretrained_path=pretrained_embeddings_path,
                use_projection=True,
                freeze_clip=freeze_text_encoder
            )
        else:
            self.text_encoder = TextEmbeddingLookup(
                num_classes=num_classes,
                num_stains=4,
                embed_dim=projection_dim
            )

        # Image encoder (UNet backbone)
        self.image_encoder = UNet2DEncoder(
            in_channels=3,
            base_channels=32,
            num_scales=num_scales
        )

        # Fusion module
        if fusion_type == 'cross_attention':
            self.fusion = CrossAttentionFusion(
                img_channels=256,
                text_dim=projection_dim,
                num_heads=8
            )
        elif fusion_type == 'cosine':
            self.fusion = CosineSimilarityFusion(
                img_channels=256,
                text_dim=projection_dim
            )
        elif fusion_type == 'film':
            self.fusion = FiLMFusion(
                img_channels=256,
                text_dim=projection_dim
            )
        elif fusion_type == 'hybrid':
            self.fusion = HybridFusion(
                img_channels=256,
                text_dim=projection_dim
            )
        else:
            self.fusion = None

        # Dynamic head for segmentation
        self.dynamic_head = DynamicHead(
            cond_channels=256,
            feature_channels=8,
            num_classes=2  # Binary segmentation per task
        )

        # Store fusion type for forward
        self.use_fusion = fusion_type != 'none'

    def forward(
        self,
        images: torch.Tensor,
        task_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        stains: List[str],
        texts: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: Input images [B, 3, H, W]
            task_ids: Task/class IDs [B]
            scale_ids: Scale/magnification IDs [B]
            stains: List of stain names for each sample
            texts: Optional raw text captions (for on-the-fly CLIP encoding)

        Returns:
            Dictionary containing:
                - logits: Segmentation logits [B, 2, H, W]
                - text_embedding: Text embeddings used [B, projection_dim]
                - similarity: Optional cosine similarity (if using cosine fusion)
        """
        B = images.shape[0]

        # Get text embeddings
        if isinstance(self.text_encoder, CLIPTextEncoder):
            text_embedding = self.text_encoder(task_ids, stains, texts)
        else:
            text_embedding = self.text_encoder(task_ids, stains)

        # Get scale ID (assuming batch has same scale)
        scale_id = int(scale_ids[0].item()) if isinstance(scale_ids, torch.Tensor) else scale_ids[0]

        # Encode image with text tokens
        features, conditioning, skip_connections = self.image_encoder(
            images, text_embedding, scale_id
        )

        # Apply fusion if enabled
        similarity = None
        if self.use_fusion and self.fusion is not None:
            if self.fusion_type == 'cosine':
                # Need to apply to conditioning vector
                fused_cond, similarity = self.fusion(
                    conditioning.view(B, -1, 1, 1),
                    text_embedding
                )
                conditioning = fused_cond
            elif self.fusion_type == 'hybrid':
                fused_cond, similarity = self.fusion(
                    conditioning.view(B, -1, 1, 1),
                    text_embedding
                )
                conditioning = fused_cond
            else:
                # Cross-attention or FiLM
                conditioning = self.fusion(
                    conditioning,
                    text_embedding
                )

        # Generate segmentation with dynamic head
        logits = self.dynamic_head(features, conditioning)

        output = {
            'logits': logits,
            'text_embedding': text_embedding,
        }

        if similarity is not None:
            output['similarity'] = similarity

        return output

    def get_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute loss (for convenience, actual loss computation in losses.py).

        Args:
            outputs: Model outputs from forward()
            targets: Ground truth masks [B, H, W]
            weights: Optional edge weights [B, H, W]

        Returns:
            Combined loss value
        """
        # This is a placeholder - actual loss computation should use losses.py
        logits = outputs['logits']

        # Binary cross-entropy + Dice loss
        bce_loss = F.binary_cross_entropy_with_logits(
            logits[:, 1],
            targets.float(),
            weight=weights
        )

        return bce_loss


class TextImageUNetLite(nn.Module):
    """
    Lightweight version of TextImageUNet using learnable embeddings
    instead of CLIP for faster training/inference.
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_scales: int = 4,
        num_stains: int = 4,
        embed_dim: int = 768
    ):
        super(TextImageUNetLite, self).__init__()

        self.num_classes = num_classes
        self.num_scales = num_scales

        # Learnable embeddings for task and stain (simpler than CLIP)
        self.task_emb = nn.Parameter(torch.randn(1, num_classes, embed_dim))
        self.stain_emb = nn.Parameter(torch.randn(1, num_stains, embed_dim))
        self.scale_emb = nn.Parameter(torch.randn(1, num_scales, embed_dim))

        # Stain mapping
        self.stain_to_idx = {'HE': 0, 'PAS': 1, 'SIL': 2, 'TRI': 3}

        # Image encoder
        self.image_encoder = UNet2DEncoder(
            in_channels=3,
            base_channels=32,
            num_scales=num_scales
        )

        # Embedding fusion
        self.embed_fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

        # Dynamic head
        self.dynamic_head = DynamicHead(
            cond_channels=256,
            feature_channels=8,
            num_classes=2
        )

    def forward(
        self,
        images: torch.Tensor,
        task_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        stains: List[str]
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for lite version."""

        B = images.shape[0]

        # Get task embeddings
        task_emb = self.task_emb[:, task_ids[0].long(), :]  # [1, embed_dim]
        task_emb = task_emb.expand(B, -1)  # [B, embed_dim]

        # Get stain embeddings
        stain_idx = self.stain_to_idx.get(stains[0], 1)
        stain_emb = self.stain_emb[:, stain_idx, :]
        stain_emb = stain_emb.expand(B, -1)

        # Combine task + stain
        combined = torch.cat([task_emb, stain_emb], dim=1)
        text_embedding = self.embed_fusion(combined)

        # Scale ID
        scale_id = int(scale_ids[0].item())

        # Encode
        features, conditioning, _ = self.image_encoder(
            images, text_embedding, scale_id
        )

        # Generate segmentation
        logits = self.dynamic_head(features, conditioning)

        return {
            'logits': logits,
            'text_embedding': text_embedding
        }


def create_model(
    model_type: str = 'full',
    num_classes: int = 6,
    num_scales: int = 4,
    pretrained_embeddings_path: Optional[str] = None,
    fusion_type: str = 'cross_attention',
    **kwargs
) -> nn.Module:
    """
    Factory function to create TextImageUNet model.

    Args:
        model_type: 'full' for CLIP-based, 'lite' for learnable embeddings
        num_classes: Number of segmentation classes
        num_scales: Number of magnification scales
        pretrained_embeddings_path: Path to pre-computed embeddings
        fusion_type: Type of fusion module
        **kwargs: Additional arguments

    Returns:
        Initialized model
    """
    if model_type == 'full':
        return TextImageUNet(
            num_classes=num_classes,
            num_scales=num_scales,
            pretrained_embeddings_path=pretrained_embeddings_path,
            fusion_type=fusion_type,
            **kwargs
        )
    elif model_type == 'lite':
        return TextImageUNetLite(
            num_classes=num_classes,
            num_scales=num_scales,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
