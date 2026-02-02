"""
Fusion modules for combining image features with text embeddings.
Provides multiple fusion strategies: Cross-Attention, Cosine Similarity, and FiLM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion between image features and text embeddings.

    Image features serve as queries, text embedding serves as key/value.
    This allows text to guide spatial attention in the image.

    Args:
        img_channels: Number of image feature channels
        text_dim: Dimension of text embedding
        num_heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(
        self,
        img_channels: int = 256,
        text_dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super(CrossAttentionFusion, self).__init__()

        self.img_channels = img_channels
        self.text_dim = text_dim
        self.num_heads = num_heads
        self.head_dim = img_channels // num_heads

        assert img_channels % num_heads == 0, "img_channels must be divisible by num_heads"

        # Query projection for image features
        self.query_proj = nn.Conv2d(img_channels, img_channels, kernel_size=1)

        # Key and Value projections for text
        self.key_proj = nn.Linear(text_dim, img_channels)
        self.value_proj = nn.Linear(text_dim, img_channels)

        # Output projection
        self.out_proj = nn.Conv2d(img_channels, img_channels, kernel_size=1)

        # Layer normalization
        self.norm_img = nn.GroupNorm(16, img_channels)
        self.norm_text = nn.LayerNorm(text_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Scaling factor
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        img_features: torch.Tensor,
        text_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply cross-attention fusion.

        Args:
            img_features: Image feature map [B, C, H, W]
            text_embedding: Text embedding [B, text_dim]

        Returns:
            Fused features [B, C, H, W]
        """
        B, C, H, W = img_features.shape

        # Normalize inputs
        img_norm = self.norm_img(img_features)
        text_norm = self.norm_text(text_embedding)

        # Project queries from image
        Q = self.query_proj(img_norm)  # [B, C, H, W]
        Q = Q.view(B, self.num_heads, self.head_dim, H * W)  # [B, heads, head_dim, H*W]
        Q = Q.permute(0, 1, 3, 2)  # [B, heads, H*W, head_dim]

        # Project key and value from text
        K = self.key_proj(text_norm)  # [B, C]
        K = K.view(B, self.num_heads, self.head_dim, 1)  # [B, heads, head_dim, 1]

        V = self.value_proj(text_norm)  # [B, C]
        V = V.view(B, self.num_heads, 1, self.head_dim)  # [B, heads, 1, head_dim]

        # Compute attention scores
        attn = torch.matmul(Q, K) / self.scale  # [B, heads, H*W, 1]
        attn = F.softmax(attn, dim=2)  # Softmax over spatial dimension
        attn = self.dropout(attn)

        # Apply attention to values
        # Here we broadcast: [B, heads, H*W, 1] * [B, heads, 1, head_dim]
        out = attn * V.expand(-1, -1, H * W, -1)  # [B, heads, H*W, head_dim]

        # Reshape back
        out = out.permute(0, 1, 3, 2)  # [B, heads, head_dim, H*W]
        out = out.contiguous().view(B, C, H, W)

        # Output projection
        out = self.out_proj(out)

        # Residual connection
        return img_features + out


class MultiScaleCrossAttention(nn.Module):
    """
    Multi-scale cross-attention for fusing text with features at different resolutions.
    """

    def __init__(
        self,
        channels_list: list = [32, 64, 128, 256],
        text_dim: int = 768,
        num_heads: int = 4
    ):
        super(MultiScaleCrossAttention, self).__init__()

        self.attention_modules = nn.ModuleList([
            CrossAttentionFusion(ch, text_dim, num_heads=min(num_heads, ch // 8))
            for ch in channels_list
        ])

    def forward(
        self,
        feature_list: list,
        text_embedding: torch.Tensor
    ) -> list:
        """
        Apply cross-attention at multiple scales.

        Args:
            feature_list: List of feature maps at different scales
            text_embedding: Text embedding [B, text_dim]

        Returns:
            List of fused feature maps
        """
        return [
            attn(feat, text_embedding)
            for attn, feat in zip(self.attention_modules, feature_list)
        ]


class CosineSimilarityFusion(nn.Module):
    """
    Cosine similarity-based fusion between image features and text embeddings.

    Computes similarity between global image features and text embedding,
    then uses this to modulate spatial features.

    Args:
        img_channels: Number of image feature channels
        text_dim: Dimension of text embedding
        temperature: Temperature for similarity scaling
    """

    def __init__(
        self,
        img_channels: int = 256,
        text_dim: int = 768,
        temperature: float = 0.07
    ):
        super(CosineSimilarityFusion, self).__init__()

        self.temperature = temperature

        # Project image features to match text dimension
        self.img_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(img_channels, text_dim),
            nn.LayerNorm(text_dim)
        )

        # Project text to spatial modulation weights
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, img_channels),
            nn.LayerNorm(img_channels),
            nn.Sigmoid()
        )

    def forward(
        self,
        img_features: torch.Tensor,
        text_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply cosine similarity fusion.

        Args:
            img_features: Image feature map [B, C, H, W]
            text_embedding: Text embedding [B, text_dim]

        Returns:
            fused_features: Modulated features [B, C, H, W]
            similarity: Cosine similarity scores [B]
        """
        # Project image to text space
        img_global = self.img_proj(img_features)  # [B, text_dim]

        # Normalize for cosine similarity
        img_norm = F.normalize(img_global, dim=1)
        text_norm = F.normalize(text_embedding, dim=1)

        # Compute similarity
        similarity = (img_norm * text_norm).sum(dim=1)  # [B]

        # Generate spatial modulation weights from text
        modulation = self.text_proj(text_embedding)  # [B, C]
        modulation = modulation.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

        # Apply modulation
        fused_features = img_features * modulation

        return fused_features, similarity


class FiLMFusion(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) fusion.

    Generates scale (gamma) and shift (beta) parameters from text
    to modulate image features: gamma * features + beta

    Args:
        img_channels: Number of image feature channels
        text_dim: Dimension of text embedding
    """

    def __init__(
        self,
        img_channels: int = 256,
        text_dim: int = 768
    ):
        super(FiLMFusion, self).__init__()

        # Generate gamma (scale) from text
        self.gamma_gen = nn.Sequential(
            nn.Linear(text_dim, img_channels),
            nn.LayerNorm(img_channels)
        )

        # Generate beta (shift) from text
        self.beta_gen = nn.Sequential(
            nn.Linear(text_dim, img_channels),
            nn.LayerNorm(img_channels)
        )

    def forward(
        self,
        img_features: torch.Tensor,
        text_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply FiLM modulation.

        Args:
            img_features: Image feature map [B, C, H, W]
            text_embedding: Text embedding [B, text_dim]

        Returns:
            Modulated features [B, C, H, W]
        """
        # Generate modulation parameters
        gamma = self.gamma_gen(text_embedding)  # [B, C]
        beta = self.beta_gen(text_embedding)  # [B, C]

        # Reshape for broadcasting
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

        # Apply FiLM: gamma * x + beta
        return gamma * img_features + beta


class HybridFusion(nn.Module):
    """
    Hybrid fusion combining multiple fusion strategies.

    Uses FiLM for early layers, cross-attention for bottleneck,
    and cosine similarity for final feature alignment.
    """

    def __init__(
        self,
        img_channels: int = 256,
        text_dim: int = 768,
        num_heads: int = 8
    ):
        super(HybridFusion, self).__init__()

        self.film = FiLMFusion(img_channels, text_dim)
        self.cross_attn = CrossAttentionFusion(img_channels, text_dim, num_heads)
        self.cosine = CosineSimilarityFusion(img_channels, text_dim)

        # Learnable fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(3) / 3)

    def forward(
        self,
        img_features: torch.Tensor,
        text_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply hybrid fusion.

        Args:
            img_features: Image feature map [B, C, H, W]
            text_embedding: Text embedding [B, text_dim]

        Returns:
            fused_features: Combined fused features [B, C, H, W]
            similarity: Cosine similarity score [B]
        """
        # Apply each fusion method
        film_out = self.film(img_features, text_embedding)
        attn_out = self.cross_attn(img_features, text_embedding)
        cosine_out, similarity = self.cosine(img_features, text_embedding)

        # Normalize weights
        weights = F.softmax(self.fusion_weights, dim=0)

        # Weighted combination
        fused = weights[0] * film_out + weights[1] * attn_out + weights[2] * cosine_out

        return fused, similarity
