"""
Image Encoder based on UNet2D architecture from PrPSeg.
Modified to support text embedding integration at each layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional


class NoBottleneck(nn.Module):
    """
    Residual block without bottleneck, using GroupNorm.
    From original PrPSeg implementation.
    """

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: Tuple[int, int] = (1, 1),
        dilation: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        super(NoBottleneck, self).__init__()

        self.gn1 = nn.GroupNorm(16, inplanes)
        self.conv1 = nn.Conv2d(
            inplanes, planes,
            kernel_size=3, stride=stride, padding=1, dilation=1, bias=False
        )
        self.relu = nn.ReLU(inplace=True)

        self.gn2 = nn.GroupNorm(16, planes)
        self.conv2 = nn.Conv2d(
            planes, planes,
            kernel_size=3, stride=1, padding=1, dilation=1, bias=False
        )

        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.gn1(x)
        out = self.relu(out)
        out = self.conv1(out)

        out = self.gn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        return out


class UNet2DEncoder(nn.Module):
    """
    UNet2D Encoder with multi-scale feature extraction.

    Architecture:
        - Input: [B, 3, H, W]
        - Layer 0: 32 channels, stride 1
        - Layer 1: 64 channels, stride 2 (H/2, W/2)
        - Layer 2: 128 channels, stride 2 (H/4, W/4)
        - Layer 3: 256 channels, stride 2 (H/8, W/8)
        - Layer 4: 256 channels, stride 2 (H/16, W/16)

    Total embedding dimension: 32 + 32 + 64 + 128 + 256 + 256 = 768

    Args:
        in_channels: Input image channels (default: 3 for RGB)
        base_channels: Base number of channels (default: 32)
        num_scales: Number of scale tokens (default: 4)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_scales: int = 4
    ):
        super(UNet2DEncoder, self).__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_scales = num_scales

        # Channel dimensions at each layer
        self.layer_channels = [32, 32, 64, 128, 256, 256]  # Last one is for head
        self.total_embed_dim = sum(self.layer_channels)  # 768

        # Initial convolution
        self.conv1 = nn.Conv2d(
            in_channels, 32,
            kernel_size=3, stride=1, padding=1, bias=False
        )

        # Encoder layers
        self.layer0 = self._make_layer(32, 32, num_blocks=1, stride=(1, 1))
        self.layer1 = self._make_layer(32, 64, num_blocks=2, stride=(2, 2))
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=(2, 2))
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=(2, 2))
        self.layer4 = self._make_layer(256, 256, num_blocks=2, stride=(2, 2))

        # Fusion convolution
        self.fusionConv = nn.Sequential(
            nn.GroupNorm(16, 256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False)
        )

        # Global Average Pooling
        self.GAP = nn.Sequential(
            nn.GroupNorm(16, 256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Scale embeddings (learnable, similar to original)
        self.scale_emb = nn.Parameter(
            torch.randn(1, num_scales, self.total_embed_dim)
        )

        # Upsample layers
        self.upsamplex2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # Decoder layers
        self.x8_resb = self._make_layer(256, 128, num_blocks=1, stride=(1, 1))
        self.x4_resb = self._make_layer(128, 64, num_blocks=1, stride=(1, 1))
        self.x2_resb = self._make_layer(64, 32, num_blocks=1, stride=(1, 1))
        self.x1_resb = self._make_layer(32, 32, num_blocks=1, stride=(1, 1))

        # Pre-classification convolution
        self.precls_conv = nn.Sequential(
            nn.GroupNorm(16, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, kernel_size=1)
        )

    def _make_layer(
        self,
        inplanes: int,
        planes: int,
        num_blocks: int,
        stride: Tuple[int, int] = (1, 1)
    ) -> nn.Sequential:
        """Create a layer with multiple residual blocks."""

        downsample = None
        if stride[0] != 1 or stride[1] != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.GroupNorm(16, inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, padding=0, bias=False)
            )

        layers = []
        layers.append(NoBottleneck(inplanes, planes, stride, downsample=downsample))
        for _ in range(1, num_blocks):
            layers.append(NoBottleneck(planes, planes))

        return nn.Sequential(*layers)

    def split_text_embedding(self, text_emb: torch.Tensor) -> List[torch.Tensor]:
        """
        Split text embedding into per-layer tokens.

        Args:
            text_emb: [B, 768] text embedding

        Returns:
            List of 6 tensors with shapes matching layer channels
        """
        tokens = []
        start = 0
        for channels in self.layer_channels:
            end = start + channels
            token = text_emb[:, start:end].unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            tokens.append(token)
            start = end
        return tokens

    def split_scale_embedding(self, scale_id: int, batch_size: int) -> List[torch.Tensor]:
        """
        Get scale embedding split into per-layer tokens.

        Args:
            scale_id: Scale index (0-3)
            batch_size: Batch size

        Returns:
            List of 6 tensors with shapes matching layer channels
        """
        scale_emb = self.scale_emb[:, scale_id, :].repeat(batch_size, 1)  # [B, 768]
        return self.split_text_embedding(scale_emb)

    def forward(
        self,
        x: torch.Tensor,
        text_embedding: torch.Tensor,
        scale_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through encoder.

        Args:
            x: Input image [B, 3, H, W]
            text_embedding: Text embedding from CLIP [B, 768]
            scale_id: Scale index for this batch

        Returns:
            features: Final feature map [B, 8, H, W]
            bottleneck: Bottleneck features [B, 256, 1, 1]
            skip_connections: List of skip connection tensors
        """
        B = x.shape[0]

        # Split embeddings into per-layer tokens
        text_tokens = self.split_text_embedding(text_embedding)
        scale_tokens = self.split_scale_embedding(scale_id, B)

        # Initial conv
        x = self.conv1(x)

        # Encoder with token addition
        x = self.layer0(x + text_tokens[0] + scale_tokens[0])
        skip0 = x

        x = self.layer1(x + text_tokens[1] + scale_tokens[1])
        skip1 = x

        x = self.layer2(x + text_tokens[2] + scale_tokens[2])
        skip2 = x

        x = self.layer3(x + text_tokens[3] + scale_tokens[3])
        skip3 = x

        x = self.layer4(x + text_tokens[4] + scale_tokens[4])

        # Fusion
        x = self.fusionConv(x)

        # Global features for dynamic head
        x_feat = self.GAP(x)  # [B, 256, 1, 1]

        # Add head token
        head_token = text_tokens[5] + scale_tokens[5]
        x_cond = x_feat + head_token

        # Decoder
        x = self.upsamplex2(x)
        x = x + skip3
        x = self.x8_resb(x)

        x = self.upsamplex2(x)
        x = x + skip2
        x = self.x4_resb(x)

        x = self.upsamplex2(x)
        x = x + skip1
        x = self.x2_resb(x)

        x = self.upsamplex2(x)
        x = x + skip0
        x = self.x1_resb(x)

        # Pre-classification features
        features = self.precls_conv(x)  # [B, 8, H, W]

        return features, x_cond, [skip0, skip1, skip2, skip3]


class DynamicHead(nn.Module):
    """
    Dynamic convolution head that generates instance-specific weights.

    Takes conditioning vector and generates weights for final segmentation layers.
    """

    def __init__(
        self,
        cond_channels: int = 256,
        feature_channels: int = 8,
        num_classes: int = 2
    ):
        super(DynamicHead, self).__init__()

        self.feature_channels = feature_channels
        self.num_classes = num_classes

        # Weight and bias sizes for 3-layer conv: 8->8->8->2
        self.weight_nums = [8*8, 8*8, 8*2]  # 64, 64, 16
        self.bias_nums = [8, 8, 2]  # 8, 8, 2
        total_params = sum(self.weight_nums) + sum(self.bias_nums)  # 162

        # Controller generates dynamic parameters
        self.controller = nn.Conv2d(cond_channels, total_params, kernel_size=1)

    def parse_dynamic_params(
        self,
        params: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Parse controller output into weights and biases."""

        num_insts = params.size(0)
        params_splits = list(torch.split_with_sizes(
            params, self.weight_nums + self.bias_nums, dim=1
        ))

        weight_splits = params_splits[:3]
        bias_splits = params_splits[3:]

        # Reshape weights and biases
        weight_splits[0] = weight_splits[0].reshape(num_insts * 8, 8, 1, 1)
        weight_splits[1] = weight_splits[1].reshape(num_insts * 8, 8, 1, 1)
        weight_splits[2] = weight_splits[2].reshape(num_insts * 2, 8, 1, 1)

        bias_splits[0] = bias_splits[0].reshape(num_insts * 8)
        bias_splits[1] = bias_splits[1].reshape(num_insts * 8)
        bias_splits[2] = bias_splits[2].reshape(num_insts * 2)

        return weight_splits, bias_splits

    def heads_forward(
        self,
        features: torch.Tensor,
        weights: List[torch.Tensor],
        biases: List[torch.Tensor],
        num_insts: int
    ) -> torch.Tensor:
        """Apply dynamic convolutions."""

        x = features
        for i, (w, b) in enumerate(zip(weights, biases)):
            x = F.conv2d(x, w, bias=b, stride=1, padding=0, groups=num_insts)
            if i < len(weights) - 1:
                x = F.relu(x)
        return x

    def forward(
        self,
        features: torch.Tensor,
        conditioning: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate segmentation logits using dynamic head.

        Args:
            features: Feature maps [B, 8, H, W]
            conditioning: Conditioning vector [B, 256, 1, 1]

        Returns:
            logits: Segmentation logits [B, 2, H, W]
        """
        N, _, H, W = features.size()

        # Generate dynamic parameters
        params = self.controller(conditioning)
        params = params.squeeze(-1).squeeze(-1)  # [B, 162]

        # Parse into weights and biases
        weights, biases = self.parse_dynamic_params(params)

        # Reshape features for grouped convolution
        features = features.reshape(1, -1, H, W)  # [1, B*8, H, W]

        # Apply dynamic convolutions
        logits = self.heads_forward(features, weights, biases, N)

        # Reshape output
        logits = logits.reshape(N, 2, H, W)

        return logits
