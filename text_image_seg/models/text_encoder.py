"""
Text Encoder using CLIP for generating text embeddings.
Supports both pre-computed embeddings and on-the-fly encoding.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
import os


class CLIPTextEncoder(nn.Module):
    """
    CLIP-based text encoder for generating text embeddings from captions.

    Can operate in two modes:
    1. Pre-computed: Load pre-computed embeddings from file
    2. On-the-fly: Use CLIP model to encode text during forward pass

    Args:
        embed_dim: Output embedding dimension (default: 512 for CLIP ViT-B/32)
        projection_dim: Dimension to project embeddings to (for matching image features)
        pretrained_path: Path to pre-computed embeddings file
        use_projection: Whether to use projection MLP
        freeze_clip: Whether to freeze CLIP weights (only used if encoding on-the-fly)
    """

    def __init__(
        self,
        embed_dim: int = 512,
        projection_dim: int = 768,
        pretrained_path: Optional[str] = None,
        use_projection: bool = True,
        freeze_clip: bool = True,
        device: str = 'cuda'
    ):
        super(CLIPTextEncoder, self).__init__()

        self.embed_dim = embed_dim
        self.projection_dim = projection_dim
        self.use_projection = use_projection
        self.freeze_clip = freeze_clip
        self.device = device

        # Pre-computed embeddings storage
        self.embeddings_dict: Dict[str, torch.Tensor] = {}

        # Load pre-computed embeddings if path provided
        if pretrained_path is not None and os.path.exists(pretrained_path):
            self.load_embeddings(pretrained_path)
            self.use_precomputed = True
        else:
            self.use_precomputed = False
            self._init_clip_model()

        # Projection MLP to match image encoder dimensions
        if use_projection:
            self.projection = nn.Sequential(
                nn.Linear(embed_dim, projection_dim),
                nn.LayerNorm(projection_dim),
                nn.GELU(),
                nn.Linear(projection_dim, projection_dim),
                nn.LayerNorm(projection_dim)
            )
        else:
            self.projection = nn.Identity()

    def _init_clip_model(self):
        """Initialize CLIP model for on-the-fly encoding."""
        try:
            import clip
            self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            if self.freeze_clip:
                for param in self.clip_model.parameters():
                    param.requires_grad = False
            self.clip_available = True
        except ImportError:
            print("Warning: CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")
            self.clip_available = False

    def load_embeddings(self, path: str):
        """Load pre-computed embeddings from file."""
        data = torch.load(path, map_location=self.device)
        self.embeddings_dict = data['embeddings']
        print(f"Loaded {len(self.embeddings_dict)} pre-computed text embeddings")

    def save_embeddings(self, path: str):
        """Save computed embeddings to file."""
        torch.save({'embeddings': self.embeddings_dict}, path)
        print(f"Saved {len(self.embeddings_dict)} text embeddings to {path}")

    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        Encode text using CLIP.

        Args:
            text: Single string or list of strings to encode

        Returns:
            Text embeddings of shape [N, embed_dim]
        """
        if isinstance(text, str):
            text = [text]

        if not self.clip_available:
            raise RuntimeError("CLIP model not available. Please load pre-computed embeddings.")

        import clip
        tokens = clip.tokenize(text, truncate=True).to(self.device)

        with torch.no_grad() if self.freeze_clip else torch.enable_grad():
            text_features = self.clip_model.encode_text(tokens)
            text_features = text_features.float()

        return text_features

    def get_embedding(self, task_id: int, stain: str) -> torch.Tensor:
        """
        Get embedding for a specific task and stain combination.

        Args:
            task_id: Task/class ID (0-5)
            stain: Stain type (HE, PAS, SIL, TRI)

        Returns:
            Text embedding tensor of shape [1, projection_dim]
        """
        key = f"{task_id}|{stain}"

        if key in self.embeddings_dict:
            embedding = self.embeddings_dict[key]
            if not isinstance(embedding, torch.Tensor):
                embedding = torch.tensor(embedding)
            embedding = embedding.to(self.device).float()
        else:
            raise KeyError(f"No embedding found for task_id={task_id}, stain={stain}")

        # Apply projection
        if embedding.dim() == 1:
            embedding = embedding.unsqueeze(0)

        projected = self.projection(embedding)
        return projected

    def forward(
        self,
        task_ids: torch.Tensor,
        stains: List[str],
        texts: Optional[List[str]] = None
    ) -> torch.Tensor:
        """
        Forward pass to get text embeddings for a batch.

        Args:
            task_ids: Tensor of task IDs [B]
            stains: List of stain types for each sample in batch
            texts: Optional list of raw text captions (for on-the-fly encoding)

        Returns:
            Batch of text embeddings [B, projection_dim]
        """
        batch_size = task_ids.shape[0]
        embeddings = []

        if self.use_precomputed:
            for i in range(batch_size):
                tid = task_ids[i].item() if isinstance(task_ids[i], torch.Tensor) else task_ids[i]
                stain = stains[i] if isinstance(stains, list) else stains
                emb = self.get_embedding(int(tid), stain)
                embeddings.append(emb)
        else:
            if texts is None:
                raise ValueError("texts must be provided when not using pre-computed embeddings")
            raw_embeddings = self.encode_text(texts)
            for emb in raw_embeddings:
                projected = self.projection(emb.unsqueeze(0))
                embeddings.append(projected)

        return torch.cat(embeddings, dim=0)


class TextEmbeddingLookup(nn.Module):
    """
    Learnable text embedding lookup table as an alternative to CLIP.
    Similar to the original cls_emb in PrPSeg but with more structure.

    Args:
        num_classes: Number of task classes
        num_stains: Number of stain types
        embed_dim: Embedding dimension
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_stains: int = 4,
        embed_dim: int = 768
    ):
        super(TextEmbeddingLookup, self).__init__()

        self.num_classes = num_classes
        self.num_stains = num_stains
        self.embed_dim = embed_dim

        # Learnable embeddings
        self.class_embeddings = nn.Embedding(num_classes, embed_dim // 2)
        self.stain_embeddings = nn.Embedding(num_stains, embed_dim // 2)

        # Stain name to index mapping
        self.stain_to_idx = {'HE': 0, 'PAS': 1, 'SIL': 2, 'TRI': 3}

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

    def forward(
        self,
        task_ids: torch.Tensor,
        stains: List[str]
    ) -> torch.Tensor:
        """
        Get combined class-stain embeddings.

        Args:
            task_ids: Tensor of task IDs [B]
            stains: List of stain names

        Returns:
            Combined embeddings [B, embed_dim]
        """
        # Get class embeddings
        class_emb = self.class_embeddings(task_ids.long())  # [B, embed_dim//2]

        # Convert stain names to indices
        stain_indices = torch.tensor(
            [self.stain_to_idx.get(s, 1) for s in stains],  # default to PAS
            device=task_ids.device
        )
        stain_emb = self.stain_embeddings(stain_indices)  # [B, embed_dim//2]

        # Concatenate and fuse
        combined = torch.cat([class_emb, stain_emb], dim=1)  # [B, embed_dim]
        return self.fusion(combined)
