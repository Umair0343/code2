"""
Dataset classes for Text-Image Segmentation.
Extends the original MOTSDataset with text/stain information.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import imgaug.augmenters as iaa
import scipy.ndimage
from typing import Dict, List, Optional, Tuple, Any


class TextImageDataset(Dataset):
    """
    Dataset for training text-guided image segmentation.

    Loads images, masks, and associated text/stain information.
    Implements the 80% foreground rejection rule from PrPSeg.

    Args:
        csv_path: Path to CSV file with image/label paths
        captions_path: Path to captions.txt file
        crop_size: Size to crop/pad images to
        augment: Whether to apply data augmentation
        edge_weight: Weight for edge pixels in loss
    """

    # Task ID to class name mapping
    TASK_NAMES = {
        0: 'DT',   # Distal Tubule
        1: 'PT',   # Proximal Tubule
        2: 'CAP',  # Glomerular Capsule
        3: 'TUFT', # Glomerular Tuft
        4: 'VES',  # Arteries/Vessels
        5: 'PTC'   # Peritubular Capillaries
    }

    # Scale ID to magnification mapping
    SCALE_NAMES = {
        0: '5x',
        1: '10x',
        2: '20x',
        3: '40x'
    }

    def __init__(
        self,
        csv_path: str,
        captions_path: Optional[str] = None,
        crop_size: Tuple[int, int] = (512, 512),
        augment: bool = True,
        edge_weight: float = 1.0,
        max_foreground_ratio: float = 0.8,
        max_crop_attempts: int = 50,
        task_ids: Optional[List[int]] = None  # Filter to specific tasks
    ):
        super().__init__()

        self.csv_path = csv_path
        self.crop_h, self.crop_w = crop_size
        self.augment = augment
        self.edge_weight = edge_weight
        self.max_foreground_ratio = max_foreground_ratio
        self.max_crop_attempts = max_crop_attempts

        # Load CSV data
        self.df = pd.read_csv(csv_path, sep='\t')
        
        # Filter to specific task_ids if provided
        if task_ids is not None:
            self.df = self.df[self.df['task_id'].isin(task_ids)].reset_index(drop=True)
            print(f"Filtered to task_ids {task_ids}: {len(self.df)} samples")
        else:
            print(f"Loaded {len(self.df)} samples from {csv_path}")

        # Load captions
        self.captions = {}
        if captions_path and os.path.exists(captions_path):
            self._load_captions(captions_path)

        # Initialize augmentation transforms
        self._init_augmentations()

    def _load_captions(self, path: str):
        """Load captions from text file.
        
        Expected format: task_id|stain|caption
        Lines starting with # are comments.
        """
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                parts = line.split('|')
                if len(parts) >= 3:
                    task_id = parts[0]
                    stain = parts[1]
                    caption = '|'.join(parts[2:])  # Handle captions with | in them
                    key = f"{task_id}|{stain}"
                    self.captions[key] = caption
        print(f"Loaded {len(self.captions)} captions")

    def _init_augmentations(self):
        """Initialize imgaug augmentation pipelines."""

        # Spatial augmentations (applied to both image and mask)
        self.image_mask_aug = iaa.Sequential([
            iaa.Affine(translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)}),
            iaa.Affine(rotate=(-180, 180)),
            iaa.Affine(shear=(-16, 16)),
            iaa.Fliplr(0.5),
            iaa.ScaleX((0.75, 1.5)),
            iaa.ScaleY((0.75, 1.5))
        ])

        # Color augmentations (image only)
        self.image_aug_color = iaa.Sequential([
            iaa.GammaContrast((0, 2.0)),
            iaa.Add((-0.1, 0.1), per_channel=0.5),
        ])

        # Noise augmentations (image only)
        self.image_aug_noise = iaa.Sequential([
            iaa.CoarseDropout((0.0, 0.05), size_percent=(0.00, 0.25)),
            iaa.GaussianBlur(sigma=(0, 1.0)),
            iaa.AdditiveGaussianNoise(scale=(0, 0.1)),
        ])

        # Crop and pad
        self.crop512 = iaa.CropToFixedSize(width=512, height=512, position='uniform')
        self.pad512 = iaa.PadToFixedSize(width=512, height=512, position='uniform')

    def _extract_stain(self, path: str) -> str:
        """Extract stain type from image path."""
        parts = path.split('/')
        for p in parts:
            if p in ['HE', 'PAS', 'SIL', 'TRI']:
                return p
        return 'PAS'  # Default

    def _get_caption(self, task_id: int, stain: str) -> str:
        """Get caption for task/stain combination."""
        key = f"{task_id}|{stain}"
        if key in self.captions:
            return self.captions[key]
        # Fallback to class name only
        return f"Segmentation of {self.TASK_NAMES.get(task_id, 'unknown')} in kidney pathology"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Get a single sample."""

        row = self.df.iloc[index]

        # Load image and label
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        label = np.array(Image.open(row['label_path']).convert('RGB'))

        # Get metadata
        name = row['name']
        layer_id = int(row['layer_id'])
        task_id = int(row['task_id'])
        scale_id = int(row['scale_id'])

        # Extract stain from path
        stain = self._extract_stain(row['image_path'])

        # Get caption
        caption = self._get_caption(task_id, stain)

        # Ensure 3 channels for image, take first channel for label
        image = image[:, :, :3]
        label = label[:, :, :3]

        # Convert label to float32 for imgaug heatmaps (required by imgaug)
        label = label.astype(np.float32) / 255.0

        # Add batch dimension for imgaug
        image = np.expand_dims(image, axis=0)
        label = np.expand_dims(label, axis=0)

        # Handle different input sizes
        H = image.shape[1]

        if H == 1024:
            # Crop to 512x512, rejecting patches with >80% foreground
            cnt = 0
            image_crop, label_crop = self.crop512(images=image, heatmaps=label)

            while (label_crop.sum() > self.max_foreground_ratio * 512 * 512 * 3
                   and cnt <= self.max_crop_attempts):
                image_crop, label_crop = self.crop512(images=image, heatmaps=label)
                cnt += 1

            image, label = image_crop, label_crop

        elif H == 256:
            # Pad to 512x512
            image, label = self.pad512(images=image, heatmaps=label)

        # Apply augmentations
        if self.augment:
            seed = np.random.rand(4)

            if seed[0] > 0.5:
                image, label = self.image_mask_aug(images=image, heatmaps=label)

            if seed[1] > 0.5:
                image = self.image_aug_color(images=image)

            if seed[2] > 0.5:
                image = self.image_aug_noise(images=image)

        # Binarize label
        label[label >= 0.5] = 1.0
        label[label < 0.5] = 0.0

        # Remove batch dimension and transpose
        image = image[0].transpose((2, 0, 1))  # [C, H, W]
        label = label[0, :, :, 0]  # [H, W]

        # Convert to float
        image = image.astype(np.float32)
        label = label.astype(np.float32)

        # Compute edge weight mask
        if self.edge_weight > 0:
            weight = scipy.ndimage.morphology.binary_dilation(
                label == 1, iterations=2
            ) & ~label.astype(bool)
            weight = weight.astype(np.float32) * self.edge_weight + 1.0
        else:
            weight = np.ones_like(label, dtype=np.float32)

        return {
            'image': torch.from_numpy(image.copy()),
            'label': torch.from_numpy(label.copy()),
            'weight': torch.from_numpy(weight.copy()),
            'name': name,
            'layer_id': layer_id,
            'task_id': task_id,
            'scale_id': scale_id,
            'stain': stain,
            'caption': caption
        }


class TextImageValDataset(Dataset):
    """
    Validation dataset for text-guided image segmentation.
    Similar to TextImageDataset but without augmentation.
    """

    TASK_NAMES = TextImageDataset.TASK_NAMES
    SCALE_NAMES = TextImageDataset.SCALE_NAMES

    def __init__(
        self,
        csv_path: str,
        captions_path: Optional[str] = None,
        pad_size: int = 1024,
        task_ids: Optional[List[int]] = None  # Filter to specific tasks
    ):
        super().__init__()

        self.csv_path = csv_path
        self.pad_size = pad_size

        # Load CSV data
        self.df = pd.read_csv(csv_path, sep='\t')
        
        # Filter to specific task_ids if provided
        if task_ids is not None:
            self.df = self.df[self.df['task_id'].isin(task_ids)].reset_index(drop=True)
            print(f"Val: Filtered to task_ids {task_ids}: {len(self.df)} samples")
        else:
            print(f"Loaded {len(self.df)} validation samples")

        # Load captions
        self.captions = {}
        if captions_path and os.path.exists(captions_path):
            self._load_captions(captions_path)

        # Padding transform
        self.pad1024 = iaa.PadToFixedSize(
            width=pad_size, height=pad_size, position='center'
        )

    def _load_captions(self, path: str):
        """Load captions from text file.
        
        Expected format: task_id|stain|caption
        """
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                parts = line.split('|')
                if len(parts) >= 3:
                    task_id = parts[0]
                    stain = parts[1]
                    caption = '|'.join(parts[2:])
                    key = f"{task_id}|{stain}"
                    self.captions[key] = caption

    def _extract_stain(self, path: str) -> str:
        """Extract stain type from image path."""
        parts = path.split('/')
        for p in parts:
            if p in ['HE', 'PAS', 'SIL', 'TRI']:
                return p
        return 'PAS'

    def _get_caption(self, task_id: int, stain: str) -> str:
        """Get caption for task/stain combination."""
        key = f"{task_id}|{stain}"
        return self.captions.get(
            key,
            f"Segmentation of {self.TASK_NAMES.get(task_id, 'unknown')}"
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Get a single validation sample."""

        row = self.df.iloc[index]

        # Load image and label
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        label = np.array(Image.open(row['label_path']).convert('RGB'))

        # Get metadata
        name = row['name']
        layer_id = int(row['layer_id'])
        task_id = int(row['task_id'])
        scale_id = int(row['scale_id'])
        stain = self._extract_stain(row['image_path'])
        caption = self._get_caption(task_id, stain)

        # Ensure correct channels
        image = image[:, :, :3]
        label = label[:, :, :3]

        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        label = np.expand_dims(label, axis=0)

        # Pad if needed
        H = image.shape[1]
        if H < self.pad_size:
            image, label = self.pad1024(images=image, heatmaps=label)

        # Binarize label
        label[label >= 0.5] = 1.0
        label[label < 0.5] = 0.0

        # Remove batch dimension and transpose
        image = image[0].transpose((2, 0, 1))
        label = label[0, :, :, 0]

        # Convert to float
        image = image.astype(np.float32)
        label = label.astype(np.float32)
        weight = np.ones_like(label, dtype=np.float32)

        return {
            'image': torch.from_numpy(image.copy()),
            'label': torch.from_numpy(label.copy()),
            'weight': torch.from_numpy(weight.copy()),
            'name': name,
            'layer_id': layer_id,
            'task_id': task_id,
            'scale_id': scale_id,
            'stain': stain,
            'caption': caption
        }


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Custom collate function to handle mixed data types."""

    images = torch.stack([item['image'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    weights = torch.stack([item['weight'] for item in batch])

    task_ids = torch.tensor([item['task_id'] for item in batch])
    scale_ids = torch.tensor([item['scale_id'] for item in batch])

    names = [item['name'] for item in batch]
    stains = [item['stain'] for item in batch]
    captions = [item['caption'] for item in batch]

    return {
        'image': images,
        'label': labels,
        'weight': weights,
        'name': names,
        'task_id': task_ids,
        'scale_id': scale_ids,
        'stain': stains,
        'caption': captions
    }


def create_dataloaders(
    train_csv: str,
    val_csv: str,
    captions_path: str,
    batch_size: int = 4,
    num_workers: int = 4,
    task_ids: Optional[List[int]] = None  # Filter to specific tasks
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders.
    
    Args:
        train_csv: Path to training CSV file
        val_csv: Path to validation CSV file  
        captions_path: Path to captions.txt file
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        task_ids: Optional list of task IDs to filter to (e.g., [0,1,2,3])
    """

    train_dataset = TextImageDataset(
        csv_path=train_csv,
        captions_path=captions_path,
        augment=True,
        task_ids=task_ids
    )

    val_dataset = TextImageValDataset(
        csv_path=val_csv,
        captions_path=captions_path,
        task_ids=task_ids
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_loader, val_loader
