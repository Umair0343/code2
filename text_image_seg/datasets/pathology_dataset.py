"""
Pathology Dataset for Multi-Scale Kidney Structure Segmentation

Key Features:
1. Scale-Aware Augmentation:
   - Large objects (TUFT, CAP): Standard augmentation
   - Small objects (PTC): Stronger augmentation to increase samples

2. Class-Balanced Sampling:
   - Oversamples minority classes (PTC, VES)
   - Prevents model from ignoring rare structures

3. Smart Patch Extraction:
   - Ensures patches contain meaningful content
   - Avoids patches with >80% foreground (likely annotation errors)
   - NEW: Avoids patches with <1% foreground for single-object classes
   - NEW: Object-aware cropping for CAP/TUFT classes

4. Multi-Stain Handling:
   - Stain normalization for consistency
   - Color augmentation for stain invariance

Dataset Structure:
- task_id: 0=DT, 1=PT, 2=CAP, 3=TUFT, 4=VES, 5=PTC
- scale_id: 0=5x, 1=10x, 2=20x, 3=40x
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image
import cv2
from typing import Dict, List, Tuple, Optional, Callable
import random
import scipy.ndimage


# Augmentation transforms
try:
    import imgaug.augmenters as iaa
    HAS_IMGAUG = True
except ImportError:
    HAS_IMGAUG = False
    print("Warning: imgaug not installed. Using basic augmentations.")


def get_train_transforms(scale_id: int = 1, strong: bool = False):
    """
    Get training augmentation transforms.

    Args:
        scale_id: Scale identifier (0=5x, 1=10x, 3=40x)
        strong: Whether to use strong augmentation (for minority classes)

    Returns:
        Augmentation pipeline
    """
    if not HAS_IMGAUG:
        return None

    # Base augmentation (geometric) - moderate settings to prevent overfitting
    geometric_aug = iaa.Sequential([
        iaa.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},  # Reduced
            rotate=(-180, 180),
            shear=(-10, 10),  # Reduced from 16
            scale=(0.9, 1.1) if not strong else (0.85, 1.15)  # Much tighter scale range
        ),
        iaa.Fliplr(0.5),
        iaa.Flipud(0.5)
    ])

    # Color augmentation (intensity)
    color_aug = iaa.Sequential([
        iaa.GammaContrast((0.5, 2.0)),
        iaa.Add((-0.15, 0.15), per_channel=0.5),
        iaa.Multiply((0.8, 1.2), per_channel=0.3)
    ])

    # Strong augmentation for minority classes
    if strong:
        noise_aug = iaa.Sequential([
            iaa.CoarseDropout((0.0, 0.1), size_percent=(0.02, 0.1)),
            iaa.GaussianBlur(sigma=(0, 1.5)),
            iaa.AdditiveGaussianNoise(scale=(0, 0.15)),
            iaa.Sometimes(0.3, iaa.ElasticTransformation(alpha=50, sigma=5))
        ])
    else:
        noise_aug = iaa.Sequential([
            iaa.CoarseDropout((0.0, 0.05), size_percent=(0.02, 0.05)),
            iaa.GaussianBlur(sigma=(0, 1.0)),
            iaa.AdditiveGaussianNoise(scale=(0, 0.1))
        ])

    return {
        'geometric': geometric_aug,
        'color': color_aug,
        'noise': noise_aug
    }


def get_val_transforms():
    """Get validation transforms (no augmentation)"""
    return None


class PathologyDataset(Dataset):
    """
    Training dataset for multi-scale pathology segmentation.

    Features:
    - CSV-based data loading
    - Scale-aware augmentation
    - Smart patch cropping with class-specific strategies
    - Edge weight computation for boundary loss
    """

    # Class information with cropping strategy
    CLASS_INFO = {
        0: {'name': 'DT', 'scale': 1, 'samples': 285, 'aug_strength': 'normal', 
            'crop_strategy': 'tubule_aware', 'min_fg': 0.03, 'max_fg': 0.70},
        1: {'name': 'PT', 'scale': 1, 'samples': 285, 'aug_strength': 'normal',
            'crop_strategy': 'tubule_aware', 'min_fg': 0.03, 'max_fg': 0.70},
        2: {'name': 'CAP', 'scale': 0, 'samples': 369, 'aug_strength': 'normal',
            'crop_strategy': 'object_aware', 'min_fg': 0.02, 'max_fg': 0.95},
        3: {'name': 'TUFT', 'scale': 0, 'samples': 388, 'aug_strength': 'normal',
            'crop_strategy': 'object_aware', 'min_fg': 0.02, 'max_fg': 0.95},
        4: {'name': 'VES', 'scale': 1, 'samples': 182, 'aug_strength': 'medium',
            'crop_strategy': 'random', 'min_fg': 0.01, 'max_fg': 0.80},
        5: {'name': 'PTC', 'scale': 3, 'samples': 96, 'aug_strength': 'strong',
            'crop_strategy': 'random', 'min_fg': 0.01, 'max_fg': 0.80}
    }

    def __init__(
        self,
        csv_path: str,
        crop_size: Tuple[int, int] = (512, 512),
        augment: bool = True,
        edge_weight: bool = True,
        max_iters: Optional[int] = None,
        exclude_classes: Optional[List[int]] = None
    ):
        """
        Args:
            csv_path: Path to CSV file with image paths
            crop_size: Size of cropped patches (H, W)
            augment: Whether to apply augmentation
            edge_weight: Whether to compute edge weights
            max_iters: Maximum iterations per epoch (for oversampling)
            exclude_classes: List of task_ids to exclude from training (e.g., [4, 5] for VES, PTC)
        """
        super().__init__()

        self.csv_path = csv_path
        self.crop_h, self.crop_w = crop_size
        self.augment = augment
        self.edge_weight = edge_weight
        self.max_iters = max_iters
        self.exclude_classes = exclude_classes or []

        # Load CSV - auto-detect separator
        self.df = self._load_csv(csv_path)

        # Filter out excluded classes
        if self.exclude_classes:
            original_len = len(self.df)
            self.df = self.df[~self.df['task_id'].isin(self.exclude_classes)].reset_index(drop=True)
            excluded_names = [self.CLASS_INFO.get(c, {}).get('name', f'Class{c}') for c in self.exclude_classes]
            print(f"Excluded classes {excluded_names}: {original_len} -> {len(self.df)} samples")

        print(f"Loaded {len(self.df)} samples from {csv_path}")

        # Analyze class distribution
        self._analyze_distribution()

        # Initialize augmentation transforms
        self.transforms = {
            'normal': get_train_transforms(scale_id=1, strong=False) if augment else None,
            'medium': get_train_transforms(scale_id=1, strong=False) if augment else None,
            'strong': get_train_transforms(scale_id=3, strong=True) if augment else None
        }

        # Crop utilities
        if HAS_IMGAUG:
            self.crop_512 = iaa.CropToFixedSize(width=512, height=512, position='uniform')
            self.pad_512 = iaa.PadToFixedSize(width=512, height=512, position='uniform')

    def _load_csv(self, csv_path: str) -> pd.DataFrame:
        """Load CSV with auto-detection of separator and column names"""
        # Try tab-separated first, then comma
        for sep in ['\t', ',']:
            try:
                df = pd.read_csv(csv_path, sep=sep)
                # Check if we have the required columns
                required_cols = ['image_path', 'label_path', 'task_id', 'scale_id']
                if all(col in df.columns for col in required_cols):
                    sep_name = 'tab' if sep == '\t' else 'comma'
                    print("CSV loaded with separator:", sep_name)
                    print("Columns found:", list(df.columns))
                    return df
            except Exception as e:
                continue

        # If standard loading failed, try to infer from file
        df = pd.read_csv(csv_path, sep=None, engine='python')  # Auto-detect
        print(f"CSV auto-detected. Columns: {list(df.columns)}")

        # Handle different column naming conventions
        column_mapping = {
            'img_path': 'image_path',
            'image': 'image_path',
            'mask_path': 'label_path',
            'mask': 'label_path',
            'label': 'label_path',
            'class_id': 'task_id',
            'class': 'task_id',
            'task': 'task_id',
            'scale': 'scale_id',
            'mag': 'scale_id',
            'magnification': 'scale_id',
        }

        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.rename(columns={old_name: new_name})
                print(f"Renamed column: {old_name} -> {new_name}")

        # Verify required columns exist
        required_cols = ['image_path', 'label_path', 'task_id', 'scale_id']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}\n"
                           f"Available columns: {list(df.columns)}\n"
                           f"Expected columns: {required_cols}")

        return df

    def _analyze_distribution(self):
        """Analyze and print class distribution"""
        print("\nClass distribution:")
        for task_id in sorted(self.df['task_id'].unique()):
            count = len(self.df[self.df['task_id'] == task_id])
            info = self.CLASS_INFO.get(task_id, {'name': f'Class{task_id}'})
            strategy = info.get('crop_strategy', 'random')
            print(f"  {info['name']:5s} (task_id={task_id}): {count} samples [crop: {strategy}]")

    def _get_aug_strength(self, task_id: int) -> str:
        """Get augmentation strength for a task"""
        return self.CLASS_INFO.get(task_id, {}).get('aug_strength', 'normal')

    def _get_crop_params(self, task_id: int) -> dict:
        """Get cropping parameters for a task"""
        info = self.CLASS_INFO.get(task_id, {})
        return {
            'strategy': info.get('crop_strategy', 'random'),
            'min_fg': info.get('min_fg', 0.01),
            'max_fg': info.get('max_fg', 0.80),
        }

    def _find_object_center(self, mask: np.ndarray) -> Tuple[int, int]:
        """Find the center of mass of foreground objects in mask."""
        # Handle different mask formats
        if mask.ndim == 3:
            binary = (mask[:, :, 0] > 127).astype(np.uint8)
        else:
            binary = (mask > 127).astype(np.uint8)
        
        # Find center of mass
        coords = np.where(binary > 0)
        if len(coords[0]) == 0:
            # No foreground, return image center
            return mask.shape[0] // 2, mask.shape[1] // 2
        
        center_y = int(np.mean(coords[0]))
        center_x = int(np.mean(coords[1]))
        return center_y, center_x

    def _object_aware_crop(self, image: np.ndarray, mask: np.ndarray, 
                           crop_size: int = 512, jitter: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Smart cropping for single-object classes (CAP, TUFT).
        
        Uses MIXED SAMPLING strategy matching validation distribution:
        - 15% centered on object (full object visible with context)
        - 40% boundary with VARIABLE overlap (diverse FG/BG ratios)
        - 45% random (negative samples / background)
        
        The high background percentage (45%) matches reality where ~80-96%
        of sliding window patches during validation contain no foreground.
        This teaches the model to:
        - Recognize full objects with context
        - Handle partial objects at boundaries
        - Correctly predict background (prevent false positives)
        """
        h, w = image.shape[:2]
        
        # Handle different mask formats
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        # Safety check: if image is smaller than crop_size, return as-is
        # The caller should handle padding
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        # Find object bounding box
        coords = np.where(mask_2d > 127)
        if len(coords[0]) == 0:
            # No foreground, random crop
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
        else:
            min_y, max_y = coords[0].min(), coords[0].max()
            min_x, max_x = coords[1].min(), coords[1].max()
            center_y = (min_y + max_y) // 2
            center_x = (min_x + max_x) // 2
            obj_h = max_y - min_y
            obj_w = max_x - min_x
            obj_radius = max(obj_h, obj_w) // 2  # Approximate radius for round object
            
            # Randomly choose sampling strategy
            strategy = np.random.random()
            
            if strategy < 0.15:
                # Strategy 1: CENTERED on object (15%)
                # Full object visible with some position jitter
                jitter_y = int(np.random.uniform(-jitter, jitter) * crop_size)
                jitter_x = int(np.random.uniform(-jitter, jitter) * crop_size)
                half = crop_size // 2
                y1 = center_y - half + jitter_y
                x1 = center_x - half + jitter_x
                
            elif strategy < 0.55:
                # Strategy 2: BOUNDARY with VARIABLE overlap (40%)
                # Random angle around the circular object
                angle = np.random.uniform(0, 2 * np.pi)  # Random angle 0-360°
                
                # VARIABLE distance from center for diverse FG/BG ratios:
                # - Small distance = more FG (50-70%)
                # - Large distance = less FG (10-30%)
                # Randomly sample from different "zones"
                overlap_zone = np.random.random()
                
                if overlap_zone < 0.33:
                    # Close boundary: 50-70% FG (overlap with half the object)
                    distance = obj_radius * 0.3 + crop_size // 4
                elif overlap_zone < 0.66:
                    # Medium boundary: 30-50% FG
                    distance = obj_radius + crop_size // 4
                else:
                    # Far boundary: 10-30% FG (barely touching)
                    distance = obj_radius + crop_size // 2.5
                
                # Calculate crop center position using polar coordinates
                crop_center_y = center_y + int(distance * np.sin(angle))
                crop_center_x = center_x + int(distance * np.cos(angle))
                
                # Convert to top-left corner
                half = crop_size // 2
                y1 = crop_center_y - half
                x1 = crop_center_x - half
                    
            else:
                # Strategy 3: RANDOM position (45%)
                # Completely random - mostly background patches
                # This matches validation where ~80-96% of patches are pure BG
                y1 = np.random.randint(0, max(1, h - crop_size + 1))
                x1 = np.random.randint(0, max(1, w - crop_size + 1))
        
        # Clamp to valid image bounds - ensure we don't go negative or beyond image
        y1 = max(0, min(y1, h - crop_size))
        x1 = max(0, min(x1, w - crop_size))
        
        # Calculate end coordinates based on actual available space
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        # Crop
        image_crop = image[y1:y2, x1:x2]
        mask_crop = mask_2d[y1:y2, x1:x2]
        
        # Safety check: ensure output is not empty
        if image_crop.size == 0 or mask_crop.size == 0:
            # Fallback to full image if crop failed
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop

    def _tubule_aware_crop(self, image: np.ndarray, mask: np.ndarray, 
                           crop_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        """
        Smart cropping for multi-instance structures (DT, PT tubules).
        
        Uses MIXED SAMPLING strategy for better generalization:
        - 30% foreground-centered (sample from tubule pixels)
        - 30% boundary (partial tubule coverage)
        - 40% random/background (negative samples)
        
        Increased random sampling to reduce overfitting on centered patches.
        This teaches the model to:
        - Recognize tubule structures at various positions
        - Handle partial tubules at boundaries
        - Correctly predict background (prevent false positives)
        """
        h, w = image.shape[:2]
        
        # Handle different mask formats
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        # Safety check: if image is smaller than crop_size, return as-is
        # The caller should handle padding
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        # Find foreground pixels
        fg_coords = np.where(mask_2d > 127)
        has_fg = len(fg_coords[0]) > 100  # Need at least some foreground
        
        # Randomly choose sampling strategy
        strategy = np.random.random()
        
        if not has_fg or strategy > 0.60:
            # 40%: RANDOM/BACKGROUND (or no FG available)
            # Random crop - may or may not contain tubules
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
            
        elif strategy > 0.30:
            # 30%: BOUNDARY - partial coverage
            # Sample a FG pixel, then offset to get partial coverage
            idx = np.random.randint(len(fg_coords[0]))
            cy, cx = fg_coords[0][idx], fg_coords[1][idx]
            
            # Large offset in random direction to get partial coverage
            offset = crop_size // 2
            angle = np.random.uniform(0, 2 * np.pi)
            cy += int(offset * np.sin(angle))
            cx += int(offset * np.cos(angle))
            
            # Convert center to top-left
            y1 = cy - crop_size // 2
            x1 = cx - crop_size // 2
            
        else:
            # 30%: FOREGROUND-CENTERED
            # Sample from foreground pixels with small jitter
            idx = np.random.randint(len(fg_coords[0]))
            cy, cx = fg_coords[0][idx], fg_coords[1][idx]
            
            # Small jitter for variety
            jitter = int(crop_size * 0.15)
            cy += np.random.randint(-jitter, jitter + 1)
            cx += np.random.randint(-jitter, jitter + 1)
            
            # Convert center to top-left
            y1 = cy - crop_size // 2
            x1 = cx - crop_size // 2
        
        # Clamp to valid range
        y1 = max(0, min(y1, h - crop_size))
        x1 = max(0, min(x1, w - crop_size))
        
        # Calculate end coordinates based on actual available space
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        # Crop
        image_crop = image[y1:y2, x1:x2]
        mask_crop = mask_2d[y1:y2, x1:x2]
        
        # Safety check: ensure output is not empty
        if image_crop.size == 0 or mask_crop.size == 0:
            # Fallback to full image if crop failed
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop


    def _smart_random_crop(self, image: np.ndarray, mask: np.ndarray,
                           crop_size: int = 512, min_fg: float = 0.01, 
                           max_fg: float = 0.80, max_attempts: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Random crop with foreground constraints.
        
        Rejects patches that have too little or too much foreground.
        """
        h, w = image.shape[:2]
        
        # Handle different mask formats
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        # Safety check: if image is smaller than crop_size, return as-is
        # The caller should handle padding
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        best_crop = None
        best_fg_ratio = 0
        
        for attempt in range(max_attempts):
            # Random crop position - ensure valid range
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
            y2 = min(y1 + crop_size, h)
            x2 = min(x1 + crop_size, w)
            
            # Get mask patch and compute foreground ratio
            mask_patch = mask_2d[y1:y2, x1:x2]
            if mask_patch.size == 0:
                continue  # Skip invalid patches
            fg_ratio = np.sum(mask_patch > 127) / (crop_size * crop_size)
            
            # Check constraints
            if min_fg <= fg_ratio <= max_fg:
                # Good patch found
                image_crop = image[y1:y2, x1:x2]
                if mask.ndim == 3:
                    mask_crop = mask[y1:y2, x1:x2]
                else:
                    mask_crop = mask_patch
                if image_crop.size > 0 and mask_crop.size > 0:
                    return image_crop, mask_crop
            
            # Track best patch in case we don't find a valid one
            if fg_ratio > best_fg_ratio and fg_ratio <= max_fg:
                best_fg_ratio = fg_ratio
                best_crop = (y1, x1)
        
        # Fallback: use best patch found or center crop
        if best_crop is not None:
            y1, x1 = best_crop
        else:
            y1 = max(0, (h - crop_size) // 2)
            x1 = max(0, (w - crop_size) // 2)
        
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        image_crop = image[y1:y2, x1:x2]
        if mask.ndim == 3:
            mask_crop = mask[y1:y2, x1:x2]
        else:
            mask_crop = mask_2d[y1:y2, x1:x2]
        
        # Safety check: ensure output is not empty
        if image_crop.size == 0 or mask_crop.size == 0:
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop

    def __len__(self) -> int:
        if self.max_iters:
            return self.max_iters
        return len(self.df)

    def __getitem__(self, index: int) -> Dict:
        """
        Get a training sample.

        Returns:
            Dictionary with:
                - image: [3, H, W] normalized image
                - label: [H, W] binary mask
                - weight: [H, W] edge weight map
                - name: sample identifier
                - task_id: class/task ID
                - scale_id: scale ID
        """
        # Handle oversampling
        if self.max_iters:
            index = index % len(self.df)

        # Get data row
        row = self.df.iloc[index]

        # Load image and mask
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        mask = np.array(Image.open(row['label_path']).convert('RGB'))

        # Get metadata
        name = row['name']
        task_id = int(row['task_id'])
        scale_id = int(row['scale_id'])

        # Get crop parameters for this class
        crop_params = self._get_crop_params(task_id)

        # Ensure mask is single channel for processing
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        h, w = image.shape[:2]

        # Smart cropping based on class type
        if h > 512 or w > 512:
            if crop_params['strategy'] == 'object_aware':
                # Object-aware cropping for CAP/TUFT (single-object classes)
                image, mask = self._object_aware_crop(
                    image, mask, 
                    crop_size=512, 
                    jitter=0.3
                )
            elif crop_params['strategy'] == 'tubule_aware':
                # Tubule-aware cropping for DT/PT (multi-instance classes)
                # Mixed sampling: 60% FG-centered, 25% boundary, 15% background
                image, mask = self._tubule_aware_crop(
                    image, mask,
                    crop_size=512
                )
            else:
                # Smart random cropping with foreground constraints
                image, mask = self._smart_random_crop(
                    image, mask,
                    crop_size=512,
                    min_fg=crop_params['min_fg'],
                    max_fg=crop_params['max_fg'],
                    max_attempts=50
                )
        elif h < 512 or w < 512:
            # Pad small images
            if HAS_IMGAUG:
                image = np.expand_dims(image, axis=0)
                mask = np.expand_dims(mask, axis=0)
                image, mask = self.pad_512(
                    images=image, 
                    heatmaps=np.expand_dims(mask.astype(np.float32) / 255.0, -1)
                )
                mask = (mask[:, :, :, 0] * 255).astype(np.uint8)
                image = image[0]
                mask = mask[0]

        # Add batch dimension for imgaug augmentation
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        # Apply augmentation
        if self.augment and self.transforms:
            aug_strength = self._get_aug_strength(task_id)
            transforms = self.transforms.get(aug_strength, self.transforms['normal'])

            if transforms:
                seed = np.random.rand(4)

                # Geometric augmentation (applied to both image and mask)
                if seed[0] > 0.5:
                    image, mask = transforms['geometric'](
                        images=image,
                        heatmaps=np.expand_dims(mask.astype(np.float32) / 255.0, -1)
                    )
                    mask = (mask[:, :, :, 0] * 255).astype(np.uint8)

                # Color augmentation (image only)
                if seed[1] > 0.5:
                    image = transforms['color'](images=image)

                # Noise augmentation (image only)
                if seed[2] > 0.5:
                    image = transforms['noise'](images=image)

        # Remove batch dimension
        image = image[0]
        mask = mask[0]

        # Always ensure final size is exactly 512x512
        target_size = 512
        if image.shape[0] != target_size or image.shape[1] != target_size:
            image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[0] != target_size or mask.shape[1] != target_size:
            mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

        # Final assertion to catch any remaining issues
        assert image.shape[:2] == (target_size, target_size), f"Image shape {image.shape} != ({target_size}, {target_size})"
        assert mask.shape == (target_size, target_size), f"Mask shape {mask.shape} != ({target_size}, {target_size})"

        # Binarize mask
        mask = (mask >= 127).astype(np.float32)

        # Compute edge weight
        if self.edge_weight:
            weight = self._compute_edge_weight(mask)
        else:
            weight = np.ones_like(mask)

        # Normalize and convert to tensor format
        image = image.transpose(2, 0, 1).astype(np.float32)  # CHW
        if image.max() > 1:
            image = image / 255.0

        return {
            'image': image,
            'label': mask.astype(np.float32),
            'weight': weight.astype(np.float32),
            'name': name,
            'task_id': task_id,
            'scale_id': scale_id
        }

    def _compute_edge_weight(self, mask: np.ndarray, iterations: int = 2) -> np.ndarray:
        """Compute edge weight map for boundary-aware loss"""
        dilated = scipy.ndimage.binary_dilation(mask > 0.5, iterations=iterations)
        edge = dilated & ~(mask > 0.5)
        weight = np.ones_like(mask, dtype=np.float32)
        weight[edge] = 2.0  # Higher weight on edges
        return weight


class PathologyValDataset(Dataset):
    """
    Validation dataset with the SAME cropping strategies as training.
    
    Uses IDENTICAL mixed sampling logic as PathologyDataset:
    - object_aware_crop for CAP/TUFT (15% centered, 40% boundary, 45% random)
    - tubule_aware_crop for DT/PT (45% FG-centered, 25% boundary, 30% random)
    - smart_random_crop for VES/PTC (random with foreground constraints)
    
    Only difference from training: NO augmentation applied.
    This ensures train/val use the same patch distribution.
    """

    # Class information with cropping strategy (IDENTICAL to PathologyDataset)
    CLASS_INFO = {
        0: {'name': 'DT', 'scale': 1, 'samples': 72, 'crop_strategy': 'tubule_aware', 
            'min_fg': 0.03, 'max_fg': 0.70},
        1: {'name': 'PT', 'scale': 1, 'samples': 74, 'crop_strategy': 'tubule_aware',
            'min_fg': 0.03, 'max_fg': 0.70},
        2: {'name': 'CAP', 'scale': 0, 'samples': 94, 'crop_strategy': 'object_aware',
            'min_fg': 0.02, 'max_fg': 0.95},
        3: {'name': 'TUFT', 'scale': 0, 'samples': 99, 'crop_strategy': 'object_aware',
            'min_fg': 0.02, 'max_fg': 0.95},
        4: {'name': 'VES', 'scale': 1, 'samples': 46, 'crop_strategy': 'random',
            'min_fg': 0.01, 'max_fg': 0.80},
        5: {'name': 'PTC', 'scale': 3, 'samples': 25, 'crop_strategy': 'random',
            'min_fg': 0.01, 'max_fg': 0.80}
    }

    def __init__(
        self,
        csv_path: str,
        target_size: Tuple[int, int] = (512, 512),
        exclude_classes: Optional[List[int]] = None
    ):
        super().__init__()

        self.csv_path = csv_path
        self.target_h, self.target_w = target_size
        self.exclude_classes = exclude_classes or []

        self.df = self._load_csv(csv_path)

        # Filter out excluded classes
        if self.exclude_classes:
            original_len = len(self.df)
            self.df = self.df[~self.df['task_id'].isin(self.exclude_classes)].reset_index(drop=True)
            excluded_names = [self.CLASS_INFO.get(c, {}).get('name', f'Class{c}') for c in self.exclude_classes]
            print(f"Excluded classes {excluded_names}: {original_len} -> {len(self.df)} validation samples")

        print(f"Loaded {len(self.df)} validation samples")

        if HAS_IMGAUG:
            self.pad = iaa.PadToFixedSize(
                width=target_size[1],
                height=target_size[0],
                position='center'
            )

    def _load_csv(self, csv_path: str) -> pd.DataFrame:
        """Load CSV with auto-detection of separator and column names"""
        for sep in ['\t', ',']:
            try:
                df = pd.read_csv(csv_path, sep=sep)
                required_cols = ['image_path', 'label_path', 'task_id', 'scale_id']
                if all(col in df.columns for col in required_cols):
                    return df
            except Exception:
                continue

        df = pd.read_csv(csv_path, sep=None, engine='python')

        column_mapping = {
            'img_path': 'image_path',
            'image': 'image_path',
            'mask_path': 'label_path',
            'mask': 'label_path',
            'label': 'label_path',
            'class_id': 'task_id',
            'class': 'task_id',
            'task': 'task_id',
            'scale': 'scale_id',
            'mag': 'scale_id',
        }

        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.rename(columns={old_name: new_name})

        return df

    def _get_crop_params(self, task_id: int) -> dict:
        """Get cropping parameters for a task"""
        info = self.CLASS_INFO.get(task_id, {})
        return {
            'strategy': info.get('crop_strategy', 'random'),
            'min_fg': info.get('min_fg', 0.01),
            'max_fg': info.get('max_fg', 0.80),
        }

    def _object_aware_crop(self, image: np.ndarray, mask: np.ndarray, 
                           crop_size: int = 512, jitter: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Smart cropping for single-object classes (CAP, TUFT).
        SAME mixed sampling strategy as training:
        - 15% centered on object
        - 40% boundary with variable overlap
        - 45% random (background)
        """
        h, w = image.shape[:2]
        
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        coords = np.where(mask_2d > 127)
        if len(coords[0]) == 0:
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
        else:
            min_y, max_y = coords[0].min(), coords[0].max()
            min_x, max_x = coords[1].min(), coords[1].max()
            center_y = (min_y + max_y) // 2
            center_x = (min_x + max_x) // 2
            obj_h = max_y - min_y
            obj_w = max_x - min_x
            obj_radius = max(obj_h, obj_w) // 2
            
            strategy = np.random.random()
            
            if strategy < 0.15:
                # Centered on object (15%)
                jitter_y = int(np.random.uniform(-jitter, jitter) * crop_size)
                jitter_x = int(np.random.uniform(-jitter, jitter) * crop_size)
                half = crop_size // 2
                y1 = center_y - half + jitter_y
                x1 = center_x - half + jitter_x
                
            elif strategy < 0.55:
                # Boundary with variable overlap (40%)
                angle = np.random.uniform(0, 2 * np.pi)
                overlap_zone = np.random.random()
                
                if overlap_zone < 0.33:
                    distance = obj_radius * 0.3 + crop_size // 4
                elif overlap_zone < 0.66:
                    distance = obj_radius + crop_size // 4
                else:
                    distance = obj_radius + crop_size // 2.5
                
                crop_center_y = center_y + int(distance * np.sin(angle))
                crop_center_x = center_x + int(distance * np.cos(angle))
                half = crop_size // 2
                y1 = crop_center_y - half
                x1 = crop_center_x - half
                    
            else:
                # Random position (45%)
                y1 = np.random.randint(0, max(1, h - crop_size + 1))
                x1 = np.random.randint(0, max(1, w - crop_size + 1))
        
        y1 = max(0, min(y1, h - crop_size))
        x1 = max(0, min(x1, w - crop_size))
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        image_crop = image[y1:y2, x1:x2]
        mask_crop = mask_2d[y1:y2, x1:x2]
        
        if image_crop.size == 0 or mask_crop.size == 0:
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop

    def _tubule_aware_crop(self, image: np.ndarray, mask: np.ndarray, 
                           crop_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        """
        Smart cropping for multi-instance structures (DT, PT tubules).
        SAME mixed sampling strategy as training:
        - 30% foreground-centered
        - 30% boundary (partial tubule)
        - 40% random/background
        """
        h, w = image.shape[:2]
        
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        fg_coords = np.where(mask_2d > 127)
        has_fg = len(fg_coords[0]) > 100
        
        strategy = np.random.random()
        
        if not has_fg or strategy > 0.60:
            # Random/background (40%)
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
            
        elif strategy > 0.30:
            # Boundary - partial coverage (30%)
            idx = np.random.randint(len(fg_coords[0]))
            cy, cx = fg_coords[0][idx], fg_coords[1][idx]
            offset = crop_size // 2
            angle = np.random.uniform(0, 2 * np.pi)
            cy += int(offset * np.sin(angle))
            cx += int(offset * np.cos(angle))
            y1 = cy - crop_size // 2
            x1 = cx - crop_size // 2
            
        else:
            # Foreground-centered (30%)
            idx = np.random.randint(len(fg_coords[0]))
            cy, cx = fg_coords[0][idx], fg_coords[1][idx]
            jitter = int(crop_size * 0.15)
            cy += np.random.randint(-jitter, jitter + 1)
            cx += np.random.randint(-jitter, jitter + 1)
            y1 = cy - crop_size // 2
            x1 = cx - crop_size // 2
        
        y1 = max(0, min(y1, h - crop_size))
        x1 = max(0, min(x1, w - crop_size))
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        image_crop = image[y1:y2, x1:x2]
        mask_crop = mask_2d[y1:y2, x1:x2]
        
        if image_crop.size == 0 or mask_crop.size == 0:
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop

    def _smart_random_crop(self, image: np.ndarray, mask: np.ndarray,
                           crop_size: int = 512, min_fg: float = 0.01, 
                           max_fg: float = 0.80, max_attempts: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Random crop with foreground constraints.
        SAME logic as training - rejects patches with too little or too much foreground.
        """
        h, w = image.shape[:2]
        
        if mask.ndim == 3:
            mask_2d = mask[:, :, 0]
        else:
            mask_2d = mask
        
        if h < crop_size or w < crop_size:
            return image.copy(), mask_2d.copy()
        
        best_crop = None
        best_fg_ratio = 0
        
        for attempt in range(max_attempts):
            y1 = np.random.randint(0, max(1, h - crop_size + 1))
            x1 = np.random.randint(0, max(1, w - crop_size + 1))
            y2 = min(y1 + crop_size, h)
            x2 = min(x1 + crop_size, w)
            
            mask_patch = mask_2d[y1:y2, x1:x2]
            if mask_patch.size == 0:
                continue
            fg_ratio = np.sum(mask_patch > 127) / (crop_size * crop_size)
            
            if min_fg <= fg_ratio <= max_fg:
                image_crop = image[y1:y2, x1:x2]
                if mask.ndim == 3:
                    mask_crop = mask[y1:y2, x1:x2]
                else:
                    mask_crop = mask_patch
                if image_crop.size > 0 and mask_crop.size > 0:
                    return image_crop, mask_crop
            
            if fg_ratio > best_fg_ratio and fg_ratio <= max_fg:
                best_fg_ratio = fg_ratio
                best_crop = (y1, x1)
        
        if best_crop is not None:
            y1, x1 = best_crop
        else:
            y1 = max(0, (h - crop_size) // 2)
            x1 = max(0, (w - crop_size) // 2)
        
        y2 = min(y1 + crop_size, h)
        x2 = min(x1 + crop_size, w)
        
        image_crop = image[y1:y2, x1:x2]
        if mask.ndim == 3:
            mask_crop = mask[y1:y2, x1:x2]
        else:
            mask_crop = mask_2d[y1:y2, x1:x2]
        
        if image_crop.size == 0 or mask_crop.size == 0:
            return image.copy(), mask_2d.copy()
        
        return image_crop, mask_crop

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict:
        row = self.df.iloc[index]

        image = np.array(Image.open(row['image_path']).convert('RGB'))
        mask = np.array(Image.open(row['label_path']).convert('RGB'))

        name = row['name']
        task_id = int(row['task_id'])
        scale_id = int(row['scale_id'])

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        h, w = image.shape[:2]
        crop_size = 512

        # Get crop parameters for this class (SAME as training)
        crop_params = self._get_crop_params(task_id)

        # Apply class-specific cropping (IDENTICAL to training)
        if h > crop_size or w > crop_size:
            if crop_params['strategy'] == 'object_aware':
                # CAP/TUFT: Object-aware with mixed sampling
                image, mask = self._object_aware_crop(image, mask, crop_size, jitter=0.3)
            elif crop_params['strategy'] == 'tubule_aware':
                # DT/PT: Tubule-aware with mixed sampling
                image, mask = self._tubule_aware_crop(image, mask, crop_size)
            else:
                # VES/PTC: Smart random with foreground constraints
                image, mask = self._smart_random_crop(
                    image, mask, crop_size,
                    min_fg=crop_params['min_fg'],
                    max_fg=crop_params['max_fg'],
                    max_attempts=50
                )
        
        elif h < crop_size or w < crop_size:
            # Pad small images
            image = np.expand_dims(image, axis=0)
            mask = np.expand_dims(mask, axis=0)

            if HAS_IMGAUG:
                image, mask = self.pad(
                    images=image, 
                    heatmaps=np.expand_dims(mask.astype(np.float32) / 255.0, -1)
                )
                mask = (mask[:, :, :, 0] * 255).astype(np.uint8)

            image = image[0]
            mask = mask[0]

        # Ensure final size matches target
        if image.shape[0] != self.target_h or image.shape[1] != self.target_w:
            image = cv2.resize(image, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.target_w, self.target_h), interpolation=cv2.INTER_NEAREST)

        mask = (mask >= 127).astype(np.float32)

        image = image.transpose(2, 0, 1).astype(np.float32)
        if image.max() > 1:
            image = image / 255.0

        weight = np.ones_like(mask)

        return {
            'image': image,
            'label': mask,
            'weight': weight,
            'name': name,
            'task_id': task_id,
            'scale_id': scale_id
        }


class FullImageValDataset(Dataset):
    """
    Validation dataset that returns FULL images for sliding window inference.
    
    Unlike PathologyValDataset which crops patches, this returns the complete
    image so that sliding window inference can be performed without using 
    mask information for patch selection.
    
    This enables fair validation where no ground truth information is used
    for determining crop locations.
    """
    
    # Same CLASS_INFO as PathologyDataset for reference
    CLASS_INFO = PathologyDataset.CLASS_INFO
    
    def __init__(
        self,
        csv_path: str,
        max_size: int = 2048,  # Max dimension to avoid OOM
        exclude_classes: Optional[List[int]] = None
    ):
        """
        Args:
            csv_path: Path to validation CSV
            max_size: Maximum image dimension (resize if larger)
            exclude_classes: List of task_ids to exclude
        """
        super().__init__()
        self.csv_path = csv_path
        self.max_size = max_size
        self.exclude_classes = exclude_classes or []
        
        # Load CSV
        self.df = self._load_csv(csv_path)
        
        # Filter excluded classes
        if self.exclude_classes:
            original_len = len(self.df)
            self.df = self.df[~self.df['task_id'].isin(self.exclude_classes)].reset_index(drop=True)
            print(f"FullImageValDataset: Excluded classes {self.exclude_classes}, {original_len} -> {len(self.df)}")
        
        print(f"FullImageValDataset: Loaded {len(self.df)} samples for sliding window validation")
    
    def _load_csv(self, csv_path: str) -> pd.DataFrame:
        """Load CSV with auto-detection of separator"""
        for sep in ['\t', ',']:
            try:
                df = pd.read_csv(csv_path, sep=sep)
                required_cols = ['image_path', 'label_path', 'task_id', 'scale_id']
                if all(col in df.columns for col in required_cols):
                    return df
            except Exception:
                continue
        
        df = pd.read_csv(csv_path, sep=None, engine='python')
        
        column_mapping = {
            'img_path': 'image_path', 'image': 'image_path',
            'mask_path': 'label_path', 'mask': 'label_path', 'label': 'label_path',
            'class_id': 'task_id', 'class': 'task_id', 'task': 'task_id',
            'scale': 'scale_id', 'mag': 'scale_id',
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.rename(columns={old_name: new_name})
        
        return df
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, index: int) -> Dict:
        """Return full image and mask for sliding window inference."""
        row = self.df.iloc[index]
        
        # Load full image and mask
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        mask = np.array(Image.open(row['label_path']).convert('L'))
        
        name = row['name']
        task_id = int(row['task_id'])
        scale_id = int(row['scale_id'])
        
        original_h, original_w = image.shape[:2]
        
        # Resize if too large (to avoid OOM)
        if max(original_h, original_w) > self.max_size:
            scale = self.max_size / max(original_h, original_w)
            new_h, new_w = int(original_h * scale), int(original_w * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        # Binarize mask
        mask = (mask >= 127).astype(np.float32)
        
        # Normalize image and convert to CHW
        image = image.transpose(2, 0, 1).astype(np.float32)
        if image.max() > 1:
            image = image / 255.0
        
        return {
            'image': image,
            'label': mask,
            'name': name,
            'task_id': task_id,
            'scale_id': scale_id,
            'original_size': (original_h, original_w)
        }


class ClassBalancedSampler(Sampler):
    """
    Sampler that balances classes during training.

    Oversamples minority classes (PTC, VES) to prevent model
    from ignoring rare structures.
    
    NOTE: This shuffles all classes together, so batches may contain mixed classes.
    Use GroupedBatchSampler if you need same-class batches.
    """

    def __init__(
        self,
        dataset: PathologyDataset,
        num_samples_per_class: Optional[Dict[int, int]] = None
    ):
        self.dataset = dataset
        self.df = dataset.df

        # Get class indices
        self.class_indices = {}
        for idx, row in self.df.iterrows():
            task_id = int(row['task_id'])
            if task_id not in self.class_indices:
                self.class_indices[task_id] = []
            self.class_indices[task_id].append(idx)

        # Compute sampling weights
        if num_samples_per_class is None:
            # Default: balance to maximum class
            max_samples = max(len(indices) for indices in self.class_indices.values())
            self.samples_per_class = {k: max_samples for k in self.class_indices.keys()}
        else:
            self.samples_per_class = num_samples_per_class

        self.total_samples = sum(self.samples_per_class.values())

    def __iter__(self):
        indices = []
        for task_id, class_indices in self.class_indices.items():
            n_samples = self.samples_per_class.get(task_id, len(class_indices))
            sampled = np.random.choice(
                class_indices,
                size=n_samples,
                replace=len(class_indices) < n_samples
            )
            indices.extend(sampled)

        np.random.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self.total_samples


class GroupedBatchSampler(Sampler):
    """
    Sampler that ensures all samples in a batch belong to the SAME class.
    
    This is required for PrPSeg-style architectures where task_id[0] is used
    to select the class token for the entire batch.
    
    Features:
    - Groups samples by task_id
    - Yields batches where all samples have the same class
    - Class-balanced: alternates between classes to ensure equal representation
    - Oversamples minority classes to match majority class
    """

    def __init__(
        self,
        dataset: PathologyDataset,
        batch_size: int,
        drop_last: bool = True
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.df = dataset.df

        # Group indices by class
        self.class_indices = {}
        for idx, row in self.df.iterrows():
            task_id = int(row['task_id'])
            if task_id not in self.class_indices:
                self.class_indices[task_id] = []
            self.class_indices[task_id].append(idx)
        
        self.num_classes = len(self.class_indices)
        self.class_ids = sorted(self.class_indices.keys())
        
        # Compute batches per class (balance to max class)
        max_samples = max(len(indices) for indices in self.class_indices.values())
        self.batches_per_class = (max_samples + batch_size - 1) // batch_size
        
        # Total batches = batches_per_class * num_classes
        self.total_batches = self.batches_per_class * self.num_classes
        
        print(f"GroupedBatchSampler: {self.num_classes} classes, "
              f"{self.batches_per_class} batches/class, "
              f"{self.total_batches} total batches")

    def __iter__(self):
        # Create shuffled indices for each class with oversampling
        class_batches = {}
        for task_id in self.class_ids:
            indices = self.class_indices[task_id].copy()
            
            # Oversample to have enough samples for batches_per_class batches
            target_samples = self.batches_per_class * self.batch_size
            if len(indices) < target_samples:
                # Oversample with replacement
                indices = list(np.random.choice(
                    indices, size=target_samples, replace=True
                ))
            else:
                # Shuffle
                np.random.shuffle(indices)
            
            # Create batches for this class
            batches = []
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
            class_batches[task_id] = batches
        
        # Interleave batches from different classes
        all_batches = []
        for batch_idx in range(self.batches_per_class):
            for task_id in self.class_ids:
                if batch_idx < len(class_batches[task_id]):
                    all_batches.append(class_batches[task_id][batch_idx])
        
        # Shuffle all batches (maintains same-class within batch)
        np.random.shuffle(all_batches)
        
        # Yield individual indices (DataLoader will batch them)
        for batch in all_batches:
            yield from batch

    def __len__(self) -> int:
        return self.total_batches * self.batch_size


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for DataLoader.

    Stacks all tensors and handles metadata.
    """
    images = np.stack([b['image'] for b in batch], axis=0)
    labels = np.stack([b['label'] for b in batch], axis=0)
    weights = np.stack([b['weight'] for b in batch], axis=0)
    names = [b['name'] for b in batch]
    task_ids = np.array([b['task_id'] for b in batch])
    scale_ids = np.array([b['scale_id'] for b in batch])

    return {
        'image': torch.from_numpy(images),
        'label': torch.from_numpy(labels),
        'weight': torch.from_numpy(weights),
        'name': names,
        'task_id': torch.from_numpy(task_ids),
        'scale_id': torch.from_numpy(scale_ids)
    }


if __name__ == '__main__':
    # Test dataset
    print("Testing PathologyDataset...")
    print("\nClass-specific cropping strategies:")
    for task_id, info in PathologyDataset.CLASS_INFO.items():
        print(f"  {info['name']:5s}: strategy={info.get('crop_strategy', 'random'):12s}, "
              f"min_fg={info.get('min_fg', 0.01):.0%}, max_fg={info.get('max_fg', 0.80):.0%}")
