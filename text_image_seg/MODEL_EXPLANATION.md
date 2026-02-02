# Text-Image Segmentation Model Architecture

A CLIP-guided UNet for multi-class kidney pathology segmentation.

---

## Architecture Overview

```
Input Image [B, 3, 256, 256]  +  Task ID  +  Scale ID  +  Stain
                ↓                     ↓           ↓          ↓
         UNet2D Encoder      Text Embedding Lookup (Learnable)
                ↓                              ↓
         Feature Maps    ←── Token Injection ←── 768-dim Embedding
                ↓
         UNet2D Decoder
                ↓
         Dynamic Head (conditioned by text+scale tokens)
                ↓
         Binary Segmentation [B, 1, 256, 256]
```

---

## Token Creation (Learnable Embeddings)

Each class gets a unique embedding by combining **class tokens** and **stain tokens**:

```python
# Learnable embeddings (TextEmbeddingLookup)
class_embeddings = nn.Embedding(6, 384)   # 6 classes × 384 dims
stain_embeddings = nn.Embedding(4, 384)   # 4 stains × 384 dims

# For task_id=0 (DT), stain="PAS":
class_emb = class_embeddings(0)           # [384]
stain_emb = stain_embeddings(1)           # [384] (PAS=index 1)
combined = concat(class_emb, stain_emb)   # [768]
text_embedding = fusion_layer(combined)   # [768]
```

| Task ID | Class | Description |
|---------|-------|-------------|
| 0 | DT | Distal Tubule |
| 1 | PT | Proximal Tubule |
| 2 | CAP | Bowman's Capsule |
| 3 | TUFT | Glomerular Tuft |
| 4 | VES | Arteries/Vessels |
| 5 | PTC | Peritubular Capillaries |

---

## Token Injection

The 768-dim embedding is split and added to encoder layers:

| Layer | Channels | Token Dims | Purpose |
|-------|----------|------------|---------|
| Layer 0 | 32 | [0:32] | Early class bias |
| Layer 1 | 32 | [32:64] | Low-level features |
| Layer 2 | 64 | [64:128] | Mid-level features |
| Layer 3 | 128 | [128:256] | High-level features |
| Layer 4 | 256 | [256:512] | Semantic features |
| Head | 256 | [512:768] | Dynamic head conditioning |

```python
# At each encoder layer:
x = layer(x + text_token + scale_token)  # Token broadcasts spatially [B,C,1,1] → [B,C,H,W]
```

---

## Dynamic Head

The final token conditions a 3-layer dynamic convolution head:

```
Conditioning = GAP(encoder_output) + text_token[5] + scale_token[5]
                              ↓
                      Controller (256 → 162)
                              ↓
                   Dynamic Conv Weights/Biases
                              ↓
              3-layer Dynamic Conv → Binary Output
```

---

## Current Training Setup (Kaggle)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Image Size | 256×256 | Resized from original |
| Batch Size | 4 | Limited by T4 GPU |
| Optimizer | AdamW | lr=1e-4, wd=5e-4 |
| Loss | BCE + Dice | 50/50 weighted |
| Augmentation | Flip, Rotate, Color, Noise | No imgaug |

---

## Performance Analysis

### Current Results (Epoch 11-15)
```
E11: Dice=0.52 | DT=0.58, PT=0.53, CAP=0.50, TUFT=0.47
E13: Dice=0.50 | DT=0.55, PT=0.51, CAP=0.49, TUFT=0.45
E15: Dice=0.49 | DT=0.56, PT=0.50, CAP=0.48, TUFT=0.43
```

### Issues Identified

1. **Small Image Size (256×256)**
   - Original images are 3000×3000, resized to 256×256 loses detail
   - Fine structures (tubules, capillaries) become blurry
   - **Solution**: Use 512×512 or patch-based approach

2. **Simple Augmentations**
   - Only flips, rotations, color jitter
   - Missing elastic deformations, blur, scaling
   - **Solution**: Add albumentations pipeline

3. **No Class Balancing**
   - CAP/TUFT have smaller regions than DT/PT
   - Small structures get less gradient signal
   - **Solution**: Weighted sampling or focal loss

4. **Model Learning Text Tokens?**
   - Embeddings need to learn class-specific representations
   - May need more epochs or pre-training
   - **Solution**: Verify token gradients are flowing

5. **Overfitting Signs**
   - Train Dice > Val Dice (especially E13+)
   - Validation loss increasing
   - **Solution**: More regularization, dropout

---

## Recommended Improvements

### Priority 1: Image Resolution
```python
# Use 512×512 with gradient checkpointing
img_size = 512
model = create_model(model_type="lite", gradient_checkpointing=True)
```

### Priority 2: Better Augmentations
```python
# Add elastic, blur, scale transforms
import albumentations as A
transform = A.Compose([
    A.ElasticTransform(p=0.3),
    A.GaussianBlur(p=0.2),
    A.RandomScale(scale_limit=0.2, p=0.3),
    A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
])
```

### Priority 3: Class Balancing
```python
# Weighted loss per class
class_weights = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.5}  # Boost CAP/TUFT
```

### Priority 4: Learning Rate Schedule
```python
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
```

---

## File Structure

```
text_image_seg/
├── models/
│   ├── text_image_unet.py    # Main model (TextImageUNetLite)
│   ├── image_encoder.py      # UNet2D encoder with token injection
│   ├── text_encoder.py       # CLIP/Learnable embeddings
│   └── fusion.py             # Cross-attention fusion
├── datasets/
│   └── dataset.py            # TextImageDataset with augmentations
├── losses.py                 # BCE + Dice combined loss
└── data/
    └── captions.txt          # Class+stain descriptions
```

---

## Next Steps

1. **Increase resolution** to 512×512 (requires gradient checkpointing or smaller batch)
2. **Add albumentations** for elastic/blur transforms
3. **Train for more epochs** (current: 15, target: 50+)
4. **Monitor token gradients** to ensure embeddings are learning
5. **Try focal loss** to focus on hard examples (CAP/TUFT boundaries)
