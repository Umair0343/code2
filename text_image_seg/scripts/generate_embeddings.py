"""
Generate CLIP embeddings from text captions for kidney tissue segmentation.

Usage:
    python generate_embeddings.py

This script:
1. Reads text captions from class_captions.txt
2. Encodes each caption using CLIP ViT-B/32
3. Saves embeddings to text_embeddings.pt
"""

import torch
import os
import sys

def load_captions(captions_file: str) -> dict:
    """Load captions from text file.
    
    Returns:
        Dict mapping 'task_id|stain' -> caption string
    """
    captions = {}
    with open(captions_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            parts = line.split('|')
            if len(parts) >= 3:
                task_id = parts[0]
                stain = parts[1]
                caption = '|'.join(parts[2:])  # Handle captions with | in them
                key = f"{task_id}|{stain}"
                captions[key] = caption
    
    return captions


def generate_clip_embeddings(captions: dict, device: str = 'cuda') -> dict:
    """Generate CLIP embeddings for all captions.
    
    Args:
        captions: Dict mapping 'task_id|stain' -> caption
        device: Device to run CLIP on
        
    Returns:
        Dict mapping 'task_id|stain' -> embedding tensor
    """
    try:
        import clip
    except ImportError:
        print("CLIP not installed. Installing...")
        os.system("pip install git+https://github.com/openai/CLIP.git")
        import clip
    
    # Load CLIP model
    print(f"Loading CLIP ViT-B/32 on {device}...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    
    embeddings = {}
    
    print(f"Generating embeddings for {len(captions)} captions...")
    with torch.no_grad():
        for key, caption in captions.items():
            # Tokenize and encode
            tokens = clip.tokenize([caption], truncate=True).to(device)
            text_features = model.encode_text(tokens)
            
            # Normalize embedding
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Store as CPU tensor
            embeddings[key] = text_features.cpu().squeeze(0)
            print(f"  {key}: {caption[:60]}...")
    
    return embeddings


def main():
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data')
    
    captions_file = os.path.join(data_dir, 'class_captions.txt')
    output_file = os.path.join(data_dir, 'text_embeddings.pt')
    
    # Check if captions file exists
    if not os.path.exists(captions_file):
        print(f"Error: Captions file not found: {captions_file}")
        sys.exit(1)
    
    # Load captions
    print(f"Loading captions from {captions_file}...")
    captions = load_captions(captions_file)
    print(f"Loaded {len(captions)} captions")
    
    # Print loaded captions
    for key, caption in sorted(captions.items()):
        print(f"  {key}: {caption[:80]}...")
    
    # Select device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("Warning: CUDA not available, using CPU (slower)")
    
    # Generate embeddings
    embeddings = generate_clip_embeddings(captions, device=device)
    
    # Save embeddings
    print(f"\nSaving embeddings to {output_file}...")
    torch.save({
        'embeddings': embeddings,
        'captions': captions,
        'model': 'ViT-B/32',
        'embed_dim': 512
    }, output_file)
    
    # Verify
    print(f"\nVerification:")
    print(f"  Total embeddings: {len(embeddings)}")
    sample_key = list(embeddings.keys())[0]
    print(f"  Sample embedding shape: {embeddings[sample_key].shape}")
    print(f"  Sample embedding norm: {embeddings[sample_key].norm().item():.4f}")
    
    print(f"\nDone! Embeddings saved to {output_file}")


if __name__ == '__main__':
    main()
