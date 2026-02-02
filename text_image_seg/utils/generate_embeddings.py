"""
Utility script to generate and save CLIP text embeddings from captions.

Usage:
    python generate_embeddings.py --captions_path data/captions.txt --output_path data/text_embeddings.pt
"""

import argparse
import torch
import os
import sys
from typing import Dict, List, Tuple


def load_captions(captions_path: str) -> Dict[str, str]:
    """
    Load captions from text file.

    Args:
        captions_path: Path to captions.txt

    Returns:
        Dictionary mapping "task_id|stain" to caption text
    """
    captions = {}

    with open(captions_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            parts = line.split('|')
            if len(parts) >= 5:
                task_id = parts[0]
                stain = parts[1]
                caption = parts[4]
                key = f"{task_id}|{stain}"
                captions[key] = caption

    print(f"Loaded {len(captions)} captions")
    return captions


def generate_clip_embeddings(
    captions: Dict[str, str],
    model_name: str = "ViT-B/32",
    device: str = "cuda"
) -> Dict[str, torch.Tensor]:
    """
    Generate CLIP text embeddings for all captions.

    Args:
        captions: Dictionary of captions
        model_name: CLIP model variant
        device: Device to use

    Returns:
        Dictionary mapping keys to embedding tensors
    """
    try:
        import clip
    except ImportError:
        print("CLIP not installed. Install with:")
        print("  pip install git+https://github.com/openai/CLIP.git")
        sys.exit(1)

    # Load CLIP model
    print(f"Loading CLIP model: {model_name}")
    model, preprocess = clip.load(model_name, device=device)

    embeddings = {}

    print("Generating embeddings...")
    for key, caption in captions.items():
        # Tokenize
        tokens = clip.tokenize([caption], truncate=True).to(device)

        # Generate embedding
        with torch.no_grad():
            embedding = model.encode_text(tokens)
            embedding = embedding.float().cpu()

        embeddings[key] = embedding.squeeze(0)
        print(f"  {key}: {caption[:50]}...")

    return embeddings


def save_embeddings(
    embeddings: Dict[str, torch.Tensor],
    output_path: str
):
    """
    Save embeddings to file.

    Args:
        embeddings: Dictionary of embeddings
        output_path: Path to save file
    """
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save
    data = {
        'embeddings': embeddings,
        'model': 'ViT-B/32',
        'dim': 512
    }
    torch.save(data, output_path)
    print(f"Saved embeddings to {output_path}")


def verify_embeddings(embeddings_path: str):
    """
    Verify saved embeddings.

    Args:
        embeddings_path: Path to saved embeddings
    """
    data = torch.load(embeddings_path)
    embeddings = data['embeddings']

    print(f"\nVerification:")
    print(f"  Total embeddings: {len(embeddings)}")
    print(f"  Model: {data.get('model', 'unknown')}")
    print(f"  Dimension: {data.get('dim', 'unknown')}")

    print("\n  Keys:")
    for key in sorted(embeddings.keys()):
        emb = embeddings[key]
        print(f"    {key}: shape={emb.shape}, norm={emb.norm().item():.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate CLIP text embeddings from captions"
    )
    parser.add_argument(
        "--captions_path",
        type=str,
        default="data/captions.txt",
        help="Path to captions.txt file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="data/text_embeddings.pt",
        help="Path to save embeddings"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/32",
        choices=["ViT-B/32", "ViT-B/16", "ViT-L/14"],
        help="CLIP model variant"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Only verify existing embeddings"
    )

    args = parser.parse_args()

    if args.verify_only:
        verify_embeddings(args.output_path)
        return

    # Load captions
    captions = load_captions(args.captions_path)

    # Generate embeddings
    embeddings = generate_clip_embeddings(
        captions,
        model_name=args.model,
        device=args.device
    )

    # Save embeddings
    save_embeddings(embeddings, args.output_path)

    # Verify
    verify_embeddings(args.output_path)


if __name__ == "__main__":
    main()
