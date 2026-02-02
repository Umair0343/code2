"""
Generate visual architecture diagram for Text-Image Segmentation model.
Creates a high-quality PNG/PDF diagram showing all model components.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import numpy as np

# Set up the figure
fig, ax = plt.subplots(1, 1, figsize=(20, 14))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.set_aspect('equal')
ax.axis('off')

# Color scheme
colors = {
    'input': '#E8F5E9',      # Light green
    'text_enc': '#E3F2FD',   # Light blue
    'img_enc': '#FFF3E0',    # Light orange
    'fusion': '#F3E5F5',     # Light purple
    'decoder': '#FFEBEE',    # Light red
    'output': '#E0F7FA',     # Light cyan
    'arrow': '#455A64',      # Dark gray
    'border': '#263238',     # Very dark gray
    'skip': '#78909C',       # Gray for skip connections
}

def draw_box(ax, x, y, w, h, text, color, fontsize=9, bold=False):
    """Draw a rounded rectangle with text."""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.03,rounding_size=0.2",
                         facecolor=color, edgecolor=colors['border'],
                         linewidth=1.5)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight=weight, wrap=True)
    return box

def draw_arrow(ax, start, end, color=None, style='->', curved=False):
    """Draw an arrow between two points."""
    if color is None:
        color = colors['arrow']
    if curved:
        arrow = FancyArrowPatch(start, end, 
                               connectionstyle="arc3,rad=0.2",
                               arrowstyle=style,
                               color=color, linewidth=1.5,
                               mutation_scale=15)
    else:
        arrow = FancyArrowPatch(start, end, 
                               arrowstyle=style,
                               color=color, linewidth=1.5,
                               mutation_scale=15)
    ax.add_patch(arrow)

# Title
ax.text(10, 13.5, 'Text-Image UNet Architecture', ha='center', va='center',
        fontsize=18, fontweight='bold')
ax.text(10, 13, 'Vision-Language Model for Kidney Pathology Segmentation', 
        ha='center', va='center', fontsize=11, style='italic', color='gray')

# =============================================
# INPUT SECTION (Left side)
# =============================================
ax.text(1.5, 11.5, 'INPUTS', ha='center', fontsize=11, fontweight='bold')

# Input boxes
draw_box(ax, 0.5, 10.2, 2, 0.8, 'Image\n[B, 3, 512, 512]', colors['input'], fontsize=8)
draw_box(ax, 0.5, 9.2, 2, 0.8, 'Task ID\n[B]', colors['input'], fontsize=8)
draw_box(ax, 0.5, 8.2, 2, 0.8, 'Scale ID\n[B]', colors['input'], fontsize=8)
draw_box(ax, 0.5, 7.2, 2, 0.8, 'Stain Type\n(HE/PAS/SIL/TRI)', colors['input'], fontsize=8)
draw_box(ax, 0.5, 6.2, 2, 0.8, 'Caption\n(optional text)', colors['input'], fontsize=8)

# =============================================
# TEXT ENCODER (Upper branch)
# =============================================
ax.text(5.5, 11.5, 'TEXT ENCODER', ha='center', fontsize=11, fontweight='bold')

# CLIP model
draw_box(ax, 4, 10.2, 3, 0.8, 'CLIP ViT-B/32\nPre-trained', colors['text_enc'], fontsize=8)

# Projection
draw_box(ax, 4, 9, 3, 0.8, 'Projection Layer\n512 → 768', colors['text_enc'], fontsize=8)

# Text embedding output
draw_box(ax, 4, 7.8, 3, 0.8, 'Text Embedding\n[B, 768]', colors['text_enc'], fontsize=8, bold=True)

# Arrows in text encoder
draw_arrow(ax, (2.5, 9.6), (4, 9.6))  # Task ID to CLIP
draw_arrow(ax, (2.5, 8.6), (4, 9.2))  # Scale ID to CLIP
draw_arrow(ax, (2.5, 7.6), (4, 8.8))  # Stain to CLIP
draw_arrow(ax, (2.5, 6.6), (4, 8.5))  # Caption to CLIP
draw_arrow(ax, (5.5, 10.2), (5.5, 9.8))  # CLIP to Projection
draw_arrow(ax, (5.5, 9), (5.5, 8.6))    # Projection to Embedding

# =============================================
# IMAGE ENCODER (Lower branch)
# =============================================
ax.text(5.5, 5.5, 'IMAGE ENCODER (UNet2D)', ha='center', fontsize=11, fontweight='bold')

# Encoder layers
enc_y_positions = [4.5, 3.6, 2.7, 1.8, 0.9]
enc_labels = [
    'Layer 0: 32ch\n512×512',
    'Layer 1: 64ch\n256×256', 
    'Layer 2: 128ch\n128×128',
    'Layer 3: 256ch\n64×64',
    'Bottleneck: 256ch\n32×32'
]

for i, (y, label) in enumerate(zip(enc_y_positions, enc_labels)):
    draw_box(ax, 4, y, 3, 0.7, label, colors['img_enc'], fontsize=7)

# Arrow from Image input to encoder
draw_arrow(ax, (2.5, 10.6), (4, 4.9))

# Token injection arrows (from text embedding to encoder layers)
for y in enc_y_positions:
    draw_arrow(ax, (5.5, 7.8), (5.5, y + 0.7), color='#1976D2', style='->')

# Token injection label
ax.text(6.2, 6.5, 'Token\nInjection', fontsize=7, color='#1976D2', 
        ha='left', va='center', style='italic')

# Vertical arrows between encoder layers
for i in range(len(enc_y_positions) - 1):
    draw_arrow(ax, (5.5, enc_y_positions[i]), (5.5, enc_y_positions[i+1] + 0.7))

# =============================================
# FUSION MODULE (Center)
# =============================================
ax.text(10, 5.5, 'FUSION', ha='center', fontsize=11, fontweight='bold')

draw_box(ax, 8.5, 4, 3, 1.2, 'Cross-Attention\nFusion\n[B, 256, H, W]', 
         colors['fusion'], fontsize=8, bold=True)

# Other fusion options
draw_box(ax, 8.5, 2.6, 1.4, 0.6, 'FiLM', colors['fusion'], fontsize=7)
draw_box(ax, 10.1, 2.6, 1.4, 0.6, 'Cosine', colors['fusion'], fontsize=7)
ax.text(10, 2.2, '(Alternative fusion strategies)', fontsize=6, 
        ha='center', style='italic', color='gray')

# Arrows to fusion
draw_arrow(ax, (7, 1.25), (8.5, 4.5))  # Bottleneck to fusion
draw_arrow(ax, (7, 8.2), (8.5, 4.8))   # Text embedding to fusion

# =============================================
# DECODER (Right side)
# =============================================
ax.text(14.5, 5.5, 'DECODER', ha='center', fontsize=11, fontweight='bold')

dec_y_positions = [4.5, 3.6, 2.7, 1.8]
dec_labels = [
    'Decoder 3\n256ch, 64×64',
    'Decoder 2\n128ch, 128×128',
    'Decoder 1\n64ch, 256×256',
    'Decoder 0\n32ch, 512×512'
]

for i, (y, label) in enumerate(zip(dec_y_positions, dec_labels)):
    draw_box(ax, 13, y, 3, 0.7, label, colors['decoder'], fontsize=7)

# Arrow from fusion to decoder
draw_arrow(ax, (11.5, 4.6), (13, 4.85))

# Vertical arrows between decoder layers
for i in range(len(dec_y_positions) - 1):
    draw_arrow(ax, (14.5, dec_y_positions[i]), (14.5, dec_y_positions[i+1] + 0.7))

# Skip connections (dashed lines from encoder to decoder)
skip_pairs = [
    (enc_y_positions[3], dec_y_positions[0]),  # Layer 3 to Decoder 3
    (enc_y_positions[2], dec_y_positions[1]),  # Layer 2 to Decoder 2
    (enc_y_positions[1], dec_y_positions[2]),  # Layer 1 to Decoder 1
    (enc_y_positions[0], dec_y_positions[3]),  # Layer 0 to Decoder 0
]

for enc_y, dec_y in skip_pairs:
    arrow = FancyArrowPatch((7, enc_y + 0.35), (13, dec_y + 0.35),
                           arrowstyle='->',
                           connectionstyle="arc3,rad=0.15",
                           color=colors['skip'], 
                           linewidth=1, linestyle='--',
                           mutation_scale=10)
    ax.add_patch(arrow)

ax.text(10, 5, 'Skip Connections', fontsize=7, color=colors['skip'],
        ha='center', style='italic')

# =============================================
# DYNAMIC HEAD (Right side)
# =============================================
ax.text(18.5, 5.5, 'DYNAMIC HEAD', ha='center', fontsize=11, fontweight='bold')

draw_box(ax, 17, 4.2, 3, 0.8, 'Controller MLP\nWeight Generation', colors['output'], fontsize=8)
draw_box(ax, 17, 3.2, 3, 0.8, 'Dynamic Conv\n3 Layers', colors['output'], fontsize=8)
draw_box(ax, 17, 2.0, 3, 0.8, 'Segmentation\n[B, 2, 512, 512]', colors['output'], fontsize=8, bold=True)

# Arrows in dynamic head
draw_arrow(ax, (16, 2.15), (17, 4.6))  # Decoder to Controller
draw_arrow(ax, (11.5, 4.2), (17, 4.4), curved=True)  # Conditioning from fusion
draw_arrow(ax, (18.5, 4.2), (18.5, 4))  # Controller to Dynamic Conv
draw_arrow(ax, (18.5, 3.2), (18.5, 2.8))  # Dynamic Conv to Output

# =============================================
# LEGEND
# =============================================
legend_y = 0.3
legend_items = [
    (colors['input'], 'Input'),
    (colors['text_enc'], 'Text Encoder'),
    (colors['img_enc'], 'Image Encoder'),
    (colors['fusion'], 'Fusion'),
    (colors['decoder'], 'Decoder'),
    (colors['output'], 'Dynamic Head/Output'),
]

ax.text(0.5, legend_y + 0.4, 'Legend:', fontsize=9, fontweight='bold')
for i, (color, label) in enumerate(legend_items):
    x = 1.5 + i * 2.5
    box = FancyBboxPatch((x, legend_y), 0.4, 0.3,
                         boxstyle="round,pad=0.02",
                         facecolor=color, edgecolor=colors['border'],
                         linewidth=1)
    ax.add_patch(box)
    ax.text(x + 0.55, legend_y + 0.15, label, fontsize=7, va='center')

# =============================================
# PATCHING STRATEGIES BOX
# =============================================
patch_box = FancyBboxPatch((0.3, -0.8), 19.4, 1,
                           boxstyle="round,pad=0.05",
                           facecolor='#FAFAFA', edgecolor='#BDBDBD',
                           linewidth=1)
ax.add_patch(patch_box)

ax.text(10, -0.15, 'Class-Specific Patching Strategies', ha='center', 
        fontsize=10, fontweight='bold')
ax.text(10, -0.5, 
        'DT/PT: tubule_aware (45% FG, 25% boundary, 30% BG)  |  '
        'CAP/TUFT: object_aware (15% centered, 40% boundary, 45% random)  |  '
        'VES/PTC: smart_random (1-80% FG)',
        ha='center', fontsize=8, color='#424242')

plt.tight_layout()
plt.savefig('text_image_seg/architecture_diagram.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('text_image_seg/architecture_diagram.pdf', bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Saved: text_image_seg/architecture_diagram.png")
print("Saved: text_image_seg/architecture_diagram.pdf")
plt.show()
