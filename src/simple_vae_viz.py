#!/usr/bin/env python3
"""
Simple VAE Architecture Visualization
====================================
A simplified version that should work without system library issues.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

def create_simple_vae_diagram():
    """Create a simple but effective VAE architecture diagram."""
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(15, 8), dpi=300)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Colors
    colors = {
        'input': '#3498db',
        'encoder': '#e74c3c',
        'latent': '#9b59b6',
        'decoder': '#2ecc71',
        'output': '#f39c12',
        'loss': '#34495e'
    }
    
    # Title
    ax.text(7.5, 7.5, 'Variational Autoencoder (VAE) for MNIST', 
            fontsize=18, fontweight='bold', ha='center')
    
    # Input
    input_box = FancyBboxPatch((0.5, 5), 1.5, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.25, 5.75, 'Input\nMNIST\n28×28', ha='center', va='center', 
            fontsize=10, fontweight='bold', color='white')
    
    # Encoder layers
    encoder_positions = [(2.5, 5.25), (3.8, 5.25), (5.1, 5.25)]
    encoder_labels = ['Conv\n32×14×14', 'Conv\n64×7×7', 'Dense\n256']
    
    for i, (pos, label) in enumerate(zip(encoder_positions, encoder_labels)):
        box = FancyBboxPatch(pos, 1, 1, boxstyle="round,pad=0.05",
                            facecolor=colors['encoder'], edgecolor='black', 
                            linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(pos[0] + 0.5, pos[1] + 0.5, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')
    
    # Latent space
    mu_box = FancyBboxPatch((6.5, 6), 1.5, 0.6, boxstyle="round,pad=0.05",
                           facecolor=colors['latent'], edgecolor='black', 
                           linewidth=2, alpha=0.8)
    ax.add_patch(mu_box)
    ax.text(7.25, 6.3, 'μ (mean)', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    logvar_box = FancyBboxPatch((6.5, 5.2), 1.5, 0.6, boxstyle="round,pad=0.05",
                               facecolor=colors['latent'], edgecolor='black', 
                               linewidth=2, alpha=0.8)
    ax.add_patch(logvar_box)
    ax.text(7.25, 5.5, 'log σ²', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    # Reparameterization
    reparam_box = FancyBboxPatch((6.5, 4.2), 1.5, 0.8, boxstyle="round,pad=0.05",
                                facecolor=colors['latent'], edgecolor='red', 
                                linewidth=2, alpha=0.9)
    ax.add_patch(reparam_box)
    ax.text(7.25, 4.6, 'z = μ + σ⊙ε\nε ~ N(0,I)', ha='center', va='center',
            fontsize=9, fontweight='bold', color='white')
    
    # Decoder layers
    decoder_positions = [(8.5, 5.25), (9.8, 5.25), (11.1, 5.25)]
    decoder_labels = ['Dense\n256', 'ConvT\n7×7×64', 'ConvT\n28×28×1']
    
    for pos, label in zip(decoder_positions, decoder_labels):
        box = FancyBboxPatch(pos, 1, 1, boxstyle="round,pad=0.05",
                            facecolor=colors['decoder'], edgecolor='black', 
                            linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(pos[0] + 0.5, pos[1] + 0.5, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')
    
    # Output
    output_box = FancyBboxPatch((13, 5), 1.5, 1.5, boxstyle="round,pad=0.1",
                               facecolor=colors['output'], edgecolor='black', 
                               linewidth=2, alpha=0.8)
    ax.add_patch(output_box)
    ax.text(13.75, 5.75, 'Output\nReconst.\n28×28', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2, color='black')
    
    # Main flow arrows
    positions_x = [2.1, 3.4, 4.7, 6.1, 8.4, 9.7, 11.0, 12.6]
    for i in range(len(positions_x)-1):
        if i == 3:  # Skip the latent space connection
            continue
        ax.annotate('', xy=(positions_x[i+1], 5.75), xytext=(positions_x[i], 5.75), 
                    arrowprops=arrow_props)
    
    # Latent space arrows
    ax.annotate('', xy=(6.4, 6.3), xytext=(6.2, 5.75), arrowprops=arrow_props)
    ax.annotate('', xy=(6.4, 5.5), xytext=(6.2, 5.75), arrowprops=arrow_props)
    ax.annotate('', xy=(8.4, 5.75), xytext=(8.1, 4.6), arrowprops=arrow_props)
    
    # Loss components
    loss_box1 = FancyBboxPatch((2, 2.5), 3.5, 0.8, boxstyle="round,pad=0.05",
                              facecolor=colors['loss'], edgecolor='black', 
                              linewidth=1, alpha=0.8)
    ax.add_patch(loss_box1)
    ax.text(3.75, 2.9, 'Reconstruction Loss\n-E[log p(x|z)]', 
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    loss_box2 = FancyBboxPatch((9.5, 2.5), 3.5, 0.8, boxstyle="round,pad=0.05",
                              facecolor=colors['loss'], edgecolor='black', 
                              linewidth=1, alpha=0.8)
    ax.add_patch(loss_box2)
    ax.text(11.25, 2.9, 'KL Divergence\nDKL(q(z|x)||p(z))', 
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Total loss
    total_loss_box = FancyBboxPatch((6, 1.2), 3, 0.8, boxstyle="round,pad=0.05",
                                   facecolor=colors['loss'], edgecolor='red', 
                                   linewidth=2, alpha=0.9)
    ax.add_patch(total_loss_box)
    ax.text(7.5, 1.6, 'Total Loss = Recon + β·KL', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Labels
    ax.text(3.5, 7, 'ENCODER', fontsize=12, fontweight='bold', 
            ha='center', color=colors['encoder'])
    ax.text(7.25, 7, 'LATENT SPACE', fontsize=12, fontweight='bold', 
            ha='center', color=colors['latent'])
    ax.text(10, 7, 'DECODER', fontsize=12, fontweight='bold', 
            ha='center', color=colors['decoder'])
    
    # Mathematical notation
    ax.text(7.25, 3.5, 'z ~ q(z|x) = N(μ(x), σ²(x))', 
            ha='center', va='center', fontsize=11, style='italic', 
            color=colors['latent'], fontweight='bold')
    
    ax.text(7.5, 0.5, 'Generation: p(x|z) ← z → Inference: q(z|x)', 
            ha='center', va='center', fontsize=10, style='italic', fontweight='bold')
    
    plt.tight_layout()
    return fig

def main():
    print("Generating VAE Architecture Visualization...")
    
    try:
        # Create the diagram
        fig = create_simple_vae_diagram()
        
        # Save in multiple formats
        fig.savefig('/home/beto/Documents/ResearchTalk/RRVAEs/vae_architecture.png', 
                    dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig('/home/beto/Documents/ResearchTalk/RRVAEs/vae_architecture.svg', 
                    format='svg', bbox_inches='tight', facecolor='white')
        
        print("✓ VAE architecture diagram saved as PNG and SVG")
        print("\nFiles generated:")
        print("- vae_architecture.png: High-resolution diagram for presentations")
        print("- vae_architecture.svg: Vector format for scaling and editing")
        
        plt.close(fig)
        
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\nVisualization completed successfully!")
    else:
        print("\nVisualization failed. Please check the error messages above.")