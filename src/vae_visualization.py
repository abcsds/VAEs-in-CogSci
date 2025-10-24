#!/usr/bin/env python3
"""
Variational Autoencoder (VAE) Architecture Visualization for MNIST
==================================================================

This script creates a comprehensive diagram of a VAE architecture specifically
designed for the MNIST digit recognition task. It generates both PNG and SVG
formats suitable for research presentations.

The visualization shows:
- Input MNIST digit (28x28)
- Encoder network with convolutional layers
- Latent space with mean and log-variance
- Reparameterization trick
- Decoder network
- Reconstructed output
- Loss components (reconstruction + KL divergence)

Author: Research Talk - RRVAEs
Date: October 2025
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Circle
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# Set style for professional presentation
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def create_vae_architecture_diagram():
    """
    Create a comprehensive VAE architecture diagram for MNIST.
    """
    # Create figure with high DPI for crisp presentation graphics
    fig, ax = plt.subplots(1, 1, figsize=(16, 10), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Color scheme
    colors = {
        'input': '#3498db',      # Blue
        'encoder': '#e74c3c',    # Red
        'latent': '#9b59b6',     # Purple
        'decoder': '#2ecc71',    # Green
        'output': '#f39c12',     # Orange
        'loss': '#34495e',       # Dark gray
        'text': '#2c3e50'        # Darker gray
    }
    
    # Title
    ax.text(8, 9.5, 'Variational Autoencoder Architecture for MNIST', 
            fontsize=20, fontweight='bold', ha='center', color=colors['text'])
    ax.text(8, 9.1, 'Encoder-Decoder with Latent Variable Model', 
            fontsize=14, ha='center', color=colors['text'], style='italic')
    
    # Input MNIST digit
    input_box = FancyBboxPatch((0.5, 7), 1.5, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(input_box)
    ax.text(1.25, 7.75, 'MNIST\nDigit\n28×28', ha='center', va='center', 
            fontsize=10, fontweight='bold', color='white')
    
    # Create a simple digit representation
    digit_x = np.linspace(0.7, 1.8, 8)
    digit_y = np.linspace(7.2, 8.3, 8)
    X, Y = np.meshgrid(digit_x, digit_y)
    # Simple "8" pattern for visualization
    Z = np.exp(-((X-1.25)**2 + (Y-7.9)**2)/0.05) + np.exp(-((X-1.25)**2 + (Y-7.6)**2)/0.05)
    Z = Z / np.max(Z)
    ax.contourf(X, Y, Z, levels=5, cmap='gray', alpha=0.6)
    
    # Encoder layers
    encoder_layers = [
        {'pos': (2.5, 7.5), 'size': (1.2, 1), 'label': 'Conv2D\n32×14×14'},
        {'pos': (4, 7.5), 'size': (1.2, 1), 'label': 'Conv2D\n64×7×7'},
        {'pos': (5.5, 7.5), 'size': (1.2, 1), 'label': 'Dense\n256'}
    ]
    
    for i, layer in enumerate(encoder_layers):
        box = FancyBboxPatch(layer['pos'], layer['size'][0], layer['size'][1],
                            boxstyle="round,pad=0.05",
                            facecolor=colors['encoder'],
                            edgecolor='black', linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2, 
                layer['pos'][1] + layer['size'][1]/2,
                layer['label'], ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')
    
    # Latent space representation
    # Mean (μ)
    mu_box = FancyBboxPatch((7.5, 8.2), 1.5, 0.6,
                           boxstyle="round,pad=0.05",
                           facecolor=colors['latent'],
                           edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(mu_box)
    ax.text(8.25, 8.5, 'μ (mean)\nLatent dim: 20', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    # Log variance (log σ²)
    logvar_box = FancyBboxPatch((7.5, 7.2), 1.5, 0.6,
                               boxstyle="round,pad=0.05",
                               facecolor=colors['latent'],
                               edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(logvar_box)
    ax.text(8.25, 7.5, 'log σ²\n(log variance)', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    # Reparameterization trick
    reparam_box = FancyBboxPatch((7.5, 6), 1.5, 0.8,
                                boxstyle="round,pad=0.05",
                                facecolor=colors['latent'],
                                edgecolor='red', linewidth=2, alpha=0.9)
    ax.add_patch(reparam_box)
    ax.text(8.25, 6.4, 'z = μ + σ⊙ε\nε ~ N(0,I)', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    ax.text(8.25, 5.7, 'Reparameterization', ha='center', va='center',
            fontsize=8, style='italic', color='red')
    
    # Decoder layers
    decoder_layers = [
        {'pos': (10, 7.5), 'size': (1.2, 1), 'label': 'Dense\n256'},
        {'pos': (11.5, 7.5), 'size': (1.2, 1), 'label': 'Dense\n7×7×64'},
        {'pos': (13, 7.5), 'size': (1.2, 1), 'label': 'ConvT2D\n14×14×32'},
        {'pos': (14.5, 7.5), 'size': (1.2, 1), 'label': 'ConvT2D\n28×28×1'}
    ]
    
    for layer in decoder_layers:
        box = FancyBboxPatch(layer['pos'], layer['size'][0], layer['size'][1],
                            boxstyle="round,pad=0.05",
                            facecolor=colors['decoder'],
                            edgecolor='black', linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2,
                layer['pos'][1] + layer['size'][1]/2,
                layer['label'], ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')
    
    # Output reconstruction
    output_box = FancyBboxPatch((14, 5.5), 1.5, 1.5,
                               boxstyle="round,pad=0.1",
                               facecolor=colors['output'],
                               edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(output_box)
    ax.text(14.75, 6.25, 'Reconstructed\nMNIST\n28×28', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    
    # Add arrows for data flow
    arrow_props = dict(arrowstyle='->', lw=2, color='black')
    
    # Input to encoder
    ax.annotate('', xy=(2.4, 7.75), xytext=(2.1, 7.75), arrowprops=arrow_props)
    
    # Between encoder layers
    ax.annotate('', xy=(3.9, 8), xytext=(3.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(5.4, 8), xytext=(5.3, 8), arrowprops=arrow_props)
    
    # Encoder to latent
    ax.annotate('', xy=(7.4, 8.5), xytext=(6.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(7.4, 7.5), xytext=(6.8, 7.8), arrowprops=arrow_props)
    
    # Reparameterization arrows
    ax.annotate('', xy=(8.2, 5.9), xytext=(8.2, 6.9), 
                arrowprops=dict(arrowstyle='->', lw=2, color='red'))
    ax.annotate('', xy=(8.3, 5.9), xytext=(8.3, 8.1), 
                arrowprops=dict(arrowstyle='->', lw=2, color='red'))
    
    # Latent to decoder
    ax.annotate('', xy=(9.9, 8), xytext=(9.1, 6.4), arrowprops=arrow_props)
    
    # Between decoder layers
    ax.annotate('', xy=(11.4, 8), xytext=(11.3, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(12.9, 8), xytext=(12.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(14.4, 8), xytext=(14.3, 8), arrowprops=arrow_props)
    
    # Decoder to output
    ax.annotate('', xy=(14.7, 7.4), xytext=(15.2, 7.4), arrowprops=arrow_props)
    
    # Loss function components
    # Reconstruction Loss
    recon_loss_box = FancyBboxPatch((2, 4.5), 3, 0.8,
                                   boxstyle="round,pad=0.05",
                                   facecolor=colors['loss'],
                                   edgecolor='black', linewidth=1, alpha=0.8)
    ax.add_patch(recon_loss_box)
    ax.text(3.5, 4.9, 'Reconstruction Loss\nℒrecon = -E[log p(x|z)]', 
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # KL Divergence Loss
    kl_loss_box = FancyBboxPatch((11, 4.5), 3, 0.8,
                                boxstyle="round,pad=0.05",
                                facecolor=colors['loss'],
                                edgecolor='black', linewidth=1, alpha=0.8)
    ax.add_patch(kl_loss_box)
    ax.text(12.5, 4.9, 'KL Divergence Loss\nℒKL = DKL(q(z|x)||p(z))', 
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Total Loss
    total_loss_box = FancyBboxPatch((6.5, 3), 3, 0.8,
                                   boxstyle="round,pad=0.05",
                                   facecolor=colors['loss'],
                                   edgecolor='red', linewidth=2, alpha=0.9)
    ax.add_patch(total_loss_box)
    ax.text(8, 3.4, 'Total VAE Loss\nℒ = ℒrecon + β·ℒKL', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Loss arrows
    ax.annotate('', xy=(7.2, 3.8), xytext=(4.2, 4.4), 
                arrowprops=dict(arrowstyle='->', lw=2, color='red'))
    ax.annotate('', xy=(8.8, 3.8), xytext=(11.8, 4.4), 
                arrowprops=dict(arrowstyle='->', lw=2, color='red'))
    
    # Add labels for main components
    ax.text(4, 9, 'ENCODER', fontsize=14, fontweight='bold', 
            ha='center', color=colors['encoder'], 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=colors['encoder']))
    
    ax.text(8.25, 9, 'LATENT SPACE', fontsize=14, fontweight='bold', 
            ha='center', color=colors['latent'],
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=colors['latent']))
    
    ax.text(12.5, 9, 'DECODER', fontsize=14, fontweight='bold', 
            ha='center', color=colors['decoder'],
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=colors['decoder']))
    
    # Add mathematical notation for the latent space
    ax.text(8.25, 5.2, 'z ~ q(z|x) = 𝒩(μ(x), σ²(x))', 
            ha='center', va='center', fontsize=12, 
            style='italic', color=colors['latent'], fontweight='bold')
    
    # Add prior information
    ax.text(8.25, 1.8, 'Prior: p(z) = 𝒩(0, I)', 
            ha='center', va='center', fontsize=11, 
            style='italic', color=colors['text'])
    
    ax.text(8, 1.4, 'Posterior: q(z|x) ≈ p(z|x)', 
            ha='center', va='center', fontsize=11, 
            style='italic', color=colors['text'])
    
    # Add generation vs inference arrows
    ax.text(8, 0.8, '← Generation: p(x|z) | Inference: q(z|x) →', 
            ha='center', va='center', fontsize=10, 
            style='italic', color=colors['text'], fontweight='bold')
    
    plt.tight_layout()
    return fig

def create_latent_space_visualization():
    """
    Create a visualization of the latent space representation.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # Left plot: 2D latent space visualization
    np.random.seed(42)
    n_points = 200
    
    # Simulate latent representations for different digits
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for digit in range(10):
        # Create clusters for each digit
        center_x = np.cos(2 * np.pi * digit / 10) * 3
        center_y = np.sin(2 * np.pi * digit / 10) * 3
        
        x = np.random.normal(center_x, 0.8, n_points // 10)
        y = np.random.normal(center_y, 0.8, n_points // 10)
        
        ax1.scatter(x, y, c=[colors[digit]], alpha=0.7, s=30, label=f'Digit {digit}')
    
    ax1.set_title('Latent Space Representation (2D projection)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Latent Dimension 1', fontsize=12)
    ax1.set_ylabel('Latent Dimension 2', fontsize=12)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # Right plot: KL divergence illustration
    x = np.linspace(-4, 4, 1000)
    prior = np.exp(-x**2/2) / np.sqrt(2*np.pi)  # Standard normal
    posterior = np.exp(-(x-0.5)**2/0.8) / np.sqrt(2*np.pi*0.8)  # Example posterior
    
    ax2.plot(x, prior, 'b-', linewidth=3, label='Prior p(z) = 𝒩(0,1)', alpha=0.8)
    ax2.plot(x, posterior, 'r-', linewidth=3, label='Posterior q(z|x)', alpha=0.8)
    ax2.fill_between(x, prior, alpha=0.3, color='blue')
    ax2.fill_between(x, posterior, alpha=0.3, color='red')
    
    ax2.set_title('KL Divergence: Regularization', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Latent Variable z', fontsize=12)
    ax2.set_ylabel('Probability Density', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Add KL divergence annotation
    ax2.text(0.5, 0.3, 'KL divergence\nregularizes q(z|x)\nto be close to p(z)', 
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    return fig

def main():
    """
    Main function to generate all VAE visualizations.
    """
    print("Generating VAE Architecture Visualization...")
    
    # Create the main architecture diagram
    fig1 = create_vae_architecture_diagram()
    
    # Save in multiple formats
    fig1.savefig('vae_architecture.png', 
                 dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    fig1.savefig('vae_architecture.svg', 
                 format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')

    print("✓ Main architecture diagram saved as PNG and SVG")

    # Create the latent space visualization
    fig2 = create_latent_space_visualization()

    fig2.savefig('vae_latent_space.png', 
                 dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    fig2.savefig('vae_latent_space.svg', 
                 format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')

    print("✓ Latent space visualization saved as PNG and SVG")
    
    # Close the figures to free memory
    plt.close(fig1)
    plt.close(fig2)
    
    print("\nFiles generated:")
    print("- vae_architecture.png/svg: Main VAE architecture diagram")
    print("- vae_latent_space.png/svg: Latent space and KL divergence visualization")
    print("\nThese diagrams are suitable for research presentations and talks.")

if __name__ == "__main__":
    main()