#!/usr/bin/env python3
"""
Pure Matplotlib VAE Visualization (No NumPy dependency)
======================================================
Creates VAE architecture diagram using only matplotlib and Python built-ins.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
import math

def create_vae_diagram():
    """Create VAE architecture diagram without numpy dependency."""
    
    # Create figure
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
    ax.text(8, 9.5, 'Variational Autoencoder (VAE) Architecture for MNIST', 
            fontsize=20, fontweight='bold', ha='center', color=colors['text'])
    ax.text(8, 9.1, 'Deep Generative Model with Latent Variable Learning', 
            fontsize=14, ha='center', color=colors['text'], style='italic')
    
    # Input MNIST digit
    input_box = FancyBboxPatch((0.5, 7), 1.5, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(input_box)
    ax.text(1.25, 7.75, 'Input\nMNIST\n28×28', ha='center', va='center', 
            fontsize=11, fontweight='bold', color='white')
    
    # Add a simple grid pattern to represent the digit
    for i in range(5):
        for j in range(5):
            if (i + j) % 2 == 0:
                square = Rectangle((0.7 + i*0.22, 7.2 + j*0.22), 0.2, 0.2, 
                                 facecolor='gray', alpha=0.6)
                ax.add_patch(square)
    
    # Encoder layers
    encoder_specs = [
        {'pos': (2.5, 7.2), 'size': (1.2, 1.1), 'label': 'Conv2D\n32 filters\n14×14'},
        {'pos': (4, 7.2), 'size': (1.2, 1.1), 'label': 'Conv2D\n64 filters\n7×7'},
        {'pos': (5.5, 7.2), 'size': (1.2, 1.1), 'label': 'Dense\n256 units'}
    ]
    
    for spec in encoder_specs:
        box = FancyBboxPatch(spec['pos'], spec['size'][0], spec['size'][1],
                            boxstyle="round,pad=0.05",
                            facecolor=colors['encoder'],
                            edgecolor='black', linewidth=1.5, alpha=0.85)
        ax.add_patch(box)
        ax.text(spec['pos'][0] + spec['size'][0]/2, 
                spec['pos'][1] + spec['size'][1]/2,
                spec['label'], ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
    
    # Latent space representation
    # Mean (μ)
    mu_box = FancyBboxPatch((7.5, 8.1), 1.8, 0.7,
                           boxstyle="round,pad=0.05",
                           facecolor=colors['latent'],
                           edgecolor='black', linewidth=2, alpha=0.85)
    ax.add_patch(mu_box)
    ax.text(8.4, 8.45, 'μ (mean vector)\nLatent dim: 20', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')
    
    # Log variance (log σ²)
    logvar_box = FancyBboxPatch((7.5, 7.1), 1.8, 0.7,
                               boxstyle="round,pad=0.05",
                               facecolor=colors['latent'],
                               edgecolor='black', linewidth=2, alpha=0.85)
    ax.add_patch(logvar_box)
    ax.text(8.4, 7.45, 'log σ² (log variance)\nLatent dim: 20', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')
    
    # Reparameterization trick - the key innovation!
    reparam_box = FancyBboxPatch((7.3, 5.8), 2.2, 1,
                                boxstyle="round,pad=0.05",
                                facecolor=colors['latent'],
                                edgecolor='red', linewidth=3, alpha=0.9)
    ax.add_patch(reparam_box)
    ax.text(8.4, 6.3, 'z = μ + σ ⊙ ε\nε ~ 𝒩(0, I)', ha='center', va='center',
            fontsize=12, fontweight='bold', color='white')
    ax.text(8.4, 5.5, 'Reparameterization Trick', ha='center', va='center',
            fontsize=10, style='italic', color='red', fontweight='bold')
    
    # Decoder layers
    decoder_specs = [
        {'pos': (10.2, 7.2), 'size': (1.2, 1.1), 'label': 'Dense\n256 units'},
        {'pos': (11.7, 7.2), 'size': (1.2, 1.1), 'label': 'Dense\n7×7×64'},
        {'pos': (13.2, 7.2), 'size': (1.2, 1.1), 'label': 'ConvT2D\n32 filters\n14×14'},
        {'pos': (14.7, 7.2), 'size': (1.2, 1.1), 'label': 'ConvT2D\n1 filter\n28×28'}
    ]
    
    for spec in decoder_specs:
        box = FancyBboxPatch(spec['pos'], spec['size'][0], spec['size'][1],
                            boxstyle="round,pad=0.05",
                            facecolor=colors['decoder'],
                            edgecolor='black', linewidth=1.5, alpha=0.85)
        ax.add_patch(box)
        ax.text(spec['pos'][0] + spec['size'][0]/2,
                spec['pos'][1] + spec['size'][1]/2,
                spec['label'], ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
    
    # Output reconstruction
    output_box = FancyBboxPatch((13.8, 5.2), 1.5, 1.5,
                               boxstyle="round,pad=0.1",
                               facecolor=colors['output'],
                               edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(output_box)
    ax.text(14.55, 5.95, 'Reconstructed\nMNIST\n28×28', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')
    
    # Add arrows for data flow
    arrow_props = dict(arrowstyle='->', lw=2.5, color='black')
    
    # Input to encoder flow
    ax.annotate('', xy=(2.4, 7.75), xytext=(2.1, 7.75), arrowprops=arrow_props)
    ax.annotate('', xy=(3.9, 7.75), xytext=(3.8, 7.75), arrowprops=arrow_props)
    ax.annotate('', xy=(5.4, 7.75), xytext=(5.3, 7.75), arrowprops=arrow_props)
    
    # Encoder to latent space
    ax.annotate('', xy=(7.4, 8.4), xytext=(6.8, 7.8), arrowprops=arrow_props)
    ax.annotate('', xy=(7.4, 7.4), xytext=(6.8, 7.6), arrowprops=arrow_props)
    
    # Reparameterization arrows (in red to highlight importance)
    red_arrow_props = dict(arrowstyle='->', lw=3, color='red')
    ax.annotate('', xy=(8.3, 5.7), xytext=(8.3, 7.0), arrowprops=red_arrow_props)
    ax.annotate('', xy=(8.5, 5.7), xytext=(8.5, 8.0), arrowprops=red_arrow_props)
    
    # Latent to decoder
    ax.annotate('', xy=(10.1, 7.75), xytext=(9.6, 6.3), arrowprops=arrow_props)
    
    # Decoder flow
    ax.annotate('', xy=(11.6, 7.75), xytext=(11.5, 7.75), arrowprops=arrow_props)
    ax.annotate('', xy=(13.1, 7.75), xytext=(13.0, 7.75), arrowprops=arrow_props)
    ax.annotate('', xy=(14.6, 7.75), xytext=(14.5, 7.75), arrowprops=arrow_props)
    
    # Decoder to output
    ax.annotate('', xy=(14.5, 7.1), xytext=(15.2, 7.1), 
                arrowprops=dict(arrowstyle='->', lw=2.5, color=colors['output']))
    
    # Loss function components
    # Reconstruction Loss
    recon_loss_box = FancyBboxPatch((1.5, 3.8), 4, 0.9,
                                   boxstyle="round,pad=0.05",
                                   facecolor=colors['loss'],
                                   edgecolor='black', linewidth=1.5, alpha=0.85)
    ax.add_patch(recon_loss_box)
    ax.text(3.5, 4.25, 'Reconstruction Loss\nℒrecon = -𝔼q(z|x)[log p(x|z)]', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # KL Divergence Loss
    kl_loss_box = FancyBboxPatch((10.5, 3.8), 4, 0.9,
                                boxstyle="round,pad=0.05",
                                facecolor=colors['loss'],
                                edgecolor='black', linewidth=1.5, alpha=0.85)
    ax.add_patch(kl_loss_box)
    ax.text(12.5, 4.25, 'KL Divergence Loss\nℒKL = DKL(q(z|x) || p(z))', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Total Loss (ELBO)
    total_loss_box = FancyBboxPatch((6.5, 2.4), 3.5, 1,
                                   boxstyle="round,pad=0.05",
                                   facecolor=colors['loss'],
                                   edgecolor='red', linewidth=3, alpha=0.9)
    ax.add_patch(total_loss_box)
    ax.text(8.25, 2.9, 'ELBO (Evidence Lower BOund)\nℒ = ℒrecon + β·ℒKL', 
            ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    
    # Loss combination arrows
    ax.annotate('', xy=(7.5, 3.4), xytext=(5, 3.7), 
                arrowprops=dict(arrowstyle='->', lw=2.5, color='red'))
    ax.annotate('', xy=(9, 3.4), xytext=(11, 3.7), 
                arrowprops=dict(arrowstyle='->', lw=2.5, color='red'))
    
    # Component labels with background boxes
    ax.text(4, 8.8, 'ENCODER', fontsize=16, fontweight='bold', 
            ha='center', color='white', 
            bbox=dict(boxstyle="round,pad=0.4", facecolor=colors['encoder'], alpha=0.8))
    
    ax.text(8.4, 8.8, 'LATENT SPACE', fontsize=16, fontweight='bold', 
            ha='center', color='white',
            bbox=dict(boxstyle="round,pad=0.4", facecolor=colors['latent'], alpha=0.8))
    
    ax.text(12.7, 8.8, 'DECODER', fontsize=16, fontweight='bold', 
            ha='center', color='white',
            bbox=dict(boxstyle="round,pad=0.4", facecolor=colors['decoder'], alpha=0.8))
    
    # Mathematical notation and key concepts
    ax.text(8.4, 4.8, 'Latent Distribution: z ~ q(z|x) = 𝒩(μ(x), σ²(x))', 
            ha='center', va='center', fontsize=13, 
            style='italic', color=colors['latent'], fontweight='bold')
    
    # Prior and generation info
    ax.text(8.25, 1.6, 'Prior Distribution: p(z) = 𝒩(0, I)', 
            ha='center', va='center', fontsize=12, 
            style='italic', color=colors['text'])
    
    ax.text(8.25, 1.1, 'Approximates true posterior: q(z|x) ≈ p(z|x)', 
            ha='center', va='center', fontsize=12, 
            style='italic', color=colors['text'])
    
    # Bidirectional process annotation
    ax.text(8.25, 0.5, '← Generation: p(x|z) sampling | Inference: q(z|x) encoding →', 
            ha='center', va='center', fontsize=11, 
            style='italic', color=colors['text'], fontweight='bold')
    
    plt.tight_layout()
    return fig

def create_concept_diagram():
    """Create a supplementary diagram explaining VAE concepts."""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    
    # 1. Autoencoder vs VAE comparison
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6)
    ax1.axis('off')
    ax1.set_title('Standard Autoencoder vs VAE', fontsize=14, fontweight='bold')
    
    # Standard AE
    ax1.text(2.5, 5.5, 'Standard Autoencoder', fontsize=12, fontweight='bold', ha='center')
    ae_encoder = Rectangle((1, 4.5), 1, 0.6, facecolor='lightblue', edgecolor='black')
    ae_latent = Rectangle((2.5, 4.5), 1, 0.6, facecolor='lightcoral', edgecolor='black')
    ae_decoder = Rectangle((4, 4.5), 1, 0.6, facecolor='lightgreen', edgecolor='black')
    ax1.add_patch(ae_encoder)
    ax1.add_patch(ae_latent)
    ax1.add_patch(ae_decoder)
    ax1.text(1.5, 4.8, 'Enc', ha='center', va='center', fontweight='bold')
    ax1.text(3, 4.8, 'z', ha='center', va='center', fontweight='bold')
    ax1.text(4.5, 4.8, 'Dec', ha='center', va='center', fontweight='bold')
    ax1.text(2.5, 4, 'Deterministic latent code', ha='center', fontsize=10, style='italic')
    
    # VAE
    ax1.text(2.5, 3, 'Variational Autoencoder', fontsize=12, fontweight='bold', ha='center')
    vae_encoder = Rectangle((1, 2), 1, 0.6, facecolor='lightblue', edgecolor='black')
    vae_mu = Rectangle((2.2, 2.3), 0.6, 0.3, facecolor='purple', edgecolor='black', alpha=0.7)
    vae_sigma = Rectangle((2.2, 1.9), 0.6, 0.3, facecolor='purple', edgecolor='black', alpha=0.7)
    vae_z = Rectangle((3, 2), 0.8, 0.6, facecolor='darkviolet', edgecolor='red', linewidth=2)
    vae_decoder = Rectangle((4, 2), 1, 0.6, facecolor='lightgreen', edgecolor='black')
    ax1.add_patch(vae_encoder)
    ax1.add_patch(vae_mu)
    ax1.add_patch(vae_sigma)
    ax1.add_patch(vae_z)
    ax1.add_patch(vae_decoder)
    ax1.text(1.5, 2.3, 'Enc', ha='center', va='center', fontweight='bold')
    ax1.text(2.5, 2.45, 'μ', ha='center', va='center', fontweight='bold', color='white')
    ax1.text(2.5, 2.05, 'σ', ha='center', va='center', fontweight='bold', color='white')
    ax1.text(3.4, 2.3, 'z~𝒩', ha='center', va='center', fontweight='bold', color='white')
    ax1.text(4.5, 2.3, 'Dec', ha='center', va='center', fontweight='bold')
    ax1.text(2.5, 1.4, 'Probabilistic latent representation', ha='center', fontsize=10, style='italic')
    
    # 2. Reparameterization trick
    ax2.set_xlim(0, 8)
    ax2.set_ylim(0, 6)
    ax2.axis('off')
    ax2.set_title('Reparameterization Trick', fontsize=14, fontweight='bold')
    
    # Problem
    ax2.text(4, 5.5, 'Problem: Cannot backpropagate through random sampling', 
             ha='center', fontsize=11, color='red', fontweight='bold')
    
    # Solution
    ax2.text(4, 4.8, 'Solution: z = μ + σ ⊙ ε, where ε ~ 𝒩(0,I)', 
             ha='center', fontsize=12, fontweight='bold', 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))
    
    # Diagram
    mu_box = Rectangle((1, 3), 1.2, 0.6, facecolor='lightblue', edgecolor='black')
    sigma_box = Rectangle((1, 2.2), 1.2, 0.6, facecolor='lightblue', edgecolor='black')
    epsilon_box = Rectangle((3, 2.6), 1.2, 0.6, facecolor='yellow', edgecolor='black')
    z_box = Rectangle((5.5, 2.6), 1.2, 0.6, facecolor='purple', edgecolor='black')
    
    ax2.add_patch(mu_box)
    ax2.add_patch(sigma_box)
    ax2.add_patch(epsilon_box)
    ax2.add_patch(z_box)
    
    ax2.text(1.6, 3.3, 'μ(x)', ha='center', va='center', fontweight='bold')
    ax2.text(1.6, 2.5, 'σ(x)', ha='center', va='center', fontweight='bold')
    ax2.text(3.6, 2.9, 'ε~𝒩(0,I)', ha='center', va='center', fontweight='bold')
    ax2.text(6.1, 2.9, 'z', ha='center', va='center', fontweight='bold', color='white')
    
    # Arrows
    ax2.annotate('', xy=(2.3, 3.1), xytext=(2.8, 3.1), 
                arrowprops=dict(arrowstyle='->', lw=2))
    ax2.annotate('', xy=(2.3, 2.7), xytext=(2.8, 2.7), 
                arrowprops=dict(arrowstyle='->', lw=2))
    ax2.annotate('', xy=(4.3, 2.9), xytext=(5.4, 2.9), 
                arrowprops=dict(arrowstyle='->', lw=2))
    
    ax2.text(4, 2.3, '+', ha='center', va='center', fontsize=20, fontweight='bold')
    ax2.text(4.9, 2.9, '⊙', ha='center', va='center', fontsize=16, fontweight='bold')
    
    ax2.text(4, 1.7, 'Gradient flows through μ and σ', ha='center', fontsize=10, 
             style='italic', color='green', fontweight='bold')
    
    # 3. Loss function breakdown
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 8)
    ax3.axis('off')
    ax3.set_title('VAE Loss Function (ELBO)', fontsize=14, fontweight='bold')
    
    # ELBO breakdown
    ax3.text(5, 7.5, 'Evidence Lower BOund (ELBO)', ha='center', fontsize=13, fontweight='bold')
    ax3.text(5, 7, 'ℒ = 𝔼q(z|x)[log p(x|z)] - DKL(q(z|x) || p(z))', 
             ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))
    
    # Reconstruction term
    recon_box = Rectangle((0.5, 5), 4, 1.2, facecolor='lightcoral', edgecolor='black', alpha=0.8)
    ax3.add_patch(recon_box)
    ax3.text(2.5, 5.6, 'Reconstruction Term\n𝔼q(z|x)[log p(x|z)]', 
             ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    ax3.text(2.5, 4.5, 'How well can we reconstruct x from z?', 
             ha='center', va='center', fontsize=10, style='italic')
    
    # KL term
    kl_box = Rectangle((5.5, 5), 4, 1.2, facecolor='darkblue', edgecolor='black', alpha=0.8)
    ax3.add_patch(kl_box)
    ax3.text(7.5, 5.6, 'Regularization Term\nDKL(q(z|x) || p(z))', 
             ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    ax3.text(7.5, 4.5, 'How close is q(z|x) to prior p(z)?', 
             ha='center', va='center', fontsize=10, style='italic')
    
    # Beta-VAE
    ax3.text(5, 3.5, 'β-VAE: ℒ = Reconstruction + β × KL', 
             ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))
    ax3.text(5, 3, 'β > 1: More disentanglement, β < 1: Better reconstruction', 
             ha='center', fontsize=10, style='italic')
    
    # 4. Applications
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 8)
    ax4.axis('off')
    ax4.set_title('VAE Applications in Cognitive Science', fontsize=14, fontweight='bold')
    
    applications = [
        'Representation Learning',
        'Concept Discovery',
        'Generative Modeling',
        'Dimensionality Reduction',
        'Disentangled Representations',
        'Human-like Learning'
    ]
    
    colors_app = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink', 'lightgray']
    
    for i, (app, color) in enumerate(zip(applications, colors_app)):
        y_pos = 6.5 - i * 1
        app_box = Rectangle((1, y_pos), 8, 0.8, facecolor=color, edgecolor='black', alpha=0.7)
        ax4.add_patch(app_box)
        ax4.text(5, y_pos + 0.4, app, ha='center', va='center', 
                fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    return fig

def main():
    """Generate all VAE visualizations."""
    print("Generating VAE visualizations...")
    
    try:
        # Create main architecture diagram
        print("Creating main architecture diagram...")
        fig1 = create_vae_diagram()
        
        fig1.savefig('vae_architecture.png', 
                     dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        fig1.savefig('vae_architecture.svg', 
                     format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')

        print("✓ Main VAE architecture diagram saved")
        plt.close(fig1)

        # Create concept diagram
        print("Creating concept explanation diagram...")
        fig2 = create_concept_diagram()

        fig2.savefig('vae_concepts.png', 
                     dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        fig2.savefig('vae_concepts.svg', 
                     format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')

        print("✓ VAE concepts diagram saved")
        plt.close(fig2)
        
        print("\n🎉 Success! Generated files:")
        print("📊 vae_architecture.png/svg - Comprehensive VAE architecture")
        print("📚 vae_concepts.png/svg - VAE concepts and theory explanation")
        print("\nThese high-quality diagrams are ready for your research presentation!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error generating visualizations: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nTroubleshooting: Check that matplotlib is properly installed.")