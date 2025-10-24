#!/usr/bin/env python3
"""
MNIST CNN Training and Visualization Script

This script trains a CNN on a subset of MNIST data, logs training progress and 
feature maps to TensorBoard, and saves visualizations as images for presentation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
import matplotlib.gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import os
from datetime import datetime
from pathlib import Path

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch version: {torch.__version__}")
print(f"TorchVision version: {torchvision.__version__}")

class SyntheticMNIST:
    """Synthetic MNIST-like dataset wrapper"""
    def __init__(self, size=1000, train=True, transform=None):
        self.transform = transform
        print(f"Creating synthetic {'training' if train else 'test'} data with {size} samples")
        
        # Generate random 28x28 images with digit-like patterns
        images = []
        labels = []
        
        for i in range(size):
            # Create a simple digit-like pattern
            img = torch.zeros(28, 28)
            label = i % 10
            
            # Add some simple patterns based on digit with more contrast
            if label == 0:  # Circle-like
                center = (14, 14)
                for x in range(28):
                    for y in range(28):
                        distance = ((x-center[0])**2 + (y-center[1])**2)**0.5
                        if 8 < distance < 12:
                            intensity = 1.0 - abs(distance - 10) / 2
                            img[x, y] = max(0.8, intensity)
                        elif 6 < distance < 8:
                            img[x, y] = 0.6
                        elif 12 < distance < 14:
                            img[x, y] = 0.4
            elif label == 1:  # Vertical line with gradient
                for y in range(6, 22):
                    img[y, 12:16] = 1.0
                    img[y, 10:12] = 0.7
                    img[y, 16:18] = 0.7
                    img[y, 8:10] = 0.4
                    img[y, 18:20] = 0.4
            elif label == 2:  # S-like shape with strong contrast
                # Top horizontal
                img[6:9, 8:20] = 1.0
                img[9:10, 8:20] = 0.6
                # Top vertical
                img[8:14, 8:11] = 1.0
                img[8:14, 11:12] = 0.5
                # Middle horizontal
                img[12:15, 8:20] = 1.0
                img[15:16, 8:20] = 0.6
                # Bottom vertical
                img[14:20, 17:20] = 1.0
                img[14:20, 16:17] = 0.5
                # Bottom horizontal
                img[18:21, 8:20] = 1.0
                img[17:18, 8:20] = 0.6
            elif label == 3:  # 3-like shape
                img[6:9, 10:20] = 1.0  # Top
                img[12:15, 10:18] = 1.0  # Middle
                img[18:21, 10:20] = 1.0  # Bottom
                img[9:18, 17:20] = 1.0  # Right edge
                img[9:18, 16:17] = 0.6  # Right edge shadow
            elif label == 4:  # 4-like shape
                img[6:14, 8:11] = 1.0  # Left vertical
                img[6:14, 11:12] = 0.6  # Left shadow
                img[14:22, 17:20] = 1.0  # Right vertical
                img[14:22, 16:17] = 0.6  # Right shadow
                img[12:15, 8:20] = 1.0  # Horizontal
                img[15:16, 8:20] = 0.6  # Horizontal shadow
            elif label == 5:  # 5-like shape
                img[6:9, 8:20] = 1.0  # Top
                img[9:10, 8:20] = 0.6
                img[10:14, 8:11] = 1.0  # Left middle
                img[12:15, 8:18] = 1.0  # Middle
                img[14:20, 16:19] = 1.0  # Right bottom
                img[18:21, 8:19] = 1.0  # Bottom
            elif label == 6:  # 6-like shape
                img[6:9, 10:18] = 1.0  # Top
                img[10:18, 8:11] = 1.0  # Left
                img[14:17, 10:18] = 1.0  # Middle
                img[18:21, 10:18] = 1.0  # Bottom
                img[14:21, 17:20] = 1.0  # Bottom right
            elif label == 7:  # 7-like shape
                img[6:9, 8:20] = 1.0  # Top
                img[9:10, 8:20] = 0.6
                for y in range(10, 22):
                    x_pos = int(16 + (y-10) * 0.3)
                    if 8 <= x_pos < 20:
                        img[y, max(8, x_pos-1):min(20, x_pos+2)] = 1.0
            elif label == 8:  # 8-like shape
                img[6:9, 10:18] = 1.0  # Top
                img[10:14, 8:11] = 1.0  # Top left
                img[10:14, 17:20] = 1.0  # Top right
                img[12:15, 10:18] = 1.0  # Middle
                img[14:18, 8:11] = 1.0  # Bottom left
                img[14:18, 17:20] = 1.0  # Bottom right
                img[18:21, 10:18] = 1.0  # Bottom
            else:  # 9-like shape
                img[6:9, 10:18] = 1.0  # Top
                img[10:14, 8:11] = 1.0  # Top left
                img[10:14, 17:20] = 1.0  # Top right
                img[12:15, 10:18] = 1.0  # Middle
                img[14:21, 17:20] = 1.0  # Right
                img[18:21, 10:18] = 1.0  # Bottom
            
            # Add some edge detection patterns
            if label % 2 == 0:
                # Add some edge enhancement
                img = img + 0.3 * torch.rand(28, 28)
            else:
                # Add some texture
                texture = torch.sin(torch.arange(28).float().unsqueeze(1) * 0.5) * 0.2
                img = img + texture
            
            # Add minimal noise for realism
            img += torch.rand(28, 28) * 0.02
            img = torch.clamp(img, 0, 1)
            
            images.append(img.unsqueeze(0))  # Add channel dimension
            labels.append(label)
        
        self.data = torch.stack(images)
        self.targets = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img, target = self.data[idx], self.targets[idx]
        
        if self.transform:
            # Convert to PIL image and apply transforms
            img_pil = transforms.ToPILImage()(img)
            img = self.transform(img_pil)
        
        return img, target

def create_synthetic_mnist(size=1000, train=True, transform=None):
    """Create synthetic MNIST-like data as fallback"""
    return SyntheticMNIST(size=size, train=train, transform=transform)

class MNISTNet(nn.Module):
    """Simple CNN for MNIST classification"""
    def __init__(self):
        super(MNISTNet, self).__init__()
        # First convolutional layer
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Third convolutional layer
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Dropout
        self.dropout = nn.Dropout(0.25)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
        
    def forward(self, x):
        # First conv block
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        # Second conv block
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        # Third conv block
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        # Flatten and fully connected
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def get_feature_maps(self, x):
        """Extract feature maps from each convolutional layer"""
        features = []
        
        # First conv layer - look for basic edges and patterns
        x1 = self.conv1(x)
        x1_activated = F.relu(self.bn1(x1))
        features.append(x1_activated)
        x1_pooled = F.max_pool2d(x1_activated, 2)
        
        # Second conv layer - look for more complex patterns
        x2 = self.conv2(x1_pooled)
        x2_activated = F.relu(self.bn2(x2))
        features.append(x2_activated)
        x2_pooled = F.max_pool2d(x2_activated, 2)
        
        # Third conv layer - look for high-level features
        x3 = self.conv3(x2_pooled)
        x3_activated = F.relu(self.bn3(x3))
        features.append(x3_activated)
        
        return features

def load_mnist_subset(subset_size=5000, batch_size=64):
    """Load a subset of MNIST data"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Create data directory if it doesn't exist
    data_dir = Path('./data')
    data_dir.mkdir(exist_ok=True)
    
    # Try to load dataset, handle potential download issues
    try:
        # Load full dataset
        train_dataset = torchvision.datasets.MNIST(
            root=str(data_dir), train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root=str(data_dir), train=False, download=True, transform=transform
        )
    except Exception as e:
        print(f"Error downloading MNIST: {e}")
        print("Trying alternative approach...")
        # Create synthetic MNIST-like data for demonstration
        train_dataset = create_synthetic_mnist(size=subset_size, train=True, transform=transform)
        test_dataset = create_synthetic_mnist(size=subset_size//5, train=False, transform=transform)
    
    # Create subset
    train_indices = torch.randperm(len(train_dataset))[:subset_size]
    test_indices = torch.randperm(len(test_dataset))[:subset_size//5]
    
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def visualize_feature_maps(model, dataloader, writer, epoch, save_path):
    """Visualize and save feature maps with detailed debugging"""
    print(f"\n{'='*60}")
    print(f"STARTING FEATURE MAP VISUALIZATION FOR EPOCH {epoch}")
    print(f"{'='*60}")
    
    model.eval()
    
    # Get a batch of data
    data_iter = iter(dataloader)
    images, labels = next(data_iter)
    
    # Use multiple images to ensure we get varied activations
    num_images = min(5, len(images))
    sample_images = images[:num_images].to(device)
    sample_labels = labels[:num_images]
    
    print(f"Processing {num_images} sample images with labels: {sample_labels.tolist()}")
    print(f"Image tensor shape: {sample_images.shape}")
    print(f"Image value range: [{sample_images.min():.6f}, {sample_images.max():.6f}]")
    
    # Save input images first
    plt.figure(figsize=(15, 10))
    for i in range(num_images):
        plt.subplot(2, 3, i+1)
        img_np = sample_images[i].cpu().squeeze().numpy()
        plt.imshow(img_np, cmap='gray')
        plt.title(f'Input {i+1}: Label {sample_labels[i]}', fontsize=12)
        plt.colorbar()
        plt.axis('on')  # Show axes for debugging
    
    plt.suptitle(f'Input Images (Epoch {epoch})', fontsize=16)
    plt.tight_layout()
    input_file = save_path / f'input_images_epoch_{epoch}.png'
    plt.savefig(input_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✓ Saved input images to: {input_file}")
    
    if writer is not None:
        writer.add_figure('Input_Images', plt.gcf(), epoch)
    plt.close()
    
    # Get feature maps
    with torch.no_grad():
        feature_maps = model.get_feature_maps(sample_images)
    
    print(f"Number of feature map layers extracted: {len(feature_maps)}")
    
    # Process each layer
    for layer_idx, features in enumerate(feature_maps):
        print(f"\n--- LAYER {layer_idx + 1} ---")
        print(f"Feature tensor shape: {features.shape}")
        print(f"Feature value range: [{features.min():.6f}, {features.max():.6f}]")
        print(f"Feature mean: {features.mean():.6f}, std: {features.std():.6f}")
        
        # Use the first image's features for visualization
        single_img_features = features[0].cpu().numpy()  # Shape: [channels, height, width]
        print(f"Single image features shape: {single_img_features.shape}")
        
        # Calculate detailed statistics
        active_channels = []
        for ch in range(single_img_features.shape[0]):
            ch_data = single_img_features[ch]
            ch_stats = {
                'channel': ch,
                'min': float(np.min(ch_data)),
                'max': float(np.max(ch_data)),
                'mean': float(np.mean(ch_data)),
                'std': float(np.std(ch_data)),
                'range': float(np.max(ch_data) - np.min(ch_data)),
                'active_ratio': float(np.mean(ch_data > 0.1))  # Ratio of "active" pixels
            }
            active_channels.append(ch_stats)
            
            if ch < 5:  # Print first 5 channels
                print(f"  Ch {ch:2d}: range=[{ch_stats['min']:7.4f}, {ch_stats['max']:7.4f}] "
                      f"std={ch_stats['std']:6.4f} active={ch_stats['active_ratio']:5.2f}")
        
        # Select most interesting channels (by standard deviation and range)
        sorted_channels = sorted(active_channels, 
                               key=lambda x: x['std'] * x['range'], reverse=True)
        selected_channels = sorted_channels[:16]
        
        print(f"Selected top 16 channels by variation:")
        for i, ch_info in enumerate(selected_channels[:8]):
            print(f"    #{i+1}: Ch {ch_info['channel']:2d} (std={ch_info['std']:.4f})")
        
        # Create the main visualization figure
        plt.style.use('default')  # Reset any style changes
        fig = plt.figure(figsize=(20, 16))
        fig.patch.set_facecolor('white')
        
        # Create a custom grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.4, wspace=0.3, 
                             left=0.05, right=0.95, top=0.90, bottom=0.05)
        
        for idx in range(16):
            if idx < len(selected_channels):
                ch_info = selected_channels[idx]
                ch_idx = ch_info['channel']
                feature_map = single_img_features[ch_idx]
                
                row, col = idx // 4, idx % 4
                ax = fig.add_subplot(gs[row, col])
                
                print(f"    Plotting channel {ch_idx}: shape={feature_map.shape}")
                
                # Ensure the data is valid
                if np.isnan(feature_map).any() or np.isinf(feature_map).any():
                    print(f"    WARNING: Channel {ch_idx} contains NaN or Inf values!")
                    continue
                
                # Use different visualization strategies based on data characteristics
                if ch_info['std'] > 1e-6:  # Meaningful variation
                    # Create a robust visualization
                    vmin, vmax = np.percentile(feature_map, [5, 95])
                    if vmax <= vmin:
                        vmin, vmax = feature_map.min(), feature_map.max()
                    
                    # Use a high-contrast colormap
                    im = ax.imshow(feature_map, cmap='RdYlBu_r', 
                                 vmin=vmin, vmax=vmax, aspect='auto')
                    
                    # Add colorbar
                    divider = plt.matplotlib.gridspec.GridSpecFromSubplotSpec(
                        1, 2, gs[row, col], width_ratios=[4, 1], wspace=0.1)
                    ax.set_position(divider[0].get_position(fig))
                    cax = fig.add_subplot(divider[1])
                    cbar = plt.colorbar(im, cax=cax)
                    cbar.ax.tick_params(labelsize=8)
                    
                else:
                    # For near-constant channels
                    im = ax.imshow(feature_map, cmap='gray', aspect='auto')
                    ax.text(0.5, 0.5, f'Constant\n{ch_info["mean"]:.4f}', 
                           transform=ax.transAxes, ha='center', va='center',
                           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                           fontsize=10)
                
                # Set title with comprehensive info
                title = (f'Channel {ch_idx}\n'
                        f'Range: [{ch_info["min"]:.3f}, {ch_info["max"]:.3f}]\n'
                        f'μ={ch_info["mean"]:.3f} σ={ch_info["std"]:.3f}')
                ax.set_title(title, fontsize=10, pad=8)
                
                # Configure axes
                ax.set_xticks(np.linspace(0, feature_map.shape[1]-1, 3).astype(int))
                ax.set_yticks(np.linspace(0, feature_map.shape[0]-1, 3).astype(int))
                ax.tick_params(labelsize=8)
                
                # Add grid
                ax.grid(True, alpha=0.3, linewidth=0.5)
                
            else:
                # Hide unused subplots
                row, col = idx // 4, idx % 4
                ax = fig.add_subplot(gs[row, col])
                ax.axis('off')
        
        # Add comprehensive title
        main_title = (f'Layer {layer_idx + 1} Feature Maps (Epoch {epoch})\n'
                     f'Architecture: {features.shape[1]} channels × {features.shape[2]}×{features.shape[3]} pixels\n'
                     f'Value Range: [{features.min():.4f}, {features.max():.4f}] | '
                     f'Mean: {features.mean():.4f} | Std: {features.std():.4f}')
        fig.suptitle(main_title, fontsize=14, y=0.96)
        
        # Save with maximum quality and explicit settings
        save_file = save_path / f'feature_maps_layer_{layer_idx + 1}_epoch_{epoch}.png'
        print(f"    Saving to: {save_file}")
        
        try:
            plt.savefig(save_file, 
                       dpi=200, 
                       bbox_inches='tight',
                       facecolor='white', 
                       edgecolor='none',
                       format='png',
                       transparent=False)
            print(f"    ✓ Successfully saved feature map visualization")
        except Exception as e:
            print(f"    ✗ Error saving figure: {e}")
        
        # Save to tensorboard
        if writer is not None:
            try:
                writer.add_figure(f'Feature_Maps/Layer_{layer_idx + 1}', fig, epoch)
                writer.flush()
                print(f"    ✓ Added to TensorBoard")
            except Exception as e:
                print(f"    ✗ TensorBoard error: {e}")
        
        plt.close(fig)
        
        # Create a summary statistics plot
        stats_fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Channel activation statistics
        channels = [ch['channel'] for ch in active_channels]
        stds = [ch['std'] for ch in active_channels]
        means = [abs(ch['mean']) for ch in active_channels]
        
        ax1.bar(channels[:32], stds[:32], alpha=0.7, color='blue')
        ax1.set_title(f'Layer {layer_idx + 1}: Channel Standard Deviations')
        ax1.set_xlabel('Channel Index')
        ax1.set_ylabel('Standard Deviation')
        ax1.grid(True, alpha=0.3)
        
        ax2.bar(channels[:32], means[:32], alpha=0.7, color='red')
        ax2.set_title(f'Layer {layer_idx + 1}: Channel Absolute Means')
        ax2.set_xlabel('Channel Index')
        ax2.set_ylabel('|Mean Activation|')
        ax2.grid(True, alpha=0.3)
        
        stats_file = save_path / f'layer_{layer_idx + 1}_statistics_epoch_{epoch}.png'
        stats_fig.savefig(stats_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(stats_fig)
        print(f"    ✓ Saved statistics plot to: {stats_file}")
    
    print(f"\n{'='*60}")
    print("FEATURE MAP VISUALIZATION COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}\n")

def plot_training_curves(train_losses, train_accuracies, test_accuracies, save_path):
    """Plot and save training curves"""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curve
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.set_title('Training Loss Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, train_accuracies, 'g-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, test_accuracies, 'r-', label='Test Accuracy', linewidth=2)
    ax2.set_title('Accuracy Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    
    # Save the plot
    save_file = save_path / 'training_curves.png'
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    return fig

def train_model(model, train_loader, test_loader, num_epochs=30):
    """Train the CNN model"""
    # Setup paths
    img_path = Path('../img')
    img_path.mkdir(exist_ok=True)
    
    checkpoints_path = Path('../checkpoints')
    checkpoints_path.mkdir(exist_ok=True)
    
    # Setup tensorboard
    log_dir = f'runs/mnist_cnn_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logs will be saved to: {log_dir}")
    
    # Test that tensorboard writing works
    writer.add_text('Info/Setup', f'Training CNN for {num_epochs} epochs', 0)
    writer.flush()
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # Training history
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print("Starting training...")
    
    best_test_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total_train += target.size(0)
            correct_train += predicted.eq(target).sum().item()
            
            # Log to tensorboard every 50 batches
            if batch_idx % 50 == 0:
                step = epoch * len(train_loader) + batch_idx
                writer.add_scalar('Loss/Train_Batch', loss.item(), step)
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(train_loader)
        train_acc = 100. * correct_train / total_train
        
        # Testing phase
        model.eval()
        correct_test = 0
        total_test = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total_test += target.size(0)
                correct_test += predicted.eq(target).sum().item()
        
        test_acc = 100. * correct_test / total_test
        
        # Store metrics
        train_losses.append(epoch_loss)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        
        # Log to tensorboard
        writer.add_scalar('Loss/Train_Epoch', epoch_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Test', test_acc, epoch)
        
        # Handle learning rate logging for different PyTorch versions
        try:
            current_lr = scheduler.get_last_lr()[0]
        except:
            current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Flush writer to ensure logs are written
        writer.flush()
        
        # Save checkpoint every 10 epochs and if best model
        if epoch % 10 == 0 or epoch == num_epochs - 1 or test_acc > best_test_acc:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': epoch_loss,
                'train_acc': train_acc,
                'test_acc': test_acc,
                'train_losses': train_losses,
                'train_accuracies': train_accuracies,
                'test_accuracies': test_accuracies
            }
            
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save(checkpoint, checkpoints_path / 'best_model.pth')
                print(f'New best model saved! Test Acc: {test_acc:.2f}%')
            
            if epoch % 10 == 0 or epoch == num_epochs - 1:
                torch.save(checkpoint, checkpoints_path / f'checkpoint_epoch_{epoch}.pth')
        
        # Visualize feature maps only at the final epoch
        if epoch == num_epochs - 1:
            print("Generating feature maps for final epoch...")
            visualize_feature_maps(model, test_loader, writer, epoch, img_path)
            create_comparative_feature_maps(model, test_loader, writer, epoch, img_path)
        
        # Update learning rate
        scheduler.step()
        
        # Print progress every 5 epochs or at the end
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Loss: {epoch_loss:.4f}, '
                  f'Train Acc: {train_acc:.2f}%, '
                  f'Test Acc: {test_acc:.2f}% '
                  f'(Best: {best_test_acc:.2f}%)')
    
    # Plot and save training curves
    curve_fig = plot_training_curves(train_losses, train_accuracies, test_accuracies, img_path)
    writer.add_figure('Training_Curves', curve_fig, num_epochs)
    
    # Save final model
    model_path = img_path / 'mnist_cnn_model_final.pth'
    torch.save(model.state_dict(), model_path)
    
    # Close tensorboard writer
    writer.close()
    
    print(f"\nTraining completed!")
    print(f"Final model saved to: {model_path}")
    print(f"Best model saved to: {checkpoints_path / 'best_model.pth'}")
    print(f"Checkpoints saved to: {checkpoints_path}")
    print(f"Visualizations saved to: {img_path}")
    print(f"TensorBoard logs saved to: {log_dir}")
    print(f"To view TensorBoard: tensorboard --logdir={log_dir}")
    
    return train_losses, train_accuracies, test_accuracies

def create_comparative_feature_maps(model, dataloader, writer, epoch, save_path):
    """Create side-by-side feature map comparisons across 5 different samples"""
    print(f"\nCreating comparative feature maps for 5 samples...")
    
    model.eval()
    
    # Get 5 different samples
    data_iter = iter(dataloader)
    images, labels = next(data_iter)
    
    num_samples = min(5, len(images))
    sample_images = images[:num_samples].to(device)
    sample_labels = labels[:num_samples]
    
    with torch.no_grad():
        feature_maps = model.get_feature_maps(sample_images)
    
    # Create comparative visualizations for each layer
    for layer_idx, features in enumerate(feature_maps):
        print(f"Creating comparative view for Layer {layer_idx + 1}")
        
        # Select 6 most interesting channels
        all_features = features.cpu().numpy()
        channel_variances = []
        
        for ch in range(all_features.shape[1]):
            # Calculate variance across all samples for this channel
            ch_variance = np.var(all_features[:, ch, :, :])
            channel_variances.append((ch, ch_variance))
        
        # Sort by variance and take top 6
        top_channels = sorted(channel_variances, key=lambda x: x[1], reverse=True)[:6]
        
        # Create a large comparison figure
        fig, axes = plt.subplots(6, num_samples, figsize=(4*num_samples, 24))
        fig.suptitle(f'Feature Map Comparison - Layer {layer_idx + 1} (Epoch {epoch})\n'
                    f'Top 6 channels across {num_samples} different samples', fontsize=16)
        
        for row, (ch_idx, variance) in enumerate(top_channels):
            for col in range(num_samples):
                ax = axes[row, col]
                
                # Get feature map for this sample and channel
                fmap = all_features[col, ch_idx, :, :]
                
                # Normalize for better visualization
                if fmap.std() > 1e-6:
                    fmap_norm = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
                else:
                    fmap_norm = fmap
                
                im = ax.imshow(fmap_norm, cmap='viridis')
                
                # Add titles
                if row == 0:
                    ax.set_title(f'Sample {col+1}\n(Label: {sample_labels[col]})', fontsize=12)
                
                if col == 0:
                    ax.text(-0.3, 0.5, f'Ch {ch_idx}\nVar: {variance:.3f}', 
                           transform=ax.transAxes, rotation=90, 
                           va='center', ha='center', fontsize=10)
                
                ax.axis('off')
                
                # Add small colorbar
                if col == num_samples - 1:
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size="5%", pad=0.05)
                    plt.colorbar(im, cax=cax)
        
        plt.tight_layout()
        
        # Save comparative view
        comp_file = save_path / f'comparative_layer_{layer_idx + 1}_epoch_{epoch}.png'
        plt.savefig(comp_file, dpi=150, bbox_inches='tight')
        writer.add_figure(f'Comparative_Maps/Layer_{layer_idx + 1}', fig, epoch)
        plt.close()
        
        print(f"  ✓ Saved comparative view: {comp_file}")

def main():
    """Main training function"""
    print("MNIST CNN Training and Visualization")
    print("=" * 50)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    np.random.seed(42)
    
    # Load data
    print("Loading MNIST subset...")
    train_loader, test_loader = load_mnist_subset(subset_size=2000, batch_size=32)  # Smaller subset for faster training
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    model = MNISTNet().to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Enable optimizations for newer PyTorch versions
    if hasattr(torch, 'compile') and torch.cuda.is_available():
        try:
            model = torch.compile(model)
            print("Model compiled for optimization")
        except:
            print("Model compilation not available, using regular model")
    
    # Train model
    train_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, test_loader, num_epochs=30  # Reduced for faster testing
    )
    
    print(f"\nFinal Results:")
    print(f"Best Training Accuracy: {max(train_accuracies):.2f}%")
    print(f"Best Test Accuracy: {max(test_accuracies):.2f}%")

if __name__ == "__main__":
    main()
