import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
from tqdm import tqdm
import time
import psutil
try:
    import GPUtil
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
from torchvision import transforms


def print_system_info():
    """Print system information including GPU details"""
    print("=" * 60)
    print("🖥️  SYSTEM INFORMATION")
    print("=" * 60)
    
    # CPU Info
    print(f"CPU: {psutil.cpu_count()} cores")
    print(f"RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    
    # GPU Info
    if torch.cuda.is_available():
        print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch CUDA: {torch.cuda.is_available()}")
    else:
        print("⚠️  No CUDA GPU detected - using CPU only")
    
    print("=" * 60)
    print()


def estimate_training_time(num_batches, num_epochs, device):
    """Estimate training time based on device and data size"""
    if device == 'cuda':
        # GPU estimates (seconds per batch)
        batch_time = 0.1  # ~100ms per batch on modern GPU
    else:
        # CPU estimates (slower)
        batch_time = 0.5  # ~500ms per batch on CPU
    
    total_batches = num_batches * num_epochs
    total_seconds = total_batches * batch_time
    
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    
    print("⏱️  TRAINING TIME ESTIMATE")
    print("=" * 60)
    print(f"Estimated time per batch: {batch_time:.1f}s")
    print(f"Total batches: {total_batches:,}")
    if hours > 0:
        print(f"🕐 Estimated training time: {hours}h {minutes}m")
    else:
        print(f"🕐 Estimated training time: {minutes}m")
    print("(This is an estimate - actual time may vary)")
    print("=" * 60)
    print()


class FSRCNNTrainer:
    def __init__(self, model, train_loader, val_loader=None, device='cpu'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss function - Mean Squared Error is common for SR
        self.criterion = nn.MSELoss()
        
        # Optimizer - Adam with learning rate scheduling
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.psnr_history = []
        
        # Performance tracking
        self.start_time = None
        self.epoch_times = []
        
    def calculate_psnr(self, img1, img2, max_val=1.0):
        """Calculate Peak Signal-to-Noise Ratio"""
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
        return psnr.item()
    
    def train_epoch(self):
        """Train for one epoch with detailed progress tracking"""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        # Progress bar for training
        pbar = tqdm(self.train_loader, desc="🚀 Training", leave=False, 
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]')
        
        for batch_idx, (lr_images, hr_images) in enumerate(pbar):
            batch_start_time = time.time()
            
            lr_images = lr_images.to(self.device, non_blocking=True)
            hr_images = hr_images.to(self.device, non_blocking=True)
            
            # Forward pass
            self.optimizer.zero_grad()
            sr_images = self.model(lr_images)
            
            # Calculate loss
            loss = self.criterion(sr_images, hr_images)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            # Calculate batch time
            batch_time = time.time() - batch_start_time
            
            # Update progress bar with GPU memory info
            gpu_mem = ""
            if torch.cuda.is_available():
                gpu_mem = f"GPU: {torch.cuda.memory_reserved(0)/1024**3:.1f}GB"
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.6f}', 
                'Batch_Time': f'{batch_time:.2f}s',
                'GPU_Mem': gpu_mem
            })
        
        return epoch_loss / num_batches
    
    def validate_epoch(self):
        """Validate for one epoch with progress bar"""
        if self.val_loader is None:
            return 0.0, 0.0
            
        self.model.eval()
        epoch_loss = 0.0
        epoch_psnr = 0.0
        num_batches = 0
        
        # Progress bar for validation
        pbar = tqdm(self.val_loader, desc="Validating", leave=False)
        
        with torch.no_grad():
            for lr_images, hr_images in pbar:
                lr_images = lr_images.to(self.device)
                hr_images = hr_images.to(self.device)
                
                # Forward pass
                sr_images = self.model(lr_images)
                
                # Calculate loss and PSNR
                loss = self.criterion(sr_images, hr_images)
                psnr = self.calculate_psnr(sr_images, hr_images)
                
                epoch_loss += loss.item()
                epoch_psnr += psnr
                num_batches += 1
                
                # Update progress bar
                pbar.set_postfix({'Val Loss': f'{loss.item():.6f}', 'PSNR': f'{psnr:.2f}dB'})
        
        return epoch_loss / num_batches, epoch_psnr / num_batches
    
    def train(self, num_epochs, save_dir='checkpoints'):
        """Main training loop with progress tracking"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Print GPU info
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🚀 GPU Detected: {gpu_name} ({gpu_memory:.1f} GB)")
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        best_psnr = 0.0
        start_time = time.time()
        
        # Main epoch progress bar
        epoch_pbar = tqdm(range(num_epochs), desc="Overall Progress")
        
        for epoch in epoch_pbar:
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_psnr = self.validate_epoch()
            self.val_losses.append(val_loss)
            self.psnr_history.append(val_psnr)
            
            # Update learning rate
            self.scheduler.step()
            
            # Calculate time estimates
            epoch_time = time.time() - epoch_start
            elapsed_time = time.time() - start_time
            avg_epoch_time = elapsed_time / (epoch + 1)
            eta = avg_epoch_time * (num_epochs - epoch - 1)
            
            # Update main progress bar
            current_lr = self.optimizer.param_groups[0]['lr']
            progress_info = {
                'Loss': f'{train_loss:.4f}',
                'PSNR': f'{val_psnr:.1f}dB' if self.val_loader else 'N/A',
                'LR': f'{current_lr:.1e}',
                'ETA': f'{eta/60:.1f}min'
            }
            epoch_pbar.set_postfix(progress_info)
            
            # Print detailed epoch results
            print(f"\n📊 Epoch {epoch+1}/{num_epochs} Summary:")
            print(f"   Train Loss: {train_loss:.6f}")
            if self.val_loader is not None:
                print(f"   Val Loss: {val_loss:.6f}, Val PSNR: {val_psnr:.2f} dB")
            print(f"   Learning Rate: {current_lr:.2e}")
            print(f"   Epoch Time: {epoch_time:.1f}s, ETA: {eta/60:.1f} min")
            
            # Save best model
            if val_psnr > best_psnr and self.val_loader is not None:
                best_psnr = val_psnr
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pth'), epoch, val_psnr)
                print(f"   🎉 New best model saved! PSNR: {best_psnr:.2f} dB")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
                self.save_checkpoint(checkpoint_path, epoch, val_psnr)
                print(f"   💾 Checkpoint saved: {checkpoint_path}")
        
        total_time = time.time() - start_time
        print(f"\n🎯 Training completed!")
        print(f"   Total time: {total_time/60:.1f} minutes")
        print(f"   Best PSNR: {best_psnr:.2f} dB")
        print(f"   Final model saved in: {save_dir}")
    
    def save_checkpoint(self, path, epoch, psnr):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'psnr_history': self.psnr_history,
            'psnr': psnr
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.psnr_history = checkpoint['psnr_history']
        return checkpoint['epoch'], checkpoint['psnr']
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot losses
        ax1.plot(self.train_losses, label='Train Loss', color='blue')
        if self.val_losses and any(loss > 0 for loss in self.val_losses):
            ax1.plot(self.val_losses, label='Val Loss', color='red')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot PSNR
        if self.psnr_history and any(psnr > 0 for psnr in self.psnr_history):
            ax2.plot(self.psnr_history, label='PSNR', color='green')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('PSNR (dB)')
            ax2.set_title('Validation PSNR')
            ax2.legend()
            ax2.grid(True)
        
        plt.tight_layout()
        plt.show()


def main():
    """Main training function"""
    
    # GPU Configuration - Optimize for your GPU
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Optimized Configuration for GPU training
    if DEVICE == 'cuda':
        BATCH_SIZE = 16  # Larger batch size for GPU
        NUM_WORKERS = 4  # Parallel data loading
        print(f"🚀 GPU Training Mode Activated!")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        BATCH_SIZE = 4   # Smaller batch for CPU
        NUM_WORKERS = 0  # No parallel loading on CPU
        print(f"💻 CPU Training Mode")
    
    NUM_EPOCHS = 50
    SCALE_FACTOR = 2
    
    print(f"📋 Training Configuration:")
    print(f"   Device: {DEVICE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Epochs: {NUM_EPOCHS}")
    
    # Data paths
    zip_paths = [
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (1).zip",
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (2).zip"
    ]
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Add normalization if needed
        # transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Create dataset
    dataset = UltrasoundSRDataset(zip_paths, upscale_factor=SCALE_FACTOR, transform=transform)
    print(f"Total images: {len(dataset)}")
    
    # Split dataset (80% train, 20% validation)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create data loaders with optimized settings
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    model = FSRCNN(scale_factor=SCALE_FACTOR, num_channels=1)
    
    # Estimate training time
    estimate_training_time(len(train_loader), NUM_EPOCHS, DEVICE)
    
    # Create trainer
    trainer = FSRCNNTrainer(model, train_loader, val_loader, device=DEVICE)
    
    # Start training
    print("🚀 Starting training in 3 seconds...")
    time.sleep(3)
    trainer.train(num_epochs=NUM_EPOCHS)
    
    # Plot training history
    trainer.plot_training_history()


if __name__ == "__main__":
    main()