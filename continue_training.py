"""
Continue training FSRCNN with additional data
This loads your existing trained model and fine-tunes it with new data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
from train_fsrcnn import FSRCNNTrainer

def continue_training():
    """Continue training from existing checkpoint with new/additional data"""
    
    # Configuration
    BATCH_SIZE = 16
    NUM_ADDITIONAL_EPOCHS = 20  # Train for 20 more epochs
    SCALE_FACTOR = 2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 60)
    print("🔄 CONTINUING TRAINING WITH ADDITIONAL DATA")
    print("=" * 60)
    
    # Add your new dataset ZIP files here
    zip_paths = [
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (1).zip",
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (2).zip",
        # Add new datasets here:
        # r"C:\path\to\new_dataset.zip",
    ]
    
    # Load data
    transform = transforms.ToTensor()
    dataset = UltrasoundSRDataset(zip_paths, upscale_factor=SCALE_FACTOR, transform=transform)
    print(f"📊 Total images (including new data): {len(dataset)}")
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4 if DEVICE == 'cuda' else 0,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=4 if DEVICE == 'cuda' else 0,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    # Create model
    model = FSRCNN(scale_factor=SCALE_FACTOR, num_channels=1)
    
    # Load existing checkpoint
    checkpoint_path = 'checkpoints/best_model.pth'
    print(f"\n📥 Loading existing model from: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded model with PSNR: {checkpoint['psnr']:.2f} dB")
        starting_epoch = checkpoint.get('epoch', 0) + 1
    except FileNotFoundError:
        print("⚠️  No existing model found. Starting from scratch...")
        starting_epoch = 0
    
    # Create trainer
    trainer = FSRCNNTrainer(model, train_loader, val_loader, device=DEVICE)
    
    # If loading from checkpoint, restore optimizer state
    if starting_epoch > 0:
        try:
            trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            trainer.train_losses = checkpoint.get('train_losses', [])
            trainer.val_losses = checkpoint.get('val_losses', [])
            trainer.psnr_history = checkpoint.get('psnr_history', [])
            print(f"✅ Resumed training from epoch {starting_epoch}")
        except:
            print("⚠️  Could not restore optimizer state, starting fresh optimization")
    
    # Continue training
    print(f"\n🚀 Continuing training for {NUM_ADDITIONAL_EPOCHS} more epochs...")
    print(f"   Starting from epoch: {starting_epoch}")
    print(f"   Total epochs after completion: {starting_epoch + NUM_ADDITIONAL_EPOCHS}")
    
    import time
    time.sleep(3)
    
    trainer.train(num_epochs=NUM_ADDITIONAL_EPOCHS, save_dir='checkpoints_continued')
    
    print("\n✅ Continued training complete!")
    print(f"   New checkpoints saved in: checkpoints_continued/")
    print(f"   You can use the updated model for inference")


if __name__ == "__main__":
    continue_training()
