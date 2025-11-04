"""
QUICK RETRAIN: Train the FSRCNN model with residual connections for proper enhancement
Only 10 epochs to quickly see if residual learning improves the output
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import numpy as np

# Configuration
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATASET_PATH = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset"
CHECKPOINT_DIR = 'checkpoints'

print("="*70)
print("FSRCNN QUICK RETRAIN with Residual Learning")
print("="*70)
print(f"Device: {DEVICE}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Epochs: {NUM_EPOCHS}")

# Load dataset
print(f"\n📂 Loading dataset from {DATASET_PATH}...")
dataset = UltrasoundSRDataset(DATASET_PATH)
print(f"   Total samples: {len(dataset)}")

# Split into train/val
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(
    dataset, [train_size, val_size], 
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"   Train: {len(train_dataset)}, Val: {len(val_dataset)}")

# Initialize model
print(f"\n🔧 Initializing FSRCNN with residual connections...")
model = FSRCNN(scale_factor=2, num_channels=1).to(DEVICE)

# Load previous weights (transfer learning)
try:
    checkpoint = torch.load(os.path.join(CHECKPOINT_DIR, 'best_model.pth'), map_location=DEVICE, weights_only=False)
    # Load only the convolutional layers, not forward changes
    state_dict = checkpoint['model_state_dict']
    model.load_state_dict(state_dict, strict=False)
    print(f"   ✅ Loaded previous weights for transfer learning")
except:
    print(f"   ℹ️  Starting from scratch")

# Optimizer and loss
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
criterion = nn.MSELoss()

train_losses = []
val_losses = []

# Training loop
print(f"\n🚀 Starting training...")

for epoch in range(1, NUM_EPOCHS + 1):
    # Train
    model.train()
    train_loss = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}")
    for lr_imgs, hr_imgs in pbar:
        # Convert PIL images to tensors
        lr_tensors = []
        hr_tensors = []
        
        for lr_pil, hr_pil in zip(lr_imgs, hr_imgs):
            lr_np = torch.from_numpy(np.array(lr_pil, dtype=np.float32)) / 255.0
            hr_np = torch.from_numpy(np.array(hr_pil, dtype=np.float32)) / 255.0
            lr_tensors.append(lr_np.unsqueeze(0))
            hr_tensors.append(hr_np.unsqueeze(0))
        
        lr_batch = torch.stack(lr_tensors).to(DEVICE)
        hr_batch = torch.stack(hr_tensors).to(DEVICE)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(lr_batch)
        loss = criterion(output, hr_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        pbar.set_postfix({'loss': f'{train_loss/(pbar.n+1):.6f}'})
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)
    
    # Validate
    model.eval()
    val_loss = 0
    
    with torch.no_grad():
        for lr_imgs, hr_imgs in val_loader:
            lr_tensors = []
            hr_tensors = []
            
            for lr_pil, hr_pil in zip(lr_imgs, hr_imgs):
                lr_np = torch.from_numpy(np.array(lr_pil, dtype=np.float32)) / 255.0
                hr_np = torch.from_numpy(np.array(hr_pil, dtype=np.float32)) / 255.0
                lr_tensors.append(lr_np.unsqueeze(0))
                hr_tensors.append(hr_np.unsqueeze(0))
            
            lr_batch = torch.stack(lr_tensors).to(DEVICE)
            hr_batch = torch.stack(hr_tensors).to(DEVICE)
            
            output = model(lr_batch)
            loss = criterion(output, hr_batch)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    
    print(f"Epoch {epoch}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")
    
    # Save checkpoint
    checkpoint_data = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
    }
    torch.save(checkpoint_data, os.path.join(CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth'))
    
    scheduler.step()

# Save best model
best_model_path = os.path.join(CHECKPOINT_DIR, 'best_model_residual.pth')
torch.save(checkpoint_data, best_model_path)
print(f"\n✅ Training complete! Saved: {best_model_path}")

# Plot losses
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Train Loss', marker='o')
plt.plot(val_losses, label='Val Loss', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('FSRCNN Residual Learning - Training History')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('retrain_history.png', dpi=150)
print(f"✅ Saved: retrain_history.png")

print(f"\n📊 Final Results:")
print(f"   Train Loss: {train_losses[-1]:.6f}")
print(f"   Val Loss: {val_losses[-1]:.6f}")
