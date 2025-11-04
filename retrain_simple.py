"""
SIMPLIFIED QUICK RETRAIN: Train FSRCNN with residual learning
Using simpler data loading
"""

import torch
import torch.nn as nn
import torch.optim as optim
from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
import numpy as np
from tqdm import tqdm
import os

BATCH_SIZE = 32  # Larger batch
NUM_EPOCHS = 12
LEARNING_RATE = 1e-4  # Lower LR for fine-tuning
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATASET_PATH = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset"

print("="*70)
print("FSRCNN RETRAIN WITH RESIDUAL LEARNING")
print("="*70)

# Load dataset
print(f"Loading dataset...")
dataset = UltrasoundSRDataset(DATASET_PATH)

# Initialize model with residual connections
print(f"Loading FSRCNN model...")
model = FSRCNN(scale_factor=2, num_channels=1).to(DEVICE)

# Load previous weights
try:
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    print(f"✅ Transferred weights from previous training")
except Exception as e:
    print(f"⚠️  Starting from scratch: {e}")

model.train()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()

train_losses = []

# Simple training loop (no validation split)
print(f"\n🚀 Training for {NUM_EPOCHS} epochs...")
print(f"Dataset size: {len(dataset)}")

for epoch in range(1, NUM_EPOCHS + 1):
    epoch_loss = 0
    count = 0
    
    # Manually iterate through dataset in batches
    pbar = tqdm(range(0, len(dataset), BATCH_SIZE), desc=f"Epoch {epoch}")
    
    for start_idx in pbar:
        end_idx = min(start_idx + BATCH_SIZE, len(dataset))
        batch_size = end_idx - start_idx
        
        # Collect batch
        lr_batch_list = []
        hr_batch_list = []
        
        for idx in range(start_idx, end_idx):
            lr_pil, hr_pil = dataset[idx]
            
            # Convert PIL to tensor
            lr_np = np.array(lr_pil, dtype=np.float32) / 255.0
            hr_np = np.array(hr_pil, dtype=np.float32) / 255.0
            
            lr_batch_list.append(torch.from_numpy(lr_np).unsqueeze(0))
            hr_batch_list.append(torch.from_numpy(hr_np).unsqueeze(0))
        
        lr_batch = torch.stack(lr_batch_list).to(DEVICE)  # [B, 1, H, W]
        hr_batch = torch.stack(hr_batch_list).to(DEVICE)  # [B, 1, 2H, 2W]
        
        # Forward pass
        optimizer.zero_grad()
        output = model(lr_batch)
        loss = criterion(output, hr_batch)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += loss.item() * batch_size
        count += batch_size
        
        pbar.set_postfix({'loss': f'{epoch_loss/count:.6f}'})
    
    epoch_loss /= count
    train_losses.append(epoch_loss)
    
    print(f"Epoch {epoch}: Loss={epoch_loss:.6f}")
    
    # Save checkpoint every 5 epochs
    if epoch % 5 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'train_losses': train_losses,
        }, f'checkpoints/checkpoint_residual_epoch_{epoch}.pth')
        print(f"   ✅ Saved checkpoint")

# Save final model
torch.save({
    'epoch': NUM_EPOCHS,
    'model_state_dict': model.state_dict(),
    'train_losses': train_losses,
}, 'checkpoints/best_model.pth')

print(f"\n✅ Training complete!")
print(f"Final loss: {train_losses[-1]:.6f}")
print(f"Saved to: checkpoints/best_model.pth")
