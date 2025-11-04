"""
QUICK FIX: Train with Perceptual Loss (edge/gradient-based) to force visible enhancement
This will make the output visibly different from Bicubic by boosting edges and details
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
import numpy as np
from tqdm import tqdm

BATCH_SIZE = 64  # Larger batches for speed
NUM_EPOCHS = 6  # Just 6 quick epochs to add sharpening
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("="*70)
print("QUICK SHARPEN TRAINING (6 epochs with gradient-boosting loss)")
print("="*70)

# Load model
model = FSRCNN(scale_factor=2, num_channels=1).to(DEVICE)
try:
    ckpt = torch.load('checkpoints/best_model.pth', map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"✅ Loaded pre-trained model")
except:
    print(f"⚠️  Starting fresh")

model.train()

# Load dataset
dataset = UltrasoundSRDataset(r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset")

# Optimizer - only fine-tune last layer more
optimizer = optim.Adam(model.parameters(), lr=1e-5)  # Very low LR

# Loss functions
mse_loss = nn.MSELoss()

def sobel_loss(pred, target):
    """Gradient-based loss: encourage sharpening by penalizing smooth outputs"""
    # Compute gradients using Sobel filters
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(DEVICE)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(DEVICE)
    
    pred_grad_x = F.conv2d(pred, sobel_x, padding=1)
    pred_grad_y = F.conv2d(pred, sobel_y, padding=1)
    
    target_grad_x = F.conv2d(target, sobel_x, padding=1)
    target_grad_y = F.conv2d(target, sobel_y, padding=1)
    
    return torch.mean(torch.abs(pred_grad_x - target_grad_x)) + torch.mean(torch.abs(pred_grad_y - target_grad_y))

print(f"\nTraining for {NUM_EPOCHS} epochs...")
print(f"Dataset size: {len(dataset)}")

for epoch in range(1, NUM_EPOCHS + 1):
    epoch_loss = 0
    count = 0
    
    pbar = tqdm(range(0, len(dataset), BATCH_SIZE), desc=f"Epoch {epoch}")
    
    for start_idx in pbar:
        end_idx = min(start_idx + BATCH_SIZE, len(dataset))
        batch_size = end_idx - start_idx
        
        # Collect batch
        lr_batch_list = []
        hr_batch_list = []
        
        for idx in range(start_idx, end_idx):
            lr_pil, hr_pil = dataset[idx]
            lr_np = np.array(lr_pil, dtype=np.float32) / 255.0
            hr_np = np.array(hr_pil, dtype=np.float32) / 255.0
            lr_batch_list.append(torch.from_numpy(lr_np).unsqueeze(0))
            hr_batch_list.append(torch.from_numpy(hr_np).unsqueeze(0))
        
        # Stack properly: [B, 1, H, W]
        lr_batch = torch.stack(lr_batch_list).to(DEVICE)  # [B, 1, H, W]
        hr_batch = torch.stack(hr_batch_list).to(DEVICE)  # [B, 1, 2H, 2W]
        
        # Forward
        optimizer.zero_grad()
        output = model(lr_batch)
        
        # Combined loss: MSE + Edge sharpening
        loss_mse = mse_loss(output, hr_batch)
        loss_edge = sobel_loss(output, hr_batch) * 0.1  # Weight edge loss
        loss = loss_mse + loss_edge
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * batch_size
        count += batch_size
        pbar.set_postfix({'mse': f'{loss_mse.item():.6f}', 'edge': f'{loss_edge.item():.6f}'})
    
    epoch_loss /= count
    print(f"Epoch {epoch}: Loss={epoch_loss:.6f}")

# Save
torch.save({'epoch': NUM_EPOCHS, 'model_state_dict': model.state_dict()}, 'checkpoints/best_model.pth')
print(f"\n✅ Training complete! Model saved with sharpening boost.")
