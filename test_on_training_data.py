"""
Test FSRCNN model on actual training dataset samples
This will show if the model is working on data it was trained on
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
import os

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FSRCNN(scale_factor=2, num_channels=1).to(device)

checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"✅ Model loaded on {device}")

# Load dataset
dataset_path = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset"
dataset = UltrasoundSRDataset(dataset_path)

print(f"📊 Dataset size: {len(dataset)}")

# Test on multiple samples
fig, axes = plt.subplots(4, 4, figsize=(14, 14))

for idx in range(min(16, len(dataset))):
    lr_pil, hr_pil = dataset[idx]
    
    # Convert PIL images to tensors
    lr_np = np.array(lr_pil, dtype=np.float32) / 255.0
    hr_np = np.array(hr_pil, dtype=np.float32) / 255.0
    
    # Forward pass
    lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(lr_tensor)
    
    # Convert output to numpy
    out_np = output.squeeze().cpu().numpy()
    
    # Display
    if idx < 4:
        ax = axes[0, idx]
        ax.imshow(lr_np, cmap='gray')
        ax.set_title(f'LR #{idx}')
        ax.axis('off')
    elif idx < 8:
        ax = axes[1, idx-4]
        ax.imshow(hr_np, cmap='gray')
        ax.set_title(f'HR (GT) #{idx-4}')
        ax.axis('off')
    elif idx < 12:
        ax = axes[2, idx-8]
        ax.imshow(out_np, cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'FSRCNN Output #{idx-8}')
        ax.axis('off')
    else:
        ax = axes[3, idx-12]
        diff = np.abs(out_np - hr_np)
        ax.imshow(diff, cmap='hot')
        ax.set_title(f'|Output - GT| #{idx-12}')
        ax.axis('off')
    
    # Calculate PSNR for this sample
    mse = np.mean((out_np - hr_np) ** 2)
    psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
    
    print(f"Sample {idx}: MSE={mse:.4f}, PSNR={psnr:.2f} dB")

plt.tight_layout()
plt.savefig('training_data_test.png', dpi=150, bbox_inches='tight')
print("\n✅ Saved: training_data_test.png")

# Calculate stats on a larger batch
print("\n" + "="*60)
print("Testing on full validation set...")
print("="*60)

total_mse = 0
total_psnr = 0
num_samples = min(100, len(dataset))

for idx in range(num_samples):
    lr_pil, hr_pil = dataset[idx]
    
    # Convert PIL images to tensors
    lr_np = np.array(lr_pil, dtype=np.float32) / 255.0
    hr_np = np.array(hr_pil, dtype=np.float32) / 255.0
    
    lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(lr_tensor)
    
    out_np = output.squeeze().cpu().numpy()
    
    mse = np.mean((out_np - hr_np) ** 2)
    psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
    
    total_mse += mse
    total_psnr += psnr

avg_mse = total_mse / num_samples
avg_psnr = total_psnr / num_samples

print(f"\nAverage over {num_samples} samples:")
print(f"  MSE: {avg_mse:.4f}")
print(f"  PSNR: {avg_psnr:.2f} dB")

if avg_psnr < 25:
    print("\n⚠️  WARNING: Model PSNR is low!")
    print("    This suggests the model may not be learning proper enhancement.")
    print("    Possible issues:")
    print("    1. Training data might be misaligned (LR ≠ downsampled HR)")
    print("    2. Training might need more epochs")
    print("    3. Learning rate might be too low")
else:
    print("\n✅ Model appears to be learning properly!")
