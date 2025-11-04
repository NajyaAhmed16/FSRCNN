"""
FIX for FSRCNN: Add proper output normalization
The model outputs values outside [0,1] - we need to normalize them
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from fsrcnn_model import FSRCNN

print("Testing FSRCNN output normalization fix...")

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FSRCNN(scale_factor=2, num_channels=1).to(device)

checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load test image
original = Image.open('Patient00305_Plane6_1_of_3.png').convert('L')
lr_size = (original.width // 2, original.height // 2)
lr_image = original.resize(lr_size, Image.BICUBIC)
lr_np = np.array(lr_image, dtype=np.float32) / 255.0

# Test different normalization strategies
print(f"\nOriginal LR range: [{lr_np.min():.4f}, {lr_np.max():.4f}]")

lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)

with torch.no_grad():
    raw_output = model(lr_tensor)

raw_np = raw_output.squeeze().cpu().numpy()
print(f"Raw model output range: [{raw_np.min():.4f}, {raw_np.max():.4f}]")

# Strategy 1: Simple clipping
clipped = np.clip(raw_np, 0, 1)
print(f"\nStrategy 1 (Clip [0,1]): [{clipped.min():.4f}, {clipped.max():.4f}]")

# Strategy 2: Min-Max normalization
min_val = raw_np.min()
max_val = raw_np.max()
normalized = (raw_np - min_val) / (max_val - min_val + 1e-8)
print(f"Strategy 2 (Min-Max norm): [{normalized.min():.4f}, {normalized.max():.4f}]")

# Strategy 3: Sigmoid normalization
sigmoid_norm = 1 / (1 + np.exp(-raw_np))
print(f"Strategy 3 (Sigmoid): [{sigmoid_norm.min():.4f}, {sigmoid_norm.max():.4f}]")

# Strategy 4: Tanh normalization
tanh_norm = (np.tanh(raw_np) + 1) / 2
print(f"Strategy 4 (Tanh): [{tanh_norm.min():.4f}, {tanh_norm.max():.4f}]")

# Compare with bicubic
bicubic_np = np.array(lr_image.resize((lr_image.width*2, lr_image.height*2), Image.BICUBIC), dtype=np.float32) / 255.0
print(f"\nBicubic baseline range: [{bicubic_np.min():.4f}, {bicubic_np.max():.4f}]")

# Calculate differences for each strategy
print("\nDifferences from Bicubic:")
for name, output in [
    ("Raw (clipped)", clipped),
    ("Min-Max", normalized),
    ("Sigmoid", sigmoid_norm),
    ("Tanh", tanh_norm)
]:
    diff = np.abs(output - bicubic_np)
    print(f"  {name}: mean={diff.mean():.6f}, max={diff.max():.6f}, std={diff.std():.6f}")

print("\n✅ DIAGNOSIS COMPLETE")
print("\nRECOMMENDATION:")
print("The model outputs unconstrained values. When clipped, it looks similar to Bicubic.")
print("This is likely because:")
print("1. Model learned to output residuals (small adjustments)")
print("2. Or training data had similar statistics to Bicubic upscaling")
print("\nFIX: Add output normalization layer to model (Tanh or Sigmoid)")
