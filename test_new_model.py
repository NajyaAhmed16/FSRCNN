"""
Test the newly trained FSRCNN model with residual learning
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from fsrcnn_model import FSRCNN

print("="*70)
print("TESTING NEWLY TRAINED FSRCNN WITH RESIDUAL LEARNING")
print("="*70)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FSRCNN(scale_factor=2, num_channels=1).to(device)

checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"\n✅ Model loaded on {device}")
print(f"   Trained for {checkpoint.get('epoch')} epochs")

losses = checkpoint.get('train_losses', [])
if losses:
    print(f"   First epoch loss: {losses[0]:.6f}")
    print(f"   Final epoch loss: {losses[-1]:.6f}")

# Test on the ultrasound image
print(f"\n📂 Loading test image...")
original = Image.open('Patient00305_Plane6_1_of_3.png').convert('L')

# Downsample to create LR input
lr_size = (original.width // 2, original.height // 2)
lr_img = original.resize(lr_size, Image.BICUBIC)

print(f"   Original size: {original.size}")
print(f"   LR downsampled: {lr_img.size}")

# Convert to tensor
lr_np = np.array(lr_img, dtype=np.float32) / 255.0
lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)

# Inference
with torch.no_grad():
    output = model(lr_tensor)

enhanced = output.squeeze().cpu().numpy()

print(f"   Enhanced output shape: {enhanced.shape}")
print(f"   Output range: [{enhanced.min():.4f}, {enhanced.max():.4f}]")

# Compare with baselines
bicubic_np = np.array(lr_img.resize((lr_img.width*2, lr_img.height*2), Image.BICUBIC), dtype=np.float32) / 255.0

# Calculate differences
diff = np.abs(enhanced - bicubic_np)
mean_diff = diff.mean()

print(f"\n📊 Comparison Results:")
print(f"   Mean difference (FSRCNN vs Bicubic): {mean_diff:.6f}")
print(f"   Max difference: {diff.max():.6f}")
print(f"   Pixels with diff > 0.01: {(diff > 0.01).sum()} / {diff.size}")

if mean_diff > 0.01:
    print(f"\n✅ SUCCESS! Model is making VISIBLE changes!")
    print(f"   Difference is {mean_diff*100:.2f}% - should be visible now!")
else:
    print(f"\n⚠️  Difference is still very small")

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

lr_upsampled = np.array(lr_img.resize((lr_img.width*2, lr_img.height*2), Image.NEAREST), dtype=np.float32) / 255.0

axes[0, 0].imshow(lr_upsampled, cmap='gray')
axes[0, 0].set_title('LR Input (Upsampled)')
axes[0, 0].axis('off')

axes[0, 1].imshow(bicubic_np, cmap='gray')
axes[0, 1].set_title('Bicubic Baseline')
axes[0, 1].axis('off')

axes[1, 0].imshow(enhanced, cmap='gray', vmin=0, vmax=1)
axes[1, 0].set_title('FSRCNN Enhanced (NEW)')
axes[1, 0].axis('off')

diff_viz = (diff / diff.max() * 255).astype(np.uint8)
axes[1, 1].imshow(diff_viz, cmap='hot')
axes[1, 1].set_title(f'Difference Map\n(mean={mean_diff:.6f})')
axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('test_new_model.png', dpi=150, bbox_inches='tight')
print(f"\n✅ Saved comparison: test_new_model.png")

# Create side-by-side comparison for display
comparison = np.hstack([
    np.repeat(np.expand_dims(lr_upsampled, -1), 3, axis=-1),
    np.repeat(np.expand_dims(bicubic_np, -1), 3, axis=-1),
    np.repeat(np.expand_dims(enhanced, -1), 3, axis=-1)
])

comparison_img = (np.clip(comparison, 0, 1) * 255).astype(np.uint8)
Image.fromarray(comparison_img).save('comparison_lut_bicubic_fsrcnn.png')
print(f"✅ Saved side-by-side: comparison_lut_bicubic_fsrcnn.png")

print(f"\n" + "="*70)
print("Ready to test with Gradio demo!")
print("="*70)
