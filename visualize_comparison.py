"""
Detailed comparison visualization between LR, Bicubic, and FSRCNN outputs
Shows histograms and statistics to identify differences
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Load the output images
lr_img = Image.open('lr_input.png').convert('L')
bicubic_img = Image.open('bicubic_output.png').convert('L')
fsrcnn_img = Image.open('enhanced_output.png').convert('L')

# Convert to numpy arrays
lr_arr = np.array(lr_img, dtype=np.float32)
bicubic_arr = np.array(bicubic_img, dtype=np.float32)
fsrcnn_arr = np.array(fsrcnn_img, dtype=np.float32)

print(f"LR shape: {lr_arr.shape}, range: [{lr_arr.min():.0f}, {lr_arr.max():.0f}]")
print(f"Bicubic shape: {bicubic_arr.shape}, range: [{bicubic_arr.min():.0f}, {bicubic_arr.max():.0f}]")
print(f"FSRCNN shape: {fsrcnn_arr.shape}, range: [{fsrcnn_arr.min():.0f}, {fsrcnn_arr.max():.0f}]")

# Calculate differences
bicubic_diff = np.abs(fsrcnn_arr - bicubic_arr)
fsrcnn_mean_diff = np.mean(bicubic_diff)

print(f"\nMean absolute difference (FSRCNN vs Bicubic): {fsrcnn_mean_diff:.2f} pixel values")
print(f"Max difference: {bicubic_diff.max():.2f}")
print(f"Std of difference: {bicubic_diff.std():.2f}")

# Create detailed comparison figure
fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.3)

# Row 1: Images
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(lr_arr, cmap='gray')
ax1.set_title('LR Input', fontsize=12, fontweight='bold')
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(bicubic_arr, cmap='gray')
ax2.set_title('Bicubic Upscale', fontsize=12, fontweight='bold')
ax2.axis('off')

ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(fsrcnn_arr, cmap='gray')
ax3.set_title('FSRCNN Enhanced', fontsize=12, fontweight='bold')
ax3.axis('off')

ax4 = fig.add_subplot(gs[0, 3])
diff_viz = (bicubic_diff / bicubic_diff.max() * 255).astype(np.uint8)
ax4.imshow(diff_viz, cmap='hot')
ax4.set_title(f'Difference Map\n(Mean: {fsrcnn_mean_diff:.2f})', fontsize=12, fontweight='bold')
ax4.axis('off')
cbar = plt.colorbar(ax4.images[0], ax=ax4, fraction=0.046, pad=0.04)

# Row 2: Histograms
ax5 = fig.add_subplot(gs[1, :2])
ax5.hist(lr_arr.flatten(), bins=50, alpha=0.5, label='LR', color='blue')
ax5.hist(bicubic_arr.flatten(), bins=50, alpha=0.5, label='Bicubic', color='green')
ax5.hist(fsrcnn_arr.flatten(), bins=50, alpha=0.5, label='FSRCNN', color='red')
ax5.set_xlabel('Pixel Value')
ax5.set_ylabel('Frequency')
ax5.set_title('Pixel Value Distributions')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Difference histogram
ax6 = fig.add_subplot(gs[1, 2:])
ax6.hist(bicubic_diff.flatten(), bins=50, color='purple', alpha=0.7)
ax6.set_xlabel('Absolute Difference')
ax6.set_ylabel('Frequency')
ax6.set_title('FSRCNN vs Bicubic Absolute Differences')
ax6.grid(True, alpha=0.3)

# Row 3: Statistics
ax7 = fig.add_subplot(gs[2, :])
ax7.axis('off')

stats_text = f"""
STATISTICS:

LR Input:
  - Size: {lr_arr.shape}
  - Mean: {lr_arr.mean():.2f}, Std: {lr_arr.std():.2f}
  - Min: {lr_arr.min():.0f}, Max: {lr_arr.max():.0f}

Bicubic Upscale (baseline):
  - Size: {bicubic_arr.shape}
  - Mean: {bicubic_arr.mean():.2f}, Std: {bicubic_arr.std():.2f}
  - Min: {bicubic_arr.min():.0f}, Max: {bicubic_arr.max():.0f}

FSRCNN Enhanced:
  - Size: {fsrcnn_arr.shape}
  - Mean: {fsrcnn_arr.mean():.2f}, Std: {fsrcnn_arr.std():.2f}
  - Min: {fsrcnn_arr.min():.0f}, Max: {fsrcnn_arr.max():.0f}

Comparison (FSRCNN vs Bicubic):
  - Mean Absolute Difference: {fsrcnn_mean_diff:.2f} pixel values
  - Max Difference: {bicubic_diff.max():.2f}
  - Std of Difference: {bicubic_diff.std():.2f}
  - Percentage of pixels with difference > 10: {(bicubic_diff > 10).sum() / bicubic_diff.size * 100:.1f}%
  - Percentage of pixels with difference > 5: {(bicubic_diff > 5).sum() / bicubic_diff.size * 100:.1f}%
"""

ax7.text(0.05, 0.95, stats_text, transform=ax7.transAxes, fontsize=11,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('FSRCNN Enhancement Analysis', fontsize=16, fontweight='bold', y=0.995)
plt.savefig('comparison_analysis.png', dpi=150, bbox_inches='tight')
print("\n✅ Saved: comparison_analysis.png")

# Show high-difference regions
fig2, axes = plt.subplots(1, 3, figsize=(15, 5))

# Find regions with highest differences
threshold = np.percentile(bicubic_diff, 95)
high_diff_mask = bicubic_diff > threshold

axes[0].imshow(lr_arr, cmap='gray')
axes[0].set_title('LR Input')
axes[0].axis('off')

axes[1].imshow(fsrcnn_arr, cmap='gray')
highlight = np.zeros_like(fsrcnn_arr)
highlight[high_diff_mask] = 1
axes[1].contour(highlight, colors='red', linewidths=1)
axes[1].set_title(f'FSRCNN (High-diff regions in red)\nThreshold: {threshold:.2f}')
axes[1].axis('off')

axes[2].imshow(diff_viz, cmap='hot')
axes[2].set_title('Difference Magnitude')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('high_difference_regions.png', dpi=150, bbox_inches='tight')
print("✅ Saved: high_difference_regions.png")

print("\n📊 Analysis complete!")
