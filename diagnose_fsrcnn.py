"""
Comprehensive diagnostics to find why FSRCNN outputs look identical to input
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from fsrcnn_model import FSRCNN

print("="*70)
print("FSRCNN DIAGNOSTIC TEST")
print("="*70)

# 1. Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FSRCNN(scale_factor=2, num_channels=1).to(device)

checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"\n✅ Model loaded on {device}")
print(f"   Parameters: {sum(p.numel() for p in model.parameters())}")

# 2. Test with known image
test_image_path = "Patient00305_Plane6_1_of_3.png"
print(f"\n📂 Loading test image: {test_image_path}")

try:
    original = Image.open(test_image_path).convert('L')
    print(f"   Original size: {original.size}")
    original_np = np.array(original, dtype=np.float32) / 255.0
    
    # Test 1: Direct model input (no downsampling)
    print(f"\n🧪 TEST 1: Direct model input (original size)")
    print(f"   Input shape: {original_np.shape}")
    
    input_tensor = torch.from_numpy(original_np).unsqueeze(0).unsqueeze(0).to(device)
    print(f"   Tensor shape: {input_tensor.shape}")
    
    with torch.no_grad():
        output1 = model(input_tensor)
    
    output1_np = output1.squeeze().cpu().numpy()
    print(f"   Output shape: {output1_np.shape}")
    print(f"   Output range: [{output1_np.min():.4f}, {output1_np.max():.4f}]")
    
    # ❌ ERROR: Output is 2x larger (2274, 1574) while input is (787, 1137)
    print(f"   ❌ ISSUE: Output is 2x size (upscaled) while comparing to original size!")
    print(f"   Cannot compare directly - shapes don't match")
    diff1 = None
    if diff1 is not None:
        print(f"   Mean diff: {diff1.mean():.6f}")
        print(f"   Max diff: {diff1.max():.6f}")
        print(f"   Pixels changed: {(diff1 > 0.01).sum()} / {diff1.size}")
    else:
        print(f"   Skipped (shapes don't match)")
    
    # Test 2: Downsampled then upsampled (as intended)
    print(f"\n🧪 TEST 2: Downsampled → Enhanced (as intended)")
    
    lr_size = (original.width // 2, original.height // 2)
    lr_image = original.resize(lr_size, Image.BICUBIC)
    lr_np = np.array(lr_image, dtype=np.float32) / 255.0
    
    print(f"   LR size: {lr_image.size}")
    print(f"   LR shape: {lr_np.shape}")
    
    lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output2 = model(lr_tensor)
    
    output2_np = output2.squeeze().cpu().numpy()
    print(f"   Enhanced shape: {output2_np.shape}")
    print(f"   Enhanced range: [{output2_np.min():.4f}, {output2_np.max():.4f}]")
    
    # Compare with bicubic
    bicubic_np = np.array(lr_image.resize((lr_image.width*2, lr_image.height*2), Image.BICUBIC), dtype=np.float32) / 255.0
    
    diff2 = np.abs(output2_np - bicubic_np)
    print(f"   Mean diff (vs Bicubic): {diff2.mean():.6f}")
    print(f"   Max diff (vs Bicubic): {diff2.max():.6f}")
    print(f"   Pixels changed: {(diff2 > 0.01).sum()} / {diff2.size}")
    
    # Test 3: Model weights check
    print(f"\n🧪 TEST 3: Model weights analysis")
    
    total_params = 0
    zero_params = 0
    
    for name, param in model.named_parameters():
        total = param.numel()
        zeros = (param == 0).sum().item()
        total_params += total
        zero_params += zeros
        
        if total > 0:
            zero_pct = zeros / total * 100
            grad_mean = param.grad.mean().item() if param.grad is not None else 0
            print(f"   {name}: shape={list(param.shape)}, zeros={zero_pct:.1f}%, mean={param.mean():.6f}, std={param.std():.6f}")
    
    print(f"   Total parameters: {total_params}")
    print(f"   Zero parameters: {zero_params} ({zero_params/total_params*100:.2f}%)")
    
    if zero_params > total_params * 0.5:
        print(f"   ⚠️  WARNING: Model has {zero_params/total_params*100:.1f}% zero weights - model may not be properly trained!")
    
    # Test 4: Gradient flow check
    print(f"\n🧪 TEST 4: Model architecture check")
    
    print(f"   Model layers:")
    for i, (name, module) in enumerate(model.named_modules()):
        if name:
            print(f"      {name}: {module}")
    
    # Test 5: Visual output
    print(f"\n🧪 TEST 5: Creating visualization")
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    
    # Row 1: Original tests
    axes[0, 0].imshow(original_np, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(output1_np, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('Direct Model Output')
    axes[0, 1].axis('off')
    
    diff1_viz = (diff1 / diff1.max() * 255).astype(np.uint8)
    axes[0, 2].imshow(diff1_viz, cmap='hot')
    axes[0, 2].set_title(f'Difference (mean={diff1.mean():.6f})')
    axes[0, 2].axis('off')
    
    # Row 2: Downsampled flow
    axes[1, 0].imshow(lr_np, cmap='gray')
    axes[1, 0].set_title('Downsampled LR')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(output2_np, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title('FSRCNN Enhanced')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(bicubic_np, cmap='gray')
    axes[1, 2].set_title('Bicubic Baseline')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('diagnostic_output.png', dpi=150, bbox_inches='tight')
    print(f"   ✅ Saved: diagnostic_output.png")
    
    # Test 6: Random input test
    print(f"\n🧪 TEST 6: Random noise input test")
    
    random_input = np.random.rand(512, 512).astype(np.float32)
    random_tensor = torch.from_numpy(random_input).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        random_output = model(random_tensor)
    
    random_output_np = random_output.squeeze().cpu().numpy()
    
    print(f"   Random input range: [{random_input.min():.4f}, {random_input.max():.4f}]")
    print(f"   Random output range: [{random_output_np.min():.4f}, {random_output_np.max():.4f}]")
    print(f"   Output changed from input: {not np.allclose(random_input, random_output_np)}")
    
    # Final diagnosis
    print(f"\n" + "="*70)
    print("DIAGNOSIS SUMMARY")
    print("="*70)
    
    if (diff1.mean() < 1e-5) and (diff2.mean() < 0.01):
        print("❌ PROBLEM IDENTIFIED: Model is outputting same as input!")
        print("\nPossible causes:")
        print("1. Model weights may not have loaded correctly")
        print("2. Model is in training mode instead of eval mode")
        print("3. Checkpoint file is corrupted")
        print("4. Model architecture doesn't match checkpoint")
    elif diff2.mean() < 0.001:
        print("⚠️  Model output is VERY SIMILAR to Bicubic (almost no enhancement)")
        print("\nPossible causes:")
        print("1. Model learned to output something close to Bicubic")
        print("2. Training data may have been misaligned")
        print("3. Model needs more training epochs")
        print(f"\nCurrent difference: {diff2.mean():.6f} (very small)")
    else:
        print("✅ Model appears to be working - making changes to input")
        print(f"   Mean change from Bicubic: {diff2.mean():.6f}")
    
    print("\n" + "="*70)
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
