"""
Model Comparison: FSRCNN vs AlexNet for Ultrasound Super-Resolution
This script compares performance, speed, and quality metrics
"""

import torch
import torch.nn as nn
import time
import numpy as np
from PIL import Image
from torchvision import transforms, models
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
from torch.utils.data import DataLoader


class AlexNetSR(nn.Module):
    """AlexNet adapted for super-resolution"""
    def __init__(self, scale_factor=2):
        super(AlexNetSR, self).__init__()
        self.scale_factor = scale_factor
        
        # Load pretrained AlexNet features
        alexnet = models.alexnet(pretrained=False)
        self.features = alexnet.features
        
        # Modify first layer for grayscale input
        self.features[0] = nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2)
        
        # Upsampling layers
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=3, padding=1)
        )
        
    def forward(self, x):
        # Extract features
        x = self.features(x)
        # Upsample
        x = self.upsample(x)
        return x


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_inference_time(model, input_tensor, device, num_runs=100):
    """Measure average inference time"""
    model.eval()
    input_tensor = input_tensor.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_tensor)
    
    # Measure
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(input_tensor)
            
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs
    return avg_time * 1000  # Convert to milliseconds


def evaluate_model(model, test_loader, device, model_name="Model"):
    """Evaluate model on test set"""
    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0
    
    print(f"\n📊 Evaluating {model_name}...")
    
    with torch.no_grad():
        for lr_images, hr_images in test_loader:
            if num_samples >= 100:  # Evaluate on 100 samples
                break
                
            lr_images = lr_images.to(device)
            hr_images = hr_images.to(device)
            
            # Generate SR images
            try:
                sr_images = model(lr_images)
                
                # Resize if needed to match HR dimensions
                if sr_images.shape != hr_images.shape:
                    sr_images = nn.functional.interpolate(
                        sr_images, size=hr_images.shape[2:], 
                        mode='bicubic', align_corners=False
                    )
                
                # Calculate metrics
                for i in range(lr_images.shape[0]):
                    sr_img = sr_images[i, 0].cpu().numpy()
                    hr_img = hr_images[i, 0].cpu().numpy()
                    
                    # Clip values to valid range
                    sr_img = np.clip(sr_img, 0, 1)
                    hr_img = np.clip(hr_img, 0, 1)
                    
                    total_psnr += psnr(hr_img, sr_img, data_range=1.0)
                    total_ssim += ssim(hr_img, sr_img, data_range=1.0)
                    num_samples += 1
                    
            except Exception as e:
                print(f"⚠️  Error processing batch: {e}")
                continue
    
    avg_psnr = total_psnr / num_samples if num_samples > 0 else 0
    avg_ssim = total_ssim / num_samples if num_samples > 0 else 0
    
    return avg_psnr, avg_ssim, num_samples


def compare_models():
    """Main comparison function"""
    print("=" * 70)
    print("🔬 MODEL COMPARISON: FSRCNN vs AlexNet")
    print("=" * 70)
    
    # Configuration
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Device: {DEVICE}")
    
    # Load dataset
    print("\n📂 Loading dataset...")
    data_path = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset"
    transform = transforms.ToTensor()
    dataset = UltrasoundSRDataset(data_path, upscale_factor=2, transform=transform)
    
    # Create test loader
    test_size = min(500, len(dataset) // 5)  # Use 500 samples or 20% of dataset
    test_dataset, _ = torch.utils.data.random_split(
        dataset, [test_size, len(dataset) - test_size]
    )
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    print(f"✅ Test set: {test_size} images")
    
    # Initialize models
    print("\n🏗️  Initializing models...")
    fsrcnn = FSRCNN(scale_factor=2, num_channels=1).to(DEVICE)
    alexnet = AlexNetSR(scale_factor=2).to(DEVICE)
    
    # Load trained FSRCNN if available
    try:
        checkpoint = torch.load('checkpoints/best_model.pth', map_location=DEVICE)
        fsrcnn.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded trained FSRCNN (PSNR: {checkpoint.get('psnr', 'N/A')} dB)")
    except:
        print("⚠️  No trained FSRCNN found - using untrained model")
    
    print("✅ AlexNet-SR initialized (untrained)")
    
    # Model Statistics
    print("\n" + "=" * 70)
    print("📊 MODEL STATISTICS")
    print("=" * 70)
    
    fsrcnn_params = count_parameters(fsrcnn)
    alexnet_params = count_parameters(alexnet)
    
    print(f"\n{'Metric':<30} {'FSRCNN':<20} {'AlexNet-SR':<20}")
    print("-" * 70)
    print(f"{'Parameters':<30} {fsrcnn_params:>15,}     {alexnet_params:>15,}")
    print(f"{'Model Size (MB)':<30} {fsrcnn_params*4/1024/1024:>15.2f}     {alexnet_params*4/1024/1024:>15.2f}")
    
    # Inference Speed
    print("\n⏱️  Measuring inference speed...")
    dummy_input = torch.randn(1, 1, 128, 128)
    
    fsrcnn_time = measure_inference_time(fsrcnn, dummy_input, DEVICE)
    alexnet_time = measure_inference_time(alexnet, dummy_input, DEVICE)
    
    print(f"{'Inference Time (ms)':<30} {fsrcnn_time:>15.2f}     {alexnet_time:>15.2f}")
    print(f"{'Images/second':<30} {1000/fsrcnn_time:>15.1f}     {1000/alexnet_time:>15.1f}")
    
    # Quality Metrics
    print("\n" + "=" * 70)
    print("🎯 QUALITY EVALUATION")
    print("=" * 70)
    
    fsrcnn_psnr, fsrcnn_ssim, fsrcnn_samples = evaluate_model(
        fsrcnn, test_loader, DEVICE, "FSRCNN"
    )
    
    alexnet_psnr, alexnet_ssim, alexnet_samples = evaluate_model(
        alexnet, test_loader, DEVICE, "AlexNet-SR"
    )
    
    print(f"\n{'Metric':<30} {'FSRCNN':<20} {'AlexNet-SR':<20}")
    print("-" * 70)
    print(f"{'PSNR (dB)':<30} {fsrcnn_psnr:>15.2f}     {alexnet_psnr:>15.2f}")
    print(f"{'SSIM':<30} {fsrcnn_ssim:>15.4f}     {alexnet_ssim:>15.4f}")
    print(f"{'Samples Evaluated':<30} {fsrcnn_samples:>15}     {alexnet_samples:>15}")
    
    # Summary
    print("\n" + "=" * 70)
    print("📈 COMPARISON SUMMARY")
    print("=" * 70)
    
    print(f"\n🏆 Winner by Category:")
    print(f"   Model Size:     {'FSRCNN' if fsrcnn_params < alexnet_params else 'AlexNet'} "
          f"({min(fsrcnn_params, alexnet_params)/1e6:.2f}M params)")
    print(f"   Speed:          {'FSRCNN' if fsrcnn_time < alexnet_time else 'AlexNet'} "
          f"({min(fsrcnn_time, alexnet_time):.2f}ms)")
    print(f"   PSNR Quality:   {'FSRCNN' if fsrcnn_psnr > alexnet_psnr else 'AlexNet'} "
          f"({max(fsrcnn_psnr, alexnet_psnr):.2f}dB)")
    print(f"   SSIM Quality:   {'FSRCNN' if fsrcnn_ssim > alexnet_ssim else 'AlexNet'} "
          f"({max(fsrcnn_ssim, alexnet_ssim):.4f})")
    
    # Visualization
    print("\n📊 Generating comparison chart...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Parameters comparison
    axes[0, 0].bar(['FSRCNN', 'AlexNet'], [fsrcnn_params/1e6, alexnet_params/1e6], 
                   color=['#2ecc71', '#e74c3c'])
    axes[0, 0].set_ylabel('Parameters (Millions)')
    axes[0, 0].set_title('Model Size Comparison')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Speed comparison
    axes[0, 1].bar(['FSRCNN', 'AlexNet'], [fsrcnn_time, alexnet_time],
                   color=['#2ecc71', '#e74c3c'])
    axes[0, 1].set_ylabel('Time (ms)')
    axes[0, 1].set_title('Inference Speed (Lower is Better)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # PSNR comparison
    axes[1, 0].bar(['FSRCNN', 'AlexNet'], [fsrcnn_psnr, alexnet_psnr],
                   color=['#2ecc71', '#e74c3c'])
    axes[1, 0].set_ylabel('PSNR (dB)')
    axes[1, 0].set_title('Image Quality (PSNR)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # SSIM comparison
    axes[1, 1].bar(['FSRCNN', 'AlexNet'], [fsrcnn_ssim, alexnet_ssim],
                   color=['#2ecc71', '#e74c3c'])
    axes[1, 1].set_ylabel('SSIM')
    axes[1, 1].set_title('Structural Similarity')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("✅ Comparison chart saved: model_comparison.png")
    plt.show()
    
    print("\n" + "=" * 70)
    print("✅ Comparison Complete!")
    print("=" * 70)


if __name__ == "__main__":
    compare_models()
