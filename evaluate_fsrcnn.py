import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
from torchvision import transforms


class FSRCNNEvaluator:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = FSRCNN(scale_factor=2, num_channels=1).to(device)
        self.load_model(model_path)
        self.model.eval()
    
    def load_model(self, model_path):
        """Load trained model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {model_path}")
        if 'psnr' in checkpoint:
            print(f"Model PSNR: {checkpoint['psnr']:.2f} dB")
    
    def calculate_metrics(self, sr_img, hr_img):
        """Calculate image quality metrics"""
        # Convert to numpy arrays
        if torch.is_tensor(sr_img):
            sr_img = sr_img.cpu().numpy()
        if torch.is_tensor(hr_img):
            hr_img = hr_img.cpu().numpy()
        
        # Ensure images are in [0, 1] range
        sr_img = np.clip(sr_img, 0, 1)
        hr_img = np.clip(hr_img, 0, 1)
        
        # Calculate PSNR
        psnr_val = psnr(hr_img, sr_img, data_range=1.0)
        
        # Calculate SSIM
        ssim_val = ssim(hr_img, sr_img, data_range=1.0)
        
        return psnr_val, ssim_val
    
    def enhance_image(self, lr_image):
        """Enhance a single low-resolution image"""
        self.model.eval()
        with torch.no_grad():
            if len(lr_image.shape) == 3:  # Add batch dimension
                lr_image = lr_image.unsqueeze(0)
            
            lr_image = lr_image.to(self.device)
            sr_image = self.model(lr_image)
            
            return sr_image.squeeze(0).cpu()
    
    def evaluate_dataset(self, test_loader, num_samples=10):
        """Evaluate model on test dataset"""
        self.model.eval()
        total_psnr = 0.0
        total_ssim = 0.0
        num_evaluated = 0
        
        results = []
        
        with torch.no_grad():
            for batch_idx, (lr_images, hr_images) in enumerate(test_loader):
                if num_evaluated >= num_samples:
                    break
                
                lr_images = lr_images.to(self.device)
                hr_images = hr_images.to(self.device)
                
                # Generate super-resolution images
                sr_images = self.model(lr_images)
                
                # Calculate metrics for each image in batch
                for i in range(lr_images.shape[0]):
                    if num_evaluated >= num_samples:
                        break
                    
                    lr_img = lr_images[i, 0].cpu().numpy()
                    hr_img = hr_images[i, 0].cpu().numpy()
                    sr_img = sr_images[i, 0].cpu().numpy()
                    
                    # Calculate metrics
                    psnr_val, ssim_val = self.calculate_metrics(sr_img, hr_img)
                    
                    total_psnr += psnr_val
                    total_ssim += ssim_val
                    num_evaluated += 1
                    
                    results.append({
                        'lr_image': lr_img,
                        'hr_image': hr_img,
                        'sr_image': sr_img,
                        'psnr': psnr_val,
                        'ssim': ssim_val
                    })
        
        avg_psnr = total_psnr / num_evaluated
        avg_ssim = total_ssim / num_evaluated
        
        print(f"Evaluation Results ({num_evaluated} samples):")
        print(f"Average PSNR: {avg_psnr:.2f} dB")
        print(f"Average SSIM: {avg_ssim:.4f}")
        
        return results, avg_psnr, avg_ssim
    
    def visualize_results(self, results, num_display=5, save_path=None):
        """Visualize comparison results"""
        num_display = min(num_display, len(results))
        
        fig, axes = plt.subplots(num_display, 4, figsize=(16, 4*num_display))
        if num_display == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_display):
            result = results[i]
            
            # Low-resolution (upscaled with bicubic for comparison)
            lr_bicubic = np.array(Image.fromarray((result['lr_image'] * 255).astype(np.uint8))
                                .resize((result['hr_image'].shape[1], result['hr_image'].shape[0]), 
                                       Image.BICUBIC)) / 255.0
            
            # Display images
            axes[i, 0].imshow(lr_bicubic, cmap='gray')
            axes[i, 0].set_title('LR (Bicubic Upscaled)')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(result['sr_image'], cmap='gray')
            axes[i, 1].set_title(f'SR (FSRCNN)\nPSNR: {result["psnr"]:.2f}dB')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(result['hr_image'], cmap='gray')
            axes[i, 2].set_title('Ground Truth (HR)')
            axes[i, 2].axis('off')
            
            # Difference map
            diff = np.abs(result['sr_image'] - result['hr_image'])
            axes[i, 3].imshow(diff, cmap='hot')
            axes[i, 3].set_title(f'Difference\nSSIM: {result["ssim"]:.4f}')
            axes[i, 3].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Results saved to {save_path}")
        
        plt.show()
    
    def enhance_custom_image(self, image_path, save_path=None):
        """Enhance a custom ultrasound image"""
        # Load image
        img = Image.open(image_path).convert('L')
        
        # Convert to tensor
        transform = transforms.ToTensor()
        lr_tensor = transform(img).unsqueeze(0)  # Add batch dimension
        
        # Enhance
        sr_tensor = self.enhance_image(lr_tensor)
        
        # Convert back to PIL
        sr_image = transforms.ToPILImage()(sr_tensor.squeeze(0))
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        ax1.imshow(img, cmap='gray')
        ax1.set_title(f'Original LR\n{img.size[0]}x{img.size[1]}')
        ax1.axis('off')
        
        ax2.imshow(sr_image, cmap='gray')
        ax2.set_title(f'Enhanced SR\n{sr_image.size[0]}x{sr_image.size[1]}')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        if save_path:
            sr_image.save(save_path)
            print(f"Enhanced image saved to {save_path}")
        
        return sr_image


def main():
    """Main evaluation function"""
    
    # Configuration
    MODEL_PATH = "checkpoints/best_model.pth"  # Path to your trained model
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}")
        print("Please train the model first using train_fsrcnn.py")
        return
    
    # Create evaluator
    evaluator = FSRCNNEvaluator(MODEL_PATH, device=DEVICE)
    
    # Create test dataset
    zip_paths = [
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (1).zip",
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (2).zip"
    ]
    
    transform = transforms.ToTensor()
    dataset = UltrasoundSRDataset(zip_paths, upscale_factor=2, transform=transform)
    
    # Use last 20% for testing
    test_size = int(0.2 * len(dataset))
    train_size = len(dataset) - test_size
    _, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    # Evaluate model
    results, avg_psnr, avg_ssim = evaluator.evaluate_dataset(test_loader, num_samples=20)
    
    # Visualize results
    evaluator.visualize_results(results, num_display=5, save_path="evaluation_results.png")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()