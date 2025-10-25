"""
FSRCNN Inference Script
Simple interface to enhance any ultrasound image using the trained FSRCNN model
"""

import torch
import argparse
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import os

from fsrcnn_model import FSRCNN


class FSRCNNInference:
    def __init__(self, model_path='checkpoints/best_model.pth', device='cuda'):
        """
        Initialize the FSRCNN inference engine
        
        Args:
            model_path: Path to the trained model checkpoint
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = FSRCNN(scale_factor=2, num_channels=1).to(self.device)
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Model loaded from: {model_path}")
            if 'psnr' in checkpoint:
                print(f"📊 Model PSNR: {checkpoint['psnr']:.2f} dB")
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        self.model.eval()
        
        # Transforms
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()
    
    def enhance_image(self, image_path, save_path=None, show=True):
        """
        Enhance a single image using FSRCNN
        
        Args:
            image_path: Path to input low-resolution image
            save_path: Optional path to save enhanced image
            show: Whether to display the comparison
            
        Returns:
            Enhanced PIL Image
        """
        # Load and preprocess image
        lr_image = Image.open(image_path).convert('L')  # Convert to grayscale
        original_size = lr_image.size
        
        print(f"📥 Input image: {image_path}")
        print(f"📏 Original size: {original_size[0]}x{original_size[1]}")
        
        # Convert to tensor
        lr_tensor = self.to_tensor(lr_image).unsqueeze(0)  # Add batch dimension
        
        # Enhance with FSRCNN
        with torch.no_grad():
            lr_tensor = lr_tensor.to(self.device)
            sr_tensor = self.model(lr_tensor)
            sr_tensor = sr_tensor.cpu().squeeze(0)  # Remove batch dimension
        
        # Convert back to PIL Image
        sr_image = self.to_pil(sr_tensor)
        
        print(f"✨ Enhanced size: {sr_image.size[0]}x{sr_image.size[1]}")
        print(f"🚀 Upscaling factor: {sr_image.size[0] / original_size[0]:.1f}x")
        
        # Save if requested
        if save_path:
            sr_image.save(save_path)
            print(f"💾 Saved to: {save_path}")
        
        # Display comparison if requested
        if show:
            self.show_comparison(lr_image, sr_image)
        
        return sr_image
    
    def enhance_from_array(self, lr_array):
        """
        Enhance from numpy array or tensor
        
        Args:
            lr_array: Input low-resolution image as numpy array or tensor
            
        Returns:
            Enhanced image as tensor
        """
        if not torch.is_tensor(lr_array):
            lr_tensor = self.to_tensor(lr_array).unsqueeze(0)
        else:
            lr_tensor = lr_array
        
        with torch.no_grad():
            lr_tensor = lr_tensor.to(self.device)
            sr_tensor = self.model(lr_tensor)
            sr_tensor = sr_tensor.cpu()
        
        return sr_tensor
    
    def batch_enhance(self, input_folder, output_folder):
        """
        Enhance all images in a folder
        
        Args:
            input_folder: Folder containing input images
            output_folder: Folder to save enhanced images
        """
        os.makedirs(output_folder, exist_ok=True)
        
        # Get all image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        image_files = [f for f in os.listdir(input_folder) 
                      if os.path.splitext(f)[1].lower() in image_extensions]
        
        print(f"\n🔄 Processing {len(image_files)} images...")
        
        for i, filename in enumerate(image_files, 1):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, f"enhanced_{filename}")
            
            print(f"\n[{i}/{len(image_files)}] Processing: {filename}")
            self.enhance_image(input_path, save_path=output_path, show=False)
        
        print(f"\n✅ Batch processing complete! Enhanced images saved to: {output_folder}")
    
    def show_comparison(self, lr_image, sr_image):
        """
        Display side-by-side comparison of LR and SR images
        
        Args:
            lr_image: Low-resolution PIL Image
            sr_image: Super-resolution PIL Image
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # LR image
        axes[0].imshow(lr_image, cmap='gray')
        axes[0].set_title(f'Low Resolution\n{lr_image.size[0]}x{lr_image.size[1]}', fontsize=14)
        axes[0].axis('off')
        
        # SR image
        axes[1].imshow(sr_image, cmap='gray')
        axes[1].set_title(f'Enhanced (FSRCNN)\n{sr_image.size[0]}x{sr_image.size[1]}', fontsize=14)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()


def main():
    """Command-line interface for FSRCNN inference"""
    parser = argparse.ArgumentParser(description='Enhance ultrasound images using FSRCNN')
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Path to input image or folder')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Path to save enhanced image or folder')
    parser.add_argument('--model', '-m', type=str, default='checkpoints/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--device', '-d', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to use for inference')
    parser.add_argument('--batch', '-b', action='store_true',
                       help='Process all images in input folder')
    parser.add_argument('--no-show', action='store_true',
                       help='Do not display the result')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    print("🚀 Initializing FSRCNN Inference Engine...")
    enhancer = FSRCNNInference(model_path=args.model, device=args.device)
    
    # Process
    if args.batch:
        # Batch processing
        output_folder = args.output if args.output else 'enhanced_images'
        enhancer.batch_enhance(args.input, output_folder)
    else:
        # Single image processing
        output_path = args.output if args.output else None
        enhancer.enhance_image(args.input, save_path=output_path, show=not args.no_show)


# Example usage as a module
if __name__ == "__main__":
    # Check if running with command-line arguments
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # Demo mode - show usage examples
        print("=" * 70)
        print("🏥 FSRCNN Ultrasound Image Enhancement - Inference Tool")
        print("=" * 70)
        print("\n📖 USAGE EXAMPLES:\n")
        print("1️⃣  Enhance a single image:")
        print("   python inference.py -i input_image.png -o enhanced_image.png")
        print("\n2️⃣  Enhance without saving:")
        print("   python inference.py -i input_image.png")
        print("\n3️⃣  Enhance entire folder:")
        print("   python inference.py -i input_folder/ -o output_folder/ --batch")
        print("\n4️⃣  Use CPU instead of GPU:")
        print("   python inference.py -i input_image.png -d cpu")
        print("\n5️⃣  Use custom model checkpoint:")
        print("   python inference.py -i input_image.png -m checkpoints/checkpoint_epoch_40.pth")
        print("\n" + "=" * 70)
        print("\n💡 OR use as a Python module:")
        print("\nfrom inference import FSRCNNInference")
        print("enhancer = FSRCNNInference()")
        print("enhanced_img = enhancer.enhance_image('my_image.png')")
        print("\n" + "=" * 70)
