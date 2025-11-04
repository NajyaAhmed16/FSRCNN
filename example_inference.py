"""
Simple example of using FSRCNN inference for ultrasound image enhancement
"""

from inference import FSRCNNInference
from PIL import Image

# Initialize the enhancer
print("🚀 Loading FSRCNN model...")
enhancer = FSRCNNInference(
    model_path='checkpoints/best_model.pth',
    device='cuda'  # Use 'cpu' if no GPU available
)

# Example 1: Enhance a single image (with downsampling first)
print("\n" + "="*60)
print("Example 1: Enhance a single image (LR → 2x SR)")
print("="*60)

# Replace with your actual image path
image_path = "C:/Users/najya/OneDrive/Desktop/My Projects/FSRCNN/Patient00305_Plane6_1_of_3.png"

try:
    # First, load and downsample the original image to create LR version
    original = Image.open(image_path).convert('L')
    print(f"Original image size: {original.size}")
    
    # Create low-resolution version (divide by 2)
    lr_size = (original.width // 2, original.height // 2)
    lr_image = original.resize(lr_size, Image.BICUBIC)
    print(f"Low-res downsampled size: {lr_image.size}")
    
    # Save the LR version temporarily
    lr_image.save('lr_input.png')
    
    # Now enhance the LR image with FSRCNN
    enhanced_image = enhancer.enhance_image(
        image_path='lr_input.png',
        save_path='enhanced_output.png',
        show=True  # Display comparison
    )
    
    # Also get bicubic upscale for comparison
    bicubic_upsampled = lr_image.resize((lr_image.width * 2, lr_image.height * 2), Image.BICUBIC)
    bicubic_upsampled.save('bicubic_output.png')
    
    print("✅ Image enhanced successfully!")
    print(f"   ➜ LR input: lr_input.png")
    print(f"   ➜ FSRCNN output: enhanced_output.png")
    print(f"   ➜ Bicubic baseline: bicubic_output.png")
    print(f"   ➜ Original: {image_path}")
    
except FileNotFoundError:
    print(f"⚠️  Image not found: {image_path}")
    print("Please update 'image_path' with a valid ultrasound image path")

# Example 2: Enhance multiple images in a folder
print("\n" + "="*60)
print("Example 2: Batch process a folder")
print("="*60)

input_folder = 'ultrasound_images/'
output_folder = 'enhanced_ultrasound/'

# Uncomment to run batch processing:
# enhancer.batch_enhance(input_folder, output_folder)
print("💡 Uncomment the line above to process all images in a folder")

# Example 3: Use the model programmatically
print("\n" + "="*60)
print("Example 3: Programmatic usage")
print("="*60)

# Load image manually
# img = Image.open('my_image.png').convert('L')
# enhanced = enhancer.enhance_from_array(img)
print("💡 Load images as PIL or numpy arrays and enhance them programmatically")

print("\n✨ All examples complete!")
