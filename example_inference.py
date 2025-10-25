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

# Example 1: Enhance a single image
print("\n" + "="*60)
print("Example 1: Enhance a single image")
print("="*60)

# Replace with your actual image path
image_path = '"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\ul test.jpg"
# Enhance and save

try:
    enhanced_image = enhancer.enhance_image(
        image_path=image_path,
        save_path='enhanced_output.png',
        show=True  # Display comparison
    )
    print("✅ Image enhanced successfully!")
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
