"""
Quick test script to extract a sample image from your dataset and enhance it
"""

import zipfile
from PIL import Image
from io import BytesIO
from inference import FSRCNNInference

print("=" * 60)
print("🏥 FSRCNN Quick Test - Using Real Ultrasound Data")
print("=" * 60)

# Extract a sample image from your dataset
print("\n📦 Extracting sample ultrasound from dataset...")
try:
    # Use the unzipped dataset folder instead of ZIP
    import glob
    import os
    
    dataset_folder = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset"
    image_files = glob.glob(os.path.join(dataset_folder, '**', '*.png'), recursive=True)
    image_files.extend(glob.glob(os.path.join(dataset_folder, '**', '*.jpg'), recursive=True))
    
    if not image_files:
        raise FileNotFoundError("No images found")
    
    # Get first image
    sample_file = image_files[0]
    img = Image.open(sample_file)
    
    # Save as test image
    test_path = 'test_ultrasound_sample.png'
    img.save(test_path)
    print(f"✅ Sample extracted: {os.path.basename(sample_file)}")
    print(f"   Size: {img.size[0]}x{img.size[1]} pixels")
    print(f"   Saved as: {test_path}")

except (FileNotFoundError, Exception) as e:
    print("❌ Dataset not found. Please check the path.")
    print("💡 You can use any ultrasound image instead!")
    exit(1)

# Now enhance it with FSRCNN
print("\n🚀 Loading FSRCNN model...")
enhancer = FSRCNNInference(
    model_path='checkpoints/best_model.pth',
    device='cuda'
)

print("\n✨ Enhancing image with FSRCNN...")
enhanced = enhancer.enhance_image(
    test_path,
    save_path='test_ultrasound_enhanced.png',
    show=True  # This will display the comparison
)

print("\n" + "=" * 60)
print("✅ SUCCESS! Check the results:")
print(f"   Original: {test_path}")
print(f"   Enhanced: test_ultrasound_enhanced.png")
print("=" * 60)
