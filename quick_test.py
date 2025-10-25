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
    zip_path = r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (1).zip"
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Get first PNG image
        image_files = [f for f in z.namelist() if f.endswith('.png') or f.endswith('.jpg')]
        if not image_files:
            print("❌ No images found in dataset")
            exit(1)
        
        # Extract and save sample
        sample_file = image_files[0]
        img_data = z.read(sample_file)
        img = Image.open(BytesIO(img_data))
        
        # Save as test image
        test_path = 'test_ultrasound_sample.png'
        img.save(test_path)
        print(f"✅ Sample extracted: {sample_file}")
        print(f"   Size: {img.size[0]}x{img.size[1]} pixels")
        print(f"   Saved as: {test_path}")

except FileNotFoundError:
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
