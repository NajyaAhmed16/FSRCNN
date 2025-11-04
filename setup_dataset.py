"""
Setup script to prepare your new dataset for training
This will unzip your dataset and update the paths automatically
"""

import os
import zipfile
import glob

print("=" * 70)
print("🔧 FSRCNN Dataset Setup")
print("=" * 70)

# Step 1: Find the dataset
print("\n📦 Looking for dataset...")
dataset_folder = None

# Check for unzipped folder
folders = [f for f in os.listdir('.') if os.path.isdir(f) and f not in 
           ['checkpoints', '__pycache__', '.git', 'checkpoints_continued']]

if folders:
    print(f"\n✅ Found folder(s):")
    for i, folder in enumerate(folders, 1):
        # Count images in folder
        image_count = len(glob.glob(os.path.join(folder, '**', '*.png'), recursive=True))
        image_count += len(glob.glob(os.path.join(folder, '**', '*.jpg'), recursive=True))
        print(f"   {i}. {folder}/ ({image_count} images)")
    
    if len(folders) == 1:
        dataset_folder = folders[0]
        print(f"\n✅ Will use: {dataset_folder}/")
    else:
        choice = input(f"\nEnter folder number to use (1-{len(folders)}): ")
        dataset_folder = folders[int(choice) - 1]

# Check for ZIP files
zip_files = glob.glob('*.zip')
if zip_files and not dataset_folder:
    print(f"\n📦 Found ZIP file(s):")
    for i, zf in enumerate(zip_files, 1):
        size_mb = os.path.getsize(zf) / (1024 * 1024)
        print(f"   {i}. {zf} ({size_mb:.1f} MB)")
    
    choice = input(f"\nWould you like to unzip one? (1-{len(zip_files)}, or 'n' to skip): ")
    if choice.lower() != 'n':
        zip_file = zip_files[int(choice) - 1]
        extract_to = input(f"Extract to folder name (default: 'dataset'): ") or 'dataset'
        
        print(f"\n📦 Unzipping {zip_file}...")
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"✅ Extracted to: {extract_to}/")
        dataset_folder = extract_to

if not dataset_folder:
    print("\n❌ No dataset found!")
    print("💡 Please:")
    print("   1. Place your dataset ZIP file in this folder, OR")
    print("   2. Create a folder with your images")
    print("   3. Run this script again")
    exit(1)

# Step 2: Update train_fsrcnn.py
print(f"\n🔧 Updating training script...")
with open('train_fsrcnn.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace the data path
old_path = 'data_path = r"C:\\Users\\najya\\OneDrive\\Desktop\\My Projects\\FSRCNN\\your_dataset_folder"'
new_path = f'data_path = r"C:\\Users\\najya\\OneDrive\\Desktop\\My Projects\\FSRCNN\\{dataset_folder}"'

if old_path in content:
    content = content.replace(old_path, new_path)
    with open('train_fsrcnn.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Updated train_fsrcnn.py with path: {dataset_folder}")
else:
    print(f"⚠️  Could not auto-update. Please manually set:")
    print(f'   data_path = r"{os.path.abspath(dataset_folder)}"')

# Step 3: Count images
print(f"\n📊 Dataset Statistics:")
image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
total_images = 0
for ext in image_extensions:
    count = len(glob.glob(os.path.join(dataset_folder, '**', ext), recursive=True))
    if count > 0:
        print(f"   {ext}: {count} images")
        total_images += count

print(f"\n✅ Total images: {total_images:,}")

# Step 4: Estimate training time
if total_images > 0:
    train_samples = int(total_images * 0.8)
    batches_per_epoch = train_samples // 16  # batch size 16
    total_batches = batches_per_epoch * 50  # 50 epochs
    estimated_time = (total_batches * 0.1) / 60  # 0.1s per batch on GPU
    
    print(f"\n⏱️  Training Estimates:")
    print(f"   Training samples: {train_samples:,}")
    print(f"   Batches per epoch: {batches_per_epoch:,}")
    print(f"   Estimated time: ~{estimated_time:.0f} minutes on GPU")

print("\n" + "=" * 70)
print("✅ Setup Complete!")
print("\n🚀 Ready to train! Run:")
print("   python train_fsrcnn.py")
print("=" * 70)
