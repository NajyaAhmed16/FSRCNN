# main.py

import zipfile
import os
import glob
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -------------------------
# Dataset Class (supports both folders and ZIP files)
# -------------------------
class UltrasoundSRDataset(Dataset):
    def __init__(self, data_paths, upscale_factor=2, transform=None):
        """
        Args:
            data_paths: Can be:
                - Single folder path (str): "path/to/images/"
                - List of folder paths: ["folder1/", "folder2/"]
                - Single ZIP file: "data.zip"
                - List of ZIP files: ["data1.zip", "data2.zip"]
            upscale_factor: Scale factor for super-resolution
            transform: Torchvision transforms
        """
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        
        self.upscale_factor = upscale_factor
        self.transform = transform
        self.image_paths = []
        
        # Collect all image files from folders or ZIPs
        for path in data_paths:
            if os.path.isdir(path):
                # It's a folder - collect all images
                print(f"📁 Loading from folder: {path}")
                image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']
                for ext in image_extensions:
                    self.image_paths.extend(glob.glob(os.path.join(path, '**', ext), recursive=True))
            elif path.endswith('.zip'):
                # It's a ZIP file - collect from ZIP
                print(f"📦 Loading from ZIP: {path}")
                with zipfile.ZipFile(path, 'r') as zip_ref:
                    files = [f for f in zip_ref.namelist() 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    for f in files:
                        self.image_paths.append(('ZIP', path, f))
        
        print(f"✅ Total images loaded: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image from folder or ZIP
        if isinstance(img_path, tuple) and img_path[0] == 'ZIP':
            # Load from ZIP
            _, zip_path, file_name = img_path
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                img_data = zip_ref.read(file_name)
                hr_image = Image.open(BytesIO(img_data)).convert("L")
        else:
            # Load from folder
            hr_image = Image.open(img_path).convert("L")

        # Resize to fixed dimensions (256x256 for consistency)
        target_size = (256, 256)
        hr_image = hr_image.resize(target_size, Image.BICUBIC)

        # Generate LR version (input to the model)
        lr_size = (target_size[0] // self.upscale_factor, target_size[1] // self.upscale_factor)
        lr_image = hr_image.resize(lr_size, Image.BICUBIC)

        # Apply transforms
        if self.transform:
            hr_image = self.transform(hr_image)
            lr_image = self.transform(lr_image)

        return lr_image, hr_image  # LR input, HR target


# -------------------------
# Main Execution
# -------------------------
if __name__ == "__main__":
    zip_paths = [
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (1).zip",
        r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\archive (2).zip"
    ]

    transform = transforms.ToTensor()

    dataset = UltrasoundSRDataset(zip_paths, upscale_factor=2, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    print(f"Total images combined: {len(dataset)}")

    # Display sample LR-HR pair
    lr, hr = next(iter(loader))
    plt.subplot(1, 2, 1)
    plt.imshow(lr[0, 0], cmap="gray")
    plt.title("Low-Res Input")

    plt.subplot(1, 2, 2)
    plt.imshow(hr[0, 0], cmap="gray")
    plt.title("High-Res Target")

    plt.show()
