# main.py

import zipfile
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -------------------------
# Dataset Class (multi-zip)
# -------------------------
class UltrasoundSRDataset(Dataset):
    def __init__(self, zip_paths, upscale_factor=2, transform=None):
        if isinstance(zip_paths, str):
            zip_paths = [zip_paths]  # handle single path case
        self.zip_paths = zip_paths
        self.upscale_factor = upscale_factor
        self.transform = transform
        self.image_index = []  # (zip_path, file_name) pairs

        # Collect all image files from all ZIPs
        for zpath in zip_paths:
            with zipfile.ZipFile(zpath, 'r') as zip_ref:
                files = [
                    f for f in zip_ref.namelist()
                    if f.endswith('.png') or f.endswith('.jpg')
                ]
                for f in files:
                    self.image_index.append((zpath, f))

    def __len__(self):
        return len(self.image_index)

    def __getitem__(self, idx):
        zip_path, file_name = self.image_index[idx]
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            img_data = zip_ref.read(file_name)
            hr_image = Image.open(BytesIO(img_data)).convert("L")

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
