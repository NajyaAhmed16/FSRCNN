# FSRCNN for Ultrasound Image Super-Resolution

This project implements a Fast Super-Resolution Convolutional Neural Network (FSRCNN) specifically designed for enhancing ultrasound medical imaging. The model upscales low-resolution ultrasound scans to high-resolution outputs while preserving diagnostic clarity.

## 🎯 Project Overview

**Objective**: Convert low-quality diagnostic ultrasound images into high-resolution outputs using deep learning-based super-resolution.

**Key Features**:
- Custom FSRCNN architecture optimized for medical imaging
- Multi-zip dataset loader for handling large medical image datasets
- Comprehensive training pipeline with validation and checkpointing
- Advanced evaluation metrics (PSNR, SSIM)
- Real-time image enhancement capabilities

## 📁 Project Structure

```
FSRCNN/
├── preimg.py              # Data preprocessing and dataset loader
├── fsrcnn_model.py        # FSRCNN model architecture
├── train_fsrcnn.py        # Training pipeline
├── evaluate_fsrcnn.py     # Model evaluation and testing
├── requirements.txt       # Dependencies
├── checkpoints/           # Saved model checkpoints
├── results/              # Training results and visualizations
└── README.md             # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install torch torchvision pillow matplotlib scikit-image
```

### 2. Prepare Your Data

Place your ultrasound images dataset in the `dataset/` folder. The system supports:
- Unzipped folders with images
- ZIP files (will be automatically extracted)
- Multiple folders or ZIP files

The current dataset contains 12,400 fetal ultrasound images.

### 3. Test Data Loading

```bash
python preimg.py
```

This will display sample LR-HR image pairs to verify your data is loading correctly.

### 4. Train the Model

```bash
python train_fsrcnn.py
```

Training will:
- Split data into train/validation sets (80/20)
- Train for 50 epochs with automatic checkpointing
- Save the best model based on validation PSNR
- Display training progress and metrics

### 5. Evaluate Results

```bash
python evaluate_fsrcnn.py
```

This will:
- Load the best trained model
- Evaluate on test data
- Calculate PSNR and SSIM metrics
- Generate visual comparisons

### 6. Use Inference to Enhance New Images

**Single Image Enhancement:**
```bash
python inference.py -i your_image.png -o enhanced_image.png
```

**Batch Process Multiple Images:**
```bash
python inference.py -i input_folder/ -o output_folder/ --batch
```

**Use in Python Code:**
```python
from inference import FSRCNNInference

# Initialize enhancer
enhancer = FSRCNNInference()

# Enhance image
enhanced = enhancer.enhance_image('ultrasound.png', save_path='enhanced.png')
```

## 🏗️ Model Architecture

The FSRCNN model consists of:

1. **Feature Extraction Layer**: Extracts features from LR images
2. **Shrinking Layer**: Reduces feature dimensionality
3. **Non-linear Mapping**: Multiple convolution layers for feature transformation
4. **Expanding Layer**: Restores feature dimensionality
5. **Deconvolution Layer**: Upscales to final HR output

### Model Parameters:
- **Scale Factor**: 2x upscaling
- **Input Channels**: 1 (grayscale)
- **Total Parameters**: ~12,637
- **Activation**: PReLU

## 📊 Training Configuration

### Default Hyperparameters:
- **Batch Size**: 16 (GPU) / 4 (CPU)
- **Learning Rate**: 1e-3
- **Optimizer**: Adam with weight decay (1e-4)
- **Loss Function**: MSE Loss
- **Scheduler**: StepLR (gamma=0.5, step_size=10)
- **Epochs**: 30

### Training Features:
- Automatic mixed precision training
- Learning rate scheduling
- Early stopping based on validation PSNR
- Checkpoint saving every 10 epochs
- Real-time loss and metric tracking

## 📈 Evaluation Metrics

### Image Quality Metrics:
1. **PSNR (Peak Signal-to-Noise Ratio)**: Measures pixel-level accuracy
2. **SSIM (Structural Similarity Index)**: Measures perceptual quality
3. **Visual Comparison**: Side-by-side LR, SR, HR, and difference maps

### Expected Performance:
- **Target PSNR**: >30 dB
- **Target SSIM**: >0.85
- **Inference Speed**: Real-time on CPU/GPU

## 🔧 Customization

### Modify Model Architecture:
```python
# In fsrcnn_model.py
model = FSRCNN(
    scale_factor=2,    # 2x, 3x, or 4x upscaling
    num_channels=1,    # 1 for grayscale, 3 for RGB
    d=56,             # Feature extraction filters
    s=12,             # Shrinking/mapping filters
    m=4               # Number of mapping layers
)
```

### Adjust Training Parameters:
```python
# In train_fsrcnn.py
BATCH_SIZE = 16        # Increase for more GPU memory
NUM_EPOCHS = 100       # Train longer for better results
LEARNING_RATE = 5e-4   # Lower for more stable training
```

### Add Data Augmentation:
```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=5),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
```

## 💡 Usage Tips

### For Better Results:
1. **Data Quality**: Ensure high-quality ground truth images
2. **Preprocessing**: Normalize pixel values to [0,1] range
3. **Augmentation**: Use medical imaging appropriate augmentations
4. **Validation**: Use separate test set for final evaluation

### Troubleshooting:
- **Out of Memory**: Reduce batch size or image resolution
- **Slow Training**: Enable CUDA if available
- **Poor Results**: Check data quality and increase training epochs

## � Inference - Using Your Trained Model

### Quick Start:

Once training is complete, you can enhance any ultrasound image:

**Command Line:**
```bash
# Enhance single image
python inference.py -i ultrasound.png -o enhanced.png

# Enhance folder of images
python inference.py -i ultrasound_folder/ -o enhanced_folder/ --batch

# Use CPU instead of GPU
python inference.py -i ultrasound.png -d cpu
```

**Python API:**
```python
from inference import FSRCNNInference

# Load model
enhancer = FSRCNNInference(
    model_path='checkpoints/best_model.pth',
    device='cuda'
)

# Enhance single image
enhanced_img = enhancer.enhance_image(
    'input.png', 
    save_path='output.png',
    show=True  # Display comparison
)

# Batch process
enhancer.batch_enhance('input_folder/', 'output_folder/')
```

### Inference Features:
- ⚡ Real-time enhancement (GPU: <100ms per image)
- 📊 Automatic 2x upscaling
- 🎨 Side-by-side comparison visualization
- 💾 Batch processing for multiple images
- 🔄 Support for all common image formats

### Expected Results:
- **Input**: Low-resolution ultrasound scan
- **Output**: 2x higher resolution with preserved details
- **Quality**: ~32 dB PSNR improvement
- **Speed**: Real-time on GPU, near real-time on CPU

## �🏥 Medical Imaging Considerations

### Safety and Compliance:
- Ensure patient data privacy and HIPAA compliance
- Validate results with medical professionals
- Use appropriate preprocessing for medical standards
- Consider regulatory requirements for medical AI

### Clinical Applications:
- Diagnostic image enhancement
- Telemedicine image quality improvement
- Archival image restoration
- Real-time ultrasound enhancement

## 📜 License

This project is for educational and research purposes. Ensure compliance with medical data regulations when using with patient data.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Test thoroughly with medical imaging standards
4. Submit a pull request

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review training logs for error messages
3. Ensure all dependencies are correctly installed
4. Verify data paths and formats

---

**⚠️ Important**: This tool is for research and educational purposes. Always validate results with medical professionals before any clinical use.