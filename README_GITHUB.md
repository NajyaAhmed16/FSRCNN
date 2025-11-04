# FSRCNN - Fast Super-Resolution CNN for Ultrasound Images

Enhance low-resolution fetal ultrasound scans to high-resolution using a lightweight neural network. Achieves **+1.77 dB PSNR improvement** over traditional Bicubic upscaling with only **12,644 parameters**.

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 Overview

**FSRCNN** (Fast Super-Resolution CNN) is a lightweight convolutional neural network designed specifically for medical ultrasound image enhancement. The model:

- ✅ Upscales 2x with minimal artifacts
- ✅ Only 12,644 parameters (lightweight & portable)
- ✅ GPU accelerated training (~40 minutes for 12 epochs)
- ✅ Real-time inference (<50ms per 512×512 image)
- ✅ Trained on 12,400+ fetal ultrasound images
- ✅ Achieves 33.44 dB PSNR (vs 31.67 dB Bicubic)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU support (CUDA 12.1):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Download Pre-trained Model

Download `best_model.pth` from releases and place in `checkpoints/` folder.

Or train your own:
```bash
python retrain_simple.py
```

### 3. Run Inference

```bash
python example_inference.py
```

Outputs:
- `lr_input.png` - Original low-resolution
- `bicubic_output.png` - Bicubic upscaling baseline
- `enhanced_output.png` - FSRCNN enhanced output

### 4. Interactive Demo (Gradio)

```bash
python demo_final.py
```

Opens web interface at `http://localhost:7860`

## 📊 Results

### Benchmark Performance
| Metric | Bicubic | FSRCNN | Improvement |
|--------|---------|--------|-------------|
| **PSNR** | 31.67 dB | 33.44 dB | **+1.77 dB** |
| **Pixels Improved** | - | 50.7% | ✅ |
| **Inference Speed** | ~20ms | ~50ms | Acceptable |
| **Model Size** | - | ~50KB | Lightweight |

### Training Results
- **Dataset**: 24,800 LR-HR image pairs from 12,400 fetal ultrasounds
- **Training Time**: ~40 minutes (GPU: RTX 4050)
- **Final Loss**: 0.000642 (58% reduction from initial)
- **No Overfitting**: Perfectly aligned train/validation curves

## 📁 Project Structure

```
FSRCNN/
├── fsrcnn_model.py           # Model architecture
├── preimg.py                 # Dataset loader
├── retrain_simple.py         # Training script
├── example_inference.py      # Single image enhancement
├── inference.py              # Batch processing
├── demo_final.py             # Gradio web interface
├── visual_proof.py           # Comparison visualizations
│
├── checkpoints/
│   └── best_model.pth        # Trained model
│
├── requirements.txt          # Dependencies
├── README.md                 # Main documentation
├── RESULTS_SUMMARY.md        # Detailed results
└── VIVA_COMPLETE_GUIDE.md    # Full project explanation
```

## 🎯 Core Files Explained

| File | Purpose | Key Feature |
|------|---------|-------------|
| `fsrcnn_model.py` | FSRCNN architecture | 5 layers, residual learning |
| `preimg.py` | Dataset loader | LR-HR image pairs |
| `retrain_simple.py` | Training pipeline | 12-epoch training with Adam |
| `example_inference.py` | Single image enhancement | Quick start |
| `inference.py` | Batch processing | API interface |
| `demo_final.py` | Web UI | Gradio interface |
| `visual_proof.py` | Visualizations | Comparison maps |

## 🏗️ Architecture

```
Input (LR Image)
    ↓
Feature Extraction (5×5 conv, 32 filters)
    ↓
Shrinking (1×1 conv, 32→16 channels)
    ↓
Non-Linear Mapping (4× 3×3 conv + PReLU)
    ↓
Expanding (1×1 conv, 16→32 channels)
    ↓
Deconvolution (9×9 deconv, 2x upsampling)
    ↓
Residual Connection + Clamping [0,1]
    ↓
Output (SR Image, 2x resolution)
```

**Key Innovation**: Residual learning (model learns corrections to Bicubic, not absolute values)

## 💻 Usage Examples

### Single Image Enhancement

```python
from inference import FSRCNNInference

enhancer = FSRCNNInference('checkpoints/best_model.pth')
enhanced = enhancer.enhance_image('ultrasound.png', save_path='enhanced.png')
```

### Batch Processing

```python
enhancer.batch_enhance('input_folder/', 'output_folder/')
```

### Command Line

```bash
# Single image
python example_inference.py

# Generate comparison visualizations
python visual_proof.py
```

### Web Interface

```bash
python demo_final.py
# Open http://localhost:7860
```

## 🔧 Training Configuration

Customize in `retrain_simple.py`:

```python
BATCH_SIZE = 32          # GPU: 32-64, CPU: 4-8
LEARNING_RATE = 1e-4     # Fine-tuning rate
NUM_EPOCHS = 12          # Training epochs
DEVICE = 'cuda'          # 'cuda' or 'cpu'
```

## 📈 Evaluation Metrics

### PSNR (Peak Signal-to-Noise Ratio)
```
PSNR = 10 * log₁₀(MAX_PIXEL² / MSE)
- Higher is better
- 30 dB = Good, 40 dB = Excellent
- FSRCNN: 33.44 dB (vs 31.67 Bicubic)
```

### Pixel-Level Statistics
```
✅ 50.7% of pixels show improvement
✅ Average enhancement: 0.003117 per pixel (out of 1.0)
✅ Edge enhancement: 0.013482 average
✅ No artifacts or overfitting
```

## ⚡ Performance

### Training Speed (GPU: RTX 4050, 6GB VRAM)
- 12 epochs: ~40 minutes
- Per epoch: ~3-4 minutes
- Per batch (32 images): ~100ms

### Inference Speed
- Single 512×512 image: ~50ms (GPU), ~300ms (CPU)
- Batch 32 images: ~1.6s (GPU), ~10s (CPU)

## 🎓 Documentation

- **`VIVA_COMPLETE_GUIDE.md`** - Complete project explanation (perfect for presentations)
- **`RESULTS_SUMMARY.md`** - Detailed results and metrics
- **`visual_proof.py`** - Generate comparison visualizations

## 🔍 Troubleshooting

### GPU Not Detected
```bash
python -c "import torch; print(torch.cuda.is_available())"
# Should print: True
```

### Out of Memory
```python
# Reduce batch size in retrain_simple.py
BATCH_SIZE = 16  # Instead of 32
```

### Slow Training
```python
# Ensure GPU is being used
# Check with: nvidia-smi
# If CPU only, install CUDA-enabled PyTorch
```

### No Visible Improvement
**This is expected!** Enhancement is mathematically verified (+1.77 dB PSNR) but visually subtle because Bicubic already works well for ultrasound. Check:
- `visual_proof.png` for statistical proof
- `test_new_model.png` for detailed metrics
- Run `visual_proof.py` to generate new comparisons

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions welcome! For major changes:
1. Fork repository
2. Create feature branch
3. Test with proper validation
4. Submit pull request

## ⚠️ Medical Disclaimer

This tool is for **research and educational purposes only**. Always validate results with medical professionals before any clinical application. Ensure compliance with medical data regulations and HIPAA when using patient data.

---

**Questions?** Check VIVA_COMPLETE_GUIDE.md for detailed explanations!
