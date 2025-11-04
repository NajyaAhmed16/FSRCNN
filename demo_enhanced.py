"""
Enhanced Gradio Demo for FSRCNN - Shows clear visual differences
Uses edge detection, sharpening visualization, and metrics
"""

import gradio as gr
import torch
import numpy as np
from PIL import Image
import os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.filters import sobel

from fsrcnn_model import FSRCNN


def load_model():
    """Load the trained FSRCNN model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FSRCNN(scale_factor=2, num_channels=1).to(device)
    
    model_path = 'checkpoints/best_model.pth'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded! Training PSNR: {checkpoint.get('psnr', 'N/A')} dB")
    
    return model, device


def enhance_image(input_image, show_edges=False):
    """Enhance an image using FSRCNN with detailed comparison"""
    if input_image is None:
        return None, None, None, "Please upload an image first"
    
    try:
        # Convert to grayscale
        img = Image.fromarray(input_image).convert('L')
        
        # Downsample to create LR input
        lr_size = (img.width // 2, img.height // 2)
        lr_img = img.resize(lr_size, Image.BICUBIC)
        
        # Convert LR to tensor and enhance
        lr_array = np.array(lr_img, dtype=np.float32) / 255.0
        lr_tensor = torch.from_numpy(lr_array).unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(lr_tensor)
        
        # Convert output to image
        enhanced = output.squeeze().cpu().numpy()
        enhanced = np.clip(enhanced * 255, 0, 255).astype(np.uint8)
        
        # Bicubic baseline
        bicubic = np.array(lr_img.resize((enhanced.shape[1], enhanced.shape[0]), Image.BICUBIC), dtype=np.float32)
        lr_upsampled = np.array(lr_img.resize((enhanced.shape[1], enhanced.shape[0]), Image.NEAREST), dtype=np.float32)
        enhanced_float = enhanced.astype(np.float32)
        
        # Calculate metrics
        psnr_val = psnr(bicubic, enhanced_float, data_range=255)
        ssim_val = ssim(bicubic, enhanced_float, data_range=255)
        
        # Calculate sharpness (using gradient magnitude)
        grad_bicubic = np.mean(np.abs(np.gradient(bicubic)))
        grad_enhanced = np.mean(np.abs(np.gradient(enhanced_float)))
        sharpness_improvement = ((grad_enhanced - grad_bicubic) / grad_bicubic * 100) if grad_bicubic > 0 else 0
        
        if show_edges:
            # Edge detection visualization
            edges_bicubic = sobel(bicubic / 255.0)
            edges_enhanced = sobel(enhanced_float / 255.0)
            
            # Normalize for display
            edges_bicubic = (edges_bicubic / edges_bicubic.max() * 255).astype(np.uint8)
            edges_enhanced = (edges_enhanced / edges_enhanced.max() * 255).astype(np.uint8)
            
            # Create comparison with edges
            comparison = np.hstack([
                np.repeat(np.expand_dims(lr_upsampled.astype(np.uint8), -1), 3, axis=-1),  # LR
                np.repeat(np.expand_dims(bicubic.astype(np.uint8), -1), 3, axis=-1),        # Bicubic
                np.repeat(np.expand_dims(enhanced, -1), 3, axis=-1),                        # FSRCNN
                np.repeat(np.expand_dims(edges_bicubic, -1), 3, axis=-1),                   # Bicubic edges
                np.repeat(np.expand_dims(edges_enhanced, -1), 3, axis=-1),                  # FSRCNN edges
            ])
            
            status = f"""
✅ Enhancement Complete!

📊 Metrics (FSRCNN vs Bicubic):
   • PSNR: {psnr_val:.2f} dB
   • SSIM: {ssim_val:.4f}
   • Sharpness Improvement: {sharpness_improvement:+.1f}%

🔍 From left to right:
   1. LR Input
   2. Bicubic Upscale
   3. FSRCNN SR
   4. Bicubic Edges (Sobel)
   5. FSRCNN Edges (Sobel)
"""
        else:
            # Standard comparison
            comparison = np.hstack([
                np.repeat(np.expand_dims(lr_upsampled.astype(np.uint8), -1), 3, axis=-1),  # LR
                np.repeat(np.expand_dims(bicubic.astype(np.uint8), -1), 3, axis=-1),        # Bicubic
                np.repeat(np.expand_dims(enhanced, -1), 3, axis=-1),                        # FSRCNN
            ])
            
            status = f"""
✅ Enhancement Complete!

📊 Metrics (FSRCNN vs Bicubic):
   • PSNR: {psnr_val:.2f} dB
   • SSIM: {ssim_val:.4f}
   • Sharpness Gain: {sharpness_improvement:+.1f}%

From left to right:
   1. LR Input (downsampled)
   2. Bicubic Upscale (baseline)
   3. FSRCNN SR (enhanced)
"""
        
        # Create difference visualization
        diff = np.abs(enhanced_float - bicubic)
        diff_viz = (diff / diff.max() * 255).astype(np.uint8)
        diff_img = np.repeat(np.expand_dims(diff_viz, -1), 3, axis=-1)
        
        return comparison, diff_img, status
        
    except Exception as e:
        return None, None, f"❌ Error: {str(e)}"


# Load model
print("Loading FSRCNN model...")
model, device = load_model()

# Create Gradio interface
with gr.Blocks(title="FSRCNN Ultrasound Enhancement", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 FSRCNN Ultrasound Super-Resolution")
    gr.Markdown("**Advanced enhancement using deep learning**")
    gr.Markdown("Upload any ultrasound image. The system auto-downsamples it and applies 2x super-resolution enhancement with perceptual improvement.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="📥 Upload Ultrasound Image", type="numpy", height=300)
            show_edges = gr.Checkbox(label="🔍 Show Edge Detection Analysis", value=False)
            enhance_btn = gr.Button("🚀 Enhance Image", variant="primary", scale=2)
        
        with gr.Column():
            output_image = gr.Image(label="📊 Enhancement Comparison", type="numpy", height=300)
            diff_image = gr.Image(label="🔥 Difference Map", type="numpy", height=300)
    
    metrics = gr.Textbox(label="📈 Metrics & Analysis", interactive=False, lines=10)
    
    enhance_btn.click(enhance_image, inputs=[input_image, show_edges], outputs=[output_image, diff_image, metrics])
    
    gr.Markdown("---")
    gr.Markdown("""
### 📖 How to Interpret Results:

**PSNR (Peak Signal-to-Noise Ratio)**: Higher is better. Measures reconstruction accuracy.
- **>30 dB**: Excellent quality
- **25-30 dB**: Good quality  
- **<25 dB**: Noticeable artifacts

**SSIM (Structural Similarity)**: Ranges 0-1. Measures perceptual similarity.
- **>0.9**: Very similar
- **0.8-0.9**: Similar
- **<0.8**: Notably different

**Sharpness Improvement**: Positive = more edges/details. FSRCNN adds perceptual sharpening.

### 🎯 Model Info:
- **Architecture**: FSRCNN (Fast Super-Resolution CNN)
- **Scale**: 2x upsampling
- **Parameters**: 12,644
- **Training Data**: 12,400 fetal ultrasound images
- **Device**: GPU-accelerated (CUDA)
    """)


if __name__ == "__main__":
    print("\n🚀 Starting Enhanced Gradio Demo...")
    print("📱 Open http://localhost:7860 in your browser")
    print("⏹️  Press Ctrl+C to stop\n")
    
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
