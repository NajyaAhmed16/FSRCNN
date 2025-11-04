"""
Simple Gradio Demo for FSRCNN Ultrasound Enhancement
Minimal dependencies to avoid import chain issues
"""

import gradio as gr
import torch
import numpy as np
from PIL import Image
import os

from fsrcnn_model import FSRCNN


def load_model():
    """Load the trained FSRCNN model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FSRCNN(scale_factor=2, num_channels=1).to(device)
    
    model_path = 'checkpoints/best_model.pth'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train first: python train_fsrcnn.py")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    psnr = checkpoint.get('psnr', 'N/A')
    print(f"✅ Model loaded! Training PSNR: {psnr} dB")
    
    return model, device


def enhance_image(input_image):
    """Enhance an image using FSRCNN"""
    if input_image is None:
        return None, "Please upload an image first"
    
    try:
        # Convert to grayscale
        img = Image.fromarray(input_image).convert('L')
        
        # Downsample to create LR input (model expects low-res input to upscale)
        lr_size = (img.width // 2, img.height // 2)
        lr_img = img.resize(lr_size, Image.BICUBIC)
        
        # Convert LR to tensor
        lr_array = np.array(lr_img, dtype=np.float32) / 255.0
        lr_tensor = torch.from_numpy(lr_array).unsqueeze(0).unsqueeze(0).to(device)
        
        # Inference (2x upscaling)
        with torch.no_grad():
            output = model(lr_tensor)
        
        # Convert back to image
        enhanced = output.squeeze().cpu().numpy()
        enhanced = np.clip(enhanced * 255, 0, 255).astype(np.uint8)
        
        # Resize LR to match enhanced for comparison
        original_resized = np.array(lr_img.resize((enhanced.shape[1], enhanced.shape[0]), Image.NEAREST))
        
        # Also create bicubic upscale for comparison
        bicubic = lr_img.resize((enhanced.shape[1], enhanced.shape[0]), Image.BICUBIC)
        bicubic_array = np.array(bicubic)
        
        # Create comparison (all same size now)
        comparison = np.hstack([
            np.repeat(np.expand_dims(original_resized, -1), 3, axis=-1),  # LR input (gray to RGB)
            np.repeat(np.expand_dims(bicubic_array, -1), 3, axis=-1),     # Bicubic upscale (gray to RGB)
            np.repeat(np.expand_dims(enhanced, -1), 3, axis=-1)           # FSRCNN 2x SR (gray to RGB)
        ])
        
        return comparison, f"✅ Enhanced! LR: {lr_img.size} → SR: {enhanced.shape[1]}x{enhanced.shape[0]}"
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"


# Load model once on startup
print("Loading FSRCNN model...")
model, device = load_model()

# Create Gradio interface
with gr.Blocks(title="FSRCNN Ultrasound Enhancement") as demo:
    gr.Markdown("# 🔬 FSRCNN Ultrasound Image Enhancement")
    gr.Markdown("**How it works**: Upload an image → Auto-downsampled to LR → FSRCNN upscales 2x with enhancement")
    gr.Markdown("**Comparison**: Left: Low-Res Input | Middle: Bicubic Upscale | Right: FSRCNN 2x Super-Resolution")
    
    with gr.Row():
        input_image = gr.Image(label="Upload Ultrasound Image", type="numpy")
        output_image = gr.Image(label="Enhancement Comparison", type="numpy")
    
    status = gr.Textbox(label="Status", interactive=False, value="Ready!")
    
    enhance_btn = gr.Button("Enhance Image", variant="primary")
    enhance_btn.click(enhance_image, inputs=[input_image], outputs=[output_image, status])
    
    gr.Markdown("---")
    gr.Markdown("**Model Info**: FSRCNN 2x upscaler trained on 12,400 fetal ultrasound images. Scale: 2x | Params: 12,644")


if __name__ == "__main__":
    print("\n🚀 Starting Gradio web server...")
    print("📱 Open http://localhost:7860 in your browser")
    print("⏹️  Press Ctrl+C to stop the server\n")
    
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
