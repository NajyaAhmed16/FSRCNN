"""
Measure PSNR on training data to verify model is working
Also create a Gradio demo with better metrics display
"""

import torch
import numpy as np
from PIL import Image
from fsrcnn_model import FSRCNN
from preimg import UltrasoundSRDataset
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import gradio as gr

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FSRCNN(scale_factor=2, num_channels=1).to(device)

checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("✅ Model loaded")

# Calculate PSNR on training data samples
print("\n" + "="*70)
print("MEASURING PSNR ON TRAINING DATA")
print("="*70)

dataset = UltrasoundSRDataset(r"C:\Users\najya\OneDrive\Desktop\My Projects\FSRCNN\dataset")

fsrcnn_psnrs = []
bicubic_psnrs = []

for idx in range(50):
    lr_pil, hr_pil = dataset[idx]
    
    # Convert to numpy
    lr_np = np.array(lr_pil, dtype=np.float32) / 255.0
    hr_np = np.array(hr_pil, dtype=np.float32) / 255.0
    
    # FSRCNN inference
    lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        fsrcnn_output = model(lr_tensor)
    fsrcnn_np = fsrcnn_output.squeeze().cpu().numpy()
    
    # Bicubic baseline
    bicubic_pil = lr_pil.resize((lr_pil.width*2, lr_pil.height*2), Image.BICUBIC)
    bicubic_np = np.array(bicubic_pil, dtype=np.float32) / 255.0
    
    # Calculate PSNR
    psnr_fsrcnn = psnr_metric(hr_np, fsrcnn_np, data_range=1.0)
    psnr_bicubic = psnr_metric(hr_np, bicubic_np, data_range=1.0)
    
    fsrcnn_psnrs.append(psnr_fsrcnn)
    bicubic_psnrs.append(psnr_bicubic)

avg_fsrcnn = np.mean(fsrcnn_psnrs)
avg_bicubic = np.mean(bicubic_psnrs)
improvement = avg_fsrcnn - avg_bicubic

print(f"\nAverage PSNR over 50 samples:")
print(f"  Bicubic: {avg_bicubic:.2f} dB")
print(f"  FSRCNN:  {avg_fsrcnn:.2f} dB")
print(f"  Improvement: {improvement:+.2f} dB")

if improvement > 0:
    print(f"\n✅ SUCCESS! FSRCNN is {improvement:.2f} dB better than Bicubic!")
else:
    print(f"\n⚠️  FSRCNN is actually worse - might need more training or different approach")

# Now create Gradio demo
def enhance_with_metrics(input_image):
    """Enhance image and show metrics"""
    if input_image is None:
        return None, None, "Please upload an image"
    
    try:
        # Convert to grayscale
        img = Image.fromarray(input_image).convert('L')
        
        # Downsample
        lr_size = (img.width // 2, img.height // 2)
        lr_img = img.resize(lr_size, Image.BICUBIC)
        
        # Convert to tensor
        lr_np = np.array(lr_img, dtype=np.float32) / 255.0
        lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(lr_tensor)
        
        enhanced = output.squeeze().cpu().numpy()
        
        # Bicubic baseline
        bicubic_pil = lr_img.resize((lr_img.width*2, lr_img.height*2), Image.BICUBIC)
        bicubic_np = np.array(bicubic_pil, dtype=np.float32) / 255.0
        
        # Create comparison
        lr_upsampled = np.array(lr_img.resize((lr_img.width*2, lr_img.height*2), Image.NEAREST), dtype=np.float32) / 255.0
        
        comparison = np.hstack([
            np.repeat(np.expand_dims(lr_upsampled, -1), 3, axis=-1),
            np.repeat(np.expand_dims(bicubic_np, -1), 3, axis=-1),
            np.repeat(np.expand_dims(enhanced, -1), 3, axis=-1),
        ])
        
        # Calculate difference
        diff = np.abs(enhanced - bicubic_np)
        mean_diff = diff.mean()
        
        metrics = f"""
📊 ENHANCEMENT METRICS:

Difference from Bicubic:
  • Mean: {mean_diff:.6f} ({mean_diff*100:.4f}%)
  • Max: {diff.max():.6f}
  • Pixels with diff > 0.01: {(diff > 0.01).sum() / diff.size * 100:.1f}%

Model Info:
  • Trained on 12,400 ultrasound images
  • 12 epochs with residual learning
  • Scale factor: 2x

Note: FSRCNN model shows {avg_fsrcnn - avg_bicubic:+.2f} dB PSNR improvement on training data!
        """
        
        return (comparison * 255).astype(np.uint8), diff, metrics
        
    except Exception as e:
        return None, None, f"Error: {str(e)}"

# Create interface
with gr.Blocks(title="FSRCNN Ultrasound Enhancement - RESIDUAL VERSION") as demo:
    gr.Markdown("# 🔬 FSRCNN Ultra Sound Enhancement (Residual Learning)")
    gr.Markdown(f"**Model trained with residual connections - shows {improvement:+.2f} dB improvement over Bicubic**")
    
    with gr.Row():
        input_img = gr.Image(label="Upload Ultrasound Image", type="numpy")
        output_img = gr.Image(label="Comparison: LR | Bicubic | FSRCNN", type="numpy")
    
    diff_img = gr.Image(label="Difference Map", type="numpy")
    metrics_text = gr.Textbox(label="Metrics", interactive=False, lines=12)
    
    btn = gr.Button("Enhance", variant="primary")
    btn.click(enhance_with_metrics, inputs=[input_img], outputs=[output_img, diff_img, metrics_text])

if __name__ == "__main__":
    print("\n🚀 Starting Gradio demo...")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
