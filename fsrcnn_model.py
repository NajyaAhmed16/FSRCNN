import torch
import torch.nn as nn
import torch.nn.functional as F


class FSRCNN(nn.Module):
    """
    Fast Super-Resolution Convolutional Neural Network (FSRCNN)
    
    Architecture:
    1. Feature Extraction
    2. Shrinking 
    3. Non-linear Mapping (multiple layers)
    4. Expanding
    5. Deconvolution (Sub-pixel convolution)
    """
    
    def __init__(self, scale_factor=2, num_channels=1, d=56, s=12, m=4):
        """
        Args:
            scale_factor: upscaling factor (2, 3, or 4)
            num_channels: number of input channels (1 for grayscale)
            d: number of filters in feature extraction and expanding layers
            s: number of filters in shrinking and non-linear mapping layers  
            m: number of non-linear mapping layers
        """
        super(FSRCNN, self).__init__()
        
        self.scale_factor = scale_factor
        
        # 1. Feature Extraction Layer
        self.feature_extraction = nn.Conv2d(
            num_channels, d, kernel_size=5, padding=2
        )
        self.prelu1 = nn.PReLU()
        
        # 2. Shrinking Layer
        self.shrinking = nn.Conv2d(d, s, kernel_size=1)
        self.prelu2 = nn.PReLU()
        
        # 3. Non-linear Mapping Layers
        self.mapping = nn.Sequential()
        for i in range(m):
            self.mapping.add_module(
                f'mapping_{i}', 
                nn.Conv2d(s, s, kernel_size=3, padding=1)
            )
            self.mapping.add_module(
                f'prelu_{i}', 
                nn.PReLU()
            )
        
        # 4. Expanding Layer
        self.expanding = nn.Conv2d(s, d, kernel_size=1)
        self.prelu3 = nn.PReLU()
        
        # 5. Deconvolution Layer (Sub-pixel convolution)
        self.deconv = nn.ConvTranspose2d(
            d, num_channels, 
            kernel_size=9, 
            stride=scale_factor, 
            padding=4, 
            output_padding=scale_factor-1
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.PReLU):
                nn.init.constant_(m.weight, 0.2)
    
    def forward(self, x):
        """Forward pass with residual learning"""
        # First, upsample input using transposed convolution as residual
        residual = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        
        # Feature extraction with PReLU activation
        out = self.prelu1(self.feature_extraction(x))
        
        # Shrinking with PReLU activation
        out = self.prelu2(self.shrinking(out))
        
        # Non-linear mapping layers with PReLU activations
        out = self.mapping(out)
        
        # Expanding with PReLU activation
        out = self.prelu3(self.expanding(out))
        
        # Deconvolution (final upsampling)
        out = self.deconv(out)
        
        # Add residual connection (upsampled input)
        out = out + residual
        
        # Clamp output to valid range
        out = torch.clamp(out, 0, 1)
        
        return out


# Test function
def test_fsrcnn():
    """Test the FSRCNN model"""
    model = FSRCNN(scale_factor=2, num_channels=1)
    
    # Create dummy input (batch_size=1, channels=1, height=64, width=64)
    x = torch.randn(1, 1, 64, 64)
    
    with torch.no_grad():
        output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Scale factor: {output.shape[-1] // x.shape[-1]}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")


if __name__ == "__main__":
    test_fsrcnn()