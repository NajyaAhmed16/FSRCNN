"""
Analyze overfitting by checking train vs validation losses
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

ckpt = torch.load('checkpoints/best_model.pth', map_location='cpu', weights_only=False)

if 'train_losses' in ckpt and 'val_losses' in ckpt:
    train_losses = ckpt['train_losses']
    val_losses = ckpt['val_losses']
    
    print(f'Training epochs: {len(train_losses)}')
    print(f'Validation epochs: {len(val_losses)}')
    print(f'\nFirst 5 epochs:')
    for i in range(min(5, len(train_losses))):
        print(f'  Epoch {i+1}: Train={train_losses[i]:.6f}, Val={val_losses[i]:.6f}')
    
    print(f'\nLast 5 epochs:')
    for i in range(max(0, len(train_losses)-5), len(train_losses)):
        print(f'  Epoch {i+1}: Train={train_losses[i]:.6f}, Val={val_losses[i]:.6f}')
    
    # Check if validation stopped improving
    best_val = min(val_losses)
    best_epoch = val_losses.index(best_val) + 1
    final_epoch = len(val_losses)
    
    print(f'\n📊 Best Performance:')
    print(f'  Best validation loss: {best_val:.6f} at epoch {best_epoch}')
    print(f'  Final validation loss: {val_losses[-1]:.6f} at epoch {final_epoch}')
    
    # Calculate overfitting indicator
    train_final = train_losses[-1]
    val_final = val_losses[-1]
    gap = val_final - train_final
    gap_percent = (gap / train_final * 100) if train_final > 0 else 0
    
    print(f'\n🔍 Overfitting Check:')
    print(f'  Train loss (final): {train_final:.6f}')
    print(f'  Val loss (final): {val_final:.6f}')
    print(f'  Gap: {gap:.6f} ({gap_percent:+.1f}%)')
    
    # Early stopping analysis
    epochs_since_best = final_epoch - best_epoch
    print(f'\n⏸️  Early Stopping Analysis:')
    print(f'  Epochs since best: {epochs_since_best}')
    if epochs_since_best > 10:
        print(f'  ⚠️  Model continued training {epochs_since_best} epochs after best result')
        improvement_after_best = ((val_losses[-1] - best_val) / best_val * 100)
        print(f'  Loss degradation since best: {improvement_after_best:+.2f}%')
    
    if gap_percent > 20:
        print(f'\n⚠️  OVERFITTING DETECTED! Val loss is {gap_percent:.1f}% higher than train loss')
    elif gap_percent > 10:
        print(f'\n⚠️  Mild overfitting. Val loss is {gap_percent:.1f}% higher than train loss')
    else:
        print(f'\n✅ No significant overfitting. Gap: {gap_percent:+.1f}%')
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss', marker='o', markersize=4, linewidth=2)
    plt.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss', marker='s', markersize=4, linewidth=2)
    plt.axvline(best_epoch, color='red', linestyle='--', alpha=0.7, linewidth=2, label=f'Best Val (Epoch {best_epoch})')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training vs Validation Loss - Overfitting Analysis', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('overfitting_analysis.png', dpi=150, bbox_inches='tight')
    print(f'\n✅ Saved: overfitting_analysis.png')
    
    # PSNR analysis
    if 'psnr_history' in ckpt:
        psnr_hist = ckpt['psnr_history']
        print(f'\n📈 PSNR History:')
        print(f'  Best PSNR: {max(psnr_hist):.2f} dB')
        print(f'  Final PSNR: {psnr_hist[-1]:.2f} dB')
        best_psnr_epoch = psnr_hist.index(max(psnr_hist)) + 1
        print(f'  Best at epoch: {best_psnr_epoch}')
    
else:
    print('No loss history found in checkpoint')
