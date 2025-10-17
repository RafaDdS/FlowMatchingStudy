import torch
import os
import re
import torch
import numpy as np
import matplotlib.pyplot as plt


def visualize_samples(model, device='cpu', n_samples=10):
    """Generate and visualize samples for each digit"""
    model.eval()
    fig, axes = plt.subplots(10, n_samples, figsize=(15, 15))
    
    for digit in range(10):
        samples = model.sample(n_samples, digit, device)
        samples = samples.cpu().numpy()
        
        for i in range(n_samples):
            ax = axes[digit, i]
            img = samples[i].reshape(28, 28)
            # Clip to [0, 1] for visualization
            img = np.clip(img, 0, 1)
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            if i == 0:
                ax.set_title(f'Digit {digit}', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('conditional_planar_flow_samples.png', dpi=150, bbox_inches='tight')
    print("Samples saved to 'conditional_planar_flow_samples.png'")
    plt.show()

def save_model(model, optimizer, epoch, scaler=None, scheduler=None, folder="checkpoints"):
    """Save model, optimizer, scaler, scheduler, and epoch info to disk."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"flowmatch_epoch{epoch}.pth")

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(state, path)
    print(f"✅ Saved checkpoint: {path}")

    # Keep only the 3 most recent checkpoints
    checkpoints = [f for f in os.listdir(folder) if f.endswith(".pth")]
    checkpoints.sort(key=_get_epoch_num)
    if len(checkpoints) > 3:
        old = checkpoints[:-3]
        for ck in old:
            os.remove(os.path.join(folder, ck))

def load_model(model, path="flow_matching_mnist.pth", device="cuda"):
    """Load model (and optimizer if provided) from disk."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"🔄 Loaded model from epoch {checkpoint['epoch']} ({path})")
    return checkpoint["epoch"]

def _get_epoch_num(filename):
    """Extract the epoch number from a checkpoint filename."""
    match = re.search(r"epoch(\d+)", filename)
    return int(match.group(1)) if match else -1

def load_latest_checkpoint(model, optimizer=None, scaler=None, scheduler=None, folder="checkpoints", device="cpu"):
    """Load the most recent checkpoint if available, including scaler and scheduler."""
    if not os.path.exists(folder):
        print("🆕 No checkpoint folder found. Starting fresh.")
        return 0

    checkpoints = [f for f in os.listdir(folder) if f.endswith(".pth")]
    if not checkpoints:
        print("🆕 No checkpoints found. Starting fresh.")
        return 0

    checkpoints.sort(key=_get_epoch_num)
    latest = checkpoints[-1]
    path = os.path.join(folder, latest)
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    print(f"🔄 Resumed from {path} (epoch {epoch})")
    return epoch