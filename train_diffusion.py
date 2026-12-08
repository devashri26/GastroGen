"""
GastroLens - Module 4: Denoising Diffusion Probabilistic Model (DDPM) Training Script
Trains a Conditional Residual U-Net with Self-Attention and Classifier-Free Guidance (CFG)
on the Kvasir-v2 gastrointestinal dataset for 100 epochs.
"""

import os
import sys
import math
import time
import json
import random
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid

# =====================================================================
# 1. HARMONIC EMBEDDINGS & NEURAL ARCHITECTURE
# =====================================================================

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal harmonic timestep embedding (Vaswani et al.)."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ConvBlock(nn.Module):
    """GroupNorm + SiLU + 3x3 Conv."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        num_groups = 8 if out_ch >= 8 else 1
        self.norm = nn.GroupNorm(num_groups, in_ch)
        self.act = nn.SiLU()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        return self.conv(self.act(self.norm(x)))


class ResBlock(nn.Module):
    """Residual block with time + class conditioning injection."""
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.block1 = ConvBlock(in_ch, out_ch)
        self.block2 = ConvBlock(out_ch, out_ch)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        time_proj = self.time_mlp(time_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + time_proj
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    """Spatial Self-Attention at bottleneck resolutions."""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        num_groups = 8 if channels >= 8 else 1
        self.norm = nn.GroupNorm(num_groups, channels)
        self.mha = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        norm_x = self.norm(x)
        flat = norm_x.view(b, c, h * w).permute(0, 2, 1)
        attn_out, _ = self.mha(flat, flat, flat)
        out = attn_out.permute(0, 2, 1).view(b, c, h, w)
        return x + out


class ConditionalUNet(nn.Module):
    """
    Conditional Residual U-Net Denoiser for 128x128 gastrointestinal images.
    Supports Classifier-Free Guidance (CFG) through null-class embedding.
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=64, num_classes=8):
        super().__init__()
        self.num_classes = num_classes
        time_dim = base_channels * 4

        # Timestep conditioning MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Class conditioning embedding (num_classes + 1 for unconditional token)
        self.class_emb = nn.Embedding(num_classes + 1, time_dim)

        # Encoder (Downsampling)
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.down1 = ResBlock(base_channels, base_channels, time_dim)          # 128x128
        self.down_sample1 = nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1)  # -> 64x64

        self.down2 = ResBlock(base_channels * 2, base_channels * 2, time_dim)      # 64x64
        self.down_sample2 = nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1) # -> 32x32

        self.down3 = ResBlock(base_channels * 4, base_channels * 4, time_dim)      # 32x32
        self.down_sample3 = nn.Conv2d(base_channels * 4, base_channels * 4, 4, 2, 1) # -> 16x16

        # Bottleneck (16x16 with attention)
        self.mid1 = ResBlock(base_channels * 4, base_channels * 4, time_dim)
        self.mid_attn = SelfAttention(base_channels * 4, num_heads=4)
        self.mid2 = ResBlock(base_channels * 4, base_channels * 4, time_dim)

        # Decoder (Upsampling with skip connections)
        self.up_sample3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1)
        )
        self.up3 = ResBlock(base_channels * 8, base_channels * 4, time_dim)

        self.up_sample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1)
        )
        self.up2 = ResBlock(base_channels * 4, base_channels * 2, time_dim)

        self.up_sample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        )
        self.up1 = ResBlock(base_channels * 2, base_channels, time_dim)

        # Output projection predicting noise epsilon
        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, out_channels, 3, padding=1)

    def forward(self, x, timesteps, class_labels=None):
        time_emb = self.time_mlp(timesteps)
        if class_labels is not None:
            time_emb = time_emb + self.class_emb(class_labels)

        # Down
        x0 = self.init_conv(x)
        s1 = self.down1(x0, time_emb)
        s2 = self.down2(self.down_sample1(s1), time_emb)
        s3 = self.down3(self.down_sample2(s2), time_emb)

        # Mid
        m = self.down_sample3(s3)
        m = self.mid1(m, time_emb)
        m = self.mid_attn(m)
        m = self.mid2(m, time_emb)

        # Up
        u3 = self.up_sample3(m)
        u3 = torch.cat([u3, s3], dim=1)
        u3 = self.up3(u3, time_emb)

        u2 = self.up_sample2(u3)
        u2 = torch.cat([u2, s2], dim=1)
        u2 = self.up2(u2, time_emb)

        u1 = self.up_sample1(u2)
        u1 = torch.cat([u1, s1], dim=1)
        u1 = self.up1(u1, time_emb)

        return self.out_conv(self.out_act(self.out_norm(u1)))


# =====================================================================
# 2. DIFFUSION FORWARD SCHEDULE & DDIM SAMPLER
# =====================================================================

class DiffusionSchedule:
    def __init__(self, timesteps=300, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_alpha_bar * x_start + sqrt_one_minus_alpha_bar * noise


def denormalize(t):
    return ((t + 1.0) * 0.5).clamp(0.0, 1.0)


@torch.no_grad()
def p_sample_ddim(model, shape, class_labels, schedule, ddim_steps=30, cfg_scale=2.5, device="cpu", return_intermediates=False):
    model.eval()
    b = shape[0]
    img = torch.randn(shape, device=device)
    step_indices = np.linspace(0, schedule.timesteps - 1, ddim_steps, dtype=int)
    step_pairs = list(zip(step_indices[:-1], step_indices[1:]))[::-1]

    intermediates = [denormalize(img.clone())]
    use_amp = torch.cuda.is_available() and device.type == "cuda"
    for prev_step, curr_step in step_pairs:
        t_curr = torch.full((b,), curr_step, device=device, dtype=torch.long)
        with torch.cuda.amp.autocast(enabled=use_amp):
            if cfg_scale > 1.0 and class_labels is not None:
                null_labels = torch.full_like(class_labels, fill_value=model.num_classes)
                batch_x = torch.cat([img, img], dim=0)
                batch_t = torch.cat([t_curr, t_curr], dim=0)
                batch_c = torch.cat([class_labels, null_labels], dim=0)
                eps_both = model(batch_x, batch_t, batch_c)
                eps_cond, eps_uncond = eps_both.chunk(2, dim=0)
                eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
            else:
                eps = model(img, t_curr, class_labels)

        alpha_bar_curr = schedule.alphas_cumprod[curr_step]
        alpha_bar_prev = schedule.alphas_cumprod[prev_step]

        pred_x0 = (img - torch.sqrt(1.0 - alpha_bar_curr) * eps) / torch.sqrt(alpha_bar_curr)
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev, min=0.0)) * eps
        img = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt
        intermediates.append(denormalize(img.clone()))

    final_samples = denormalize(img).clamp(0.0, 1.0)
    if return_intermediates:
        return final_samples, intermediates
    return final_samples


# =====================================================================
# 3. MAIN TRAINING & EVALUATION PIPELINE
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="GastroLens Diffusion 100-Epoch Training")
    parser.add_argument("--data_dir", type=str, default="./data_dir", help="Path to Kvasir-v2 dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--img_size", type=int, default=128, help="Image resolution (default: 128)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--timesteps", type=int, default=300, help="Diffusion timesteps T (default: 300)")
    parser.add_argument("--force_retrain", action="store_true", help="Force retraining from scratch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"============================================================", flush=True)
    print(f"   GastroLens - Diffusion Model Training Pipeline", flush=True)
    print(f"============================================================", flush=True)
    print(f"Device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB", flush=True)
        torch.backends.cudnn.benchmark = True

    # Directories
    MODEL_DIR = "./models/diffusion"
    METRICS_DIR = "./metrics/diffusion"
    PLOTS_DIR = "./plots/diffusion"
    SYNTH_DIR = "./synthetic_data/diffusion"
    for d in [MODEL_DIR, METRICS_DIR, PLOTS_DIR, SYNTH_DIR]:
        os.makedirs(d, exist_ok=True)

    CHECKPOINT_PATH = os.path.join(MODEL_DIR, "diffusion_best.pth")
    LOSS_LOG_PATH = os.path.join(METRICS_DIR, "training_loss_log.csv")
    METRICS_PATH = os.path.join(METRICS_DIR, "evaluation_metrics.json")
    PER_CLASS_METRICS_PATH = os.path.join(METRICS_DIR, "per_class_metrics.json")

    # Reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Dataset
    data_path = args.data_dir
    if not os.path.exists(data_path):
        print(f"ERROR: Dataset directory '{data_path}' not found!", flush=True)
        sys.exit(1)

    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    raw_dataset = datasets.ImageFolder(root=data_path, transform=train_transform)
    class_names = raw_dataset.classes
    num_classes = len(class_names)
    print(f"Loaded {len(raw_dataset)} images across {num_classes} classes: {class_names}", flush=True)

    val_size = int(len(raw_dataset) * 0.1)
    train_size = len(raw_dataset) - val_size
    train_dataset, val_dataset = random_split(
        raw_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    val_dataset.dataset.transform = eval_transform

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}", flush=True)

    # Initialize model and schedule
    model = ConditionalUNet(in_channels=3, out_channels=3, base_channels=64, num_classes=num_classes).to(device)
    schedule = DiffusionSchedule(timesteps=args.timesteps, beta_start=1e-4, beta_end=0.02, device=device)
    print(f"Conditional U-Net parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    # Check if already trained
    if os.path.exists(CHECKPOINT_PATH) and not args.force_retrain:
        print(f"Found existing checkpoint at {CHECKPOINT_PATH}.", flush=True)
        print("Loading weights (use --force_retrain to retrain)...", flush=True)
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from Epoch {checkpoint['epoch']} (val_loss: {checkpoint['val_loss']:.5f})", flush=True)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
        best_val_loss = float("inf")
        history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": [], "epoch_time_sec": []}

        print(f"\nTraining Diffusion Model for {args.epochs} Epochs...", flush=True)
        for epoch in range(1, args.epochs + 1):
            model.train()
            start_time = time.time()
            running_train_loss = 0.0

            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                b = imgs.size(0)

                # CFG label dropout (15%)
                mask = torch.rand(b, device=device) < 0.15
                labels = torch.where(mask, torch.tensor(num_classes, device=device), labels)

                t = torch.randint(0, schedule.timesteps, (b,), device=device).long()
                noise = torch.randn_like(imgs)
                noisy_imgs = schedule.q_sample(imgs, t, noise)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    pred_noise = model(noisy_imgs, t, labels)
                    loss = F.smooth_l1_loss(pred_noise, noise)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                running_train_loss += loss.item() * b

            lr_scheduler.step()
            epoch_time = time.time() - start_time
            train_loss = running_train_loss / len(train_dataset)

            # Validation evaluation
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for v_imgs, v_labels in val_loader:
                    v_imgs, v_labels = v_imgs.to(device), v_labels.to(device)
                    b = v_imgs.size(0)
                    t = torch.randint(0, schedule.timesteps, (b,), device=device).long()
                    noise = torch.randn_like(v_imgs)
                    noisy = schedule.q_sample(v_imgs, t, noise)
                    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                        pred = model(noisy, t, v_labels)
                        v_loss = F.smooth_l1_loss(pred, noise)
                    total_val_loss += v_loss.item() * b
            val_loss = total_val_loss / len(val_dataset)

            cur_lr = optimizer.param_groups[0]["lr"]
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr"].append(cur_lr)
            history["epoch_time_sec"].append(epoch_time)

            print(f"Epoch {epoch:3d}/{args.epochs} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | lr={cur_lr:.6f} | {epoch_time:.1f}s", flush=True)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "class_names": class_names,
                    "timesteps": args.timesteps,
                    "img_size": args.img_size
                }, CHECKPOINT_PATH)

            pd.DataFrame(history).to_csv(LOSS_LOG_PATH, index=False)

        print(f"\nTraining completed! Best val_loss={best_val_loss:.5f}", flush=True)

        # Plot loss curve
        plt.figure(figsize=(9, 4))
        plt.plot(history["epoch"], history["train_loss"], label="Train Loss (Huber)", color="#1f77b4", lw=2)
        plt.plot(history["epoch"], history["val_loss"], label="Val Loss", color="#ff7f0e", lw=2, linestyle="--")
        plt.title("GastroLens Diffusion — 100 Epochs Training Curve", fontsize=11, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Noise Prediction Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "loss_curve.png"), dpi=150)
        plt.close()

    # =====================================================================
    # 4. GENERATION OF SAMPLES & QUANTITATIVE EVALUATION
    # =====================================================================
    print("\nGenerating sample visualizations and evaluating metrics...", flush=True)
    model.eval()

    # 1. Multi-class synthesis grid (8 classes x 4 samples)
    n_per_class = 4
    fig, axes = plt.subplots(num_classes, n_per_class, figsize=(3 * n_per_class, 2.5 * num_classes))
    for c_idx in range(num_classes):
        c_name = class_names[c_idx]
        lbls = torch.full((n_per_class,), c_idx, device=device, dtype=torch.long)
        syn_imgs = p_sample_ddim(model, shape=(n_per_class, 3, args.img_size, args.img_size), class_labels=lbls, schedule=schedule, ddim_steps=30, cfg_scale=2.5, device=device)
        for j in range(n_per_class):
            img_np = syn_imgs[j].permute(1, 2, 0).cpu().numpy()
            ax = axes[c_idx, j]
            ax.imshow(img_np)
            ax.axis("off")
            if j == 0:
                ax.set_title(c_name, fontsize=10, loc="left", fontweight="bold")

    plt.suptitle("GastroLens Diffusion — Multi-Class Endoscopy Synthesis (8 Classes x 4 Samples)", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_conditional_samples.png"), dpi=150)
    plt.close()
    print(f"Saved class-conditional samples to {PLOTS_DIR}/class_conditional_samples.png", flush=True)

    # 2. Reverse Denoising Progression
    target_class_idx = class_names.index("polyps") if "polyps" in class_names else 0
    label_tensor = torch.tensor([target_class_idx], device=device, dtype=torch.long)
    _, trajectory = p_sample_ddim(model, shape=(1, 3, args.img_size, args.img_size), class_labels=label_tensor, schedule=schedule, ddim_steps=30, cfg_scale=2.5, device=device, return_intermediates=True)
    indices = np.linspace(0, len(trajectory) - 1, 8, dtype=int)
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.8))
    for i, idx in enumerate(indices):
        snap = trajectory[idx].squeeze(0).permute(1, 2, 0).cpu().numpy()
        axes[i].imshow(snap)
        axes[i].set_title(f"{int((i / 7) * 100)}%")
        axes[i].axis("off")
    plt.suptitle(f"Reverse Denoising Progression -> Synthesized Class: '{class_names[target_class_idx]}'")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "denoising_progression.png"), dpi=150)
    plt.close()
    print(f"Saved denoising progression to {PLOTS_DIR}/denoising_progression.png", flush=True)

    # 3. Spherical Linear Interpolation (SLERP)
    def slerp(val, low, high):
        omega = torch.acos(torch.clamp(torch.sum(low * high) / (torch.norm(low) * torch.norm(high)), -1.0, 1.0))
        so = torch.sin(omega)
        if so.abs() < 1e-4:
            return (1.0 - val) * low + val * high
        return torch.sin((1.0 - val) * omega) / so * low + torch.sin(val * omega) / so * high

    z1 = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    z2 = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    target_c = torch.tensor([0], device=device, dtype=torch.long)
    alphas = np.linspace(0.0, 1.0, 8)
    interp_samples = []
    step_indices = np.linspace(0, schedule.timesteps - 1, 25, dtype=int)
    step_pairs = list(zip(step_indices[:-1], step_indices[1:]))[::-1]

    with torch.no_grad():
        for alpha in alphas:
            z_alpha = slerp(float(alpha), z1, z2)
            img_curr = z_alpha.clone()
            for p_step, c_step in step_pairs:
                t_t = torch.tensor([c_step], device=device, dtype=torch.long)
                eps = model(img_curr, t_t, target_c)
                ab_c = schedule.alphas_cumprod[c_step]
                ab_p = schedule.alphas_cumprod[p_step]
                pred_x0 = (img_curr - torch.sqrt(1.0 - ab_c) * eps) / torch.sqrt(ab_c)
                pred_x0 = pred_x0.clamp(-1.0, 1.0)
                dir_xt = torch.sqrt(torch.clamp(1.0 - ab_p, min=0.0)) * eps
                img_curr = torch.sqrt(ab_p) * pred_x0 + dir_xt
            interp_samples.append(denormalize(img_curr).squeeze(0))

    fig, axes = plt.subplots(1, 8, figsize=(16, 2.5))
    for i in range(8):
        axes[i].imshow(interp_samples[i].permute(1, 2, 0).cpu().numpy())
        axes[i].axis("off")
        axes[i].set_title(f"α = {alphas[i]:.2f}")
    plt.suptitle("Spherical Linear Interpolation (SLERP) in Noise Space")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "noise_interpolation.png"), dpi=150)
    plt.close()
    print(f"Saved noise interpolation to {PLOTS_DIR}/noise_interpolation.png", flush=True)

    # 4. Quantitative Evaluation against validation set
    n_eval_samples = 15
    per_class_metrics = {}
    all_ssim, all_psnr, all_mse = [], [], []

    for c_idx, cname in enumerate(class_names):
        c_synth_dir = os.path.join(SYNTH_DIR, cname)
        os.makedirs(c_synth_dir, exist_ok=True)

        gt_imgs = []
        for img, lbl in val_dataset:
            if lbl == c_idx:
                gt_imgs.append(denormalize(img).permute(1, 2, 0).cpu().numpy())
            if len(gt_imgs) >= n_eval_samples:
                break

        lbl_batch = torch.full((n_eval_samples,), c_idx, device=device, dtype=torch.long)
        syn_batch = p_sample_ddim(model, shape=(n_eval_samples, 3, args.img_size, args.img_size), class_labels=lbl_batch, schedule=schedule, ddim_steps=30, cfg_scale=2.5, device=device)

        c_ssims, c_psnrs, c_mses = [], [], []
        for i in range(len(gt_imgs)):
            syn_np = syn_batch[i].permute(1, 2, 0).cpu().numpy()
            gt_np = gt_imgs[i]

            save_image(syn_batch[i], os.path.join(c_synth_dir, f"syn_{i:03d}.png"))
            mse_val = float(np.mean((gt_np - syn_np) ** 2))
            psnr_val = float(psnr_fn(gt_np, syn_np, data_range=1.0))
            ssim_val = float(ssim_fn(gt_np, syn_np, data_range=1.0, channel_axis=2))

            c_mses.append(mse_val)
            c_psnrs.append(psnr_val)
            c_ssims.append(ssim_val)

        mean_ssim = float(np.mean(c_ssims))
        mean_psnr = float(np.mean(c_psnrs))
        mean_mse = float(np.mean(c_mses))

        per_class_metrics[cname] = {
            "SSIM": round(mean_ssim, 4),
            "PSNR_dB": round(mean_psnr, 2),
            "MSE": round(mean_mse, 6),
            "ssim": round(mean_ssim, 4),
            "psnr_db": round(mean_psnr, 2),
            "mse": round(mean_mse, 6)
        }
        all_ssim.extend(c_ssims)
        all_psnr.extend(c_psnrs)
        all_mse.extend(c_mses)

    overall_metrics = {
        "MSE": float(np.mean(all_mse)),
        "PSNR": float(np.mean(all_psnr)),
        "SSIM": float(np.mean(all_ssim))
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(overall_metrics, f, indent=2)

    with open(PER_CLASS_METRICS_PATH, "w") as f:
        json.dump(per_class_metrics, f, indent=2)

    print(f"\n============================================================", flush=True)
    print(f"   Evaluation Results Summary", flush=True)
    print(f"============================================================", flush=True)
    print(f"Overall SSIM : {overall_metrics['SSIM']:.4f}", flush=True)
    print(f"Overall PSNR : {overall_metrics['PSNR']:.2f} dB", flush=True)
    print(f"Overall MSE  : {overall_metrics['MSE']:.6f}", flush=True)
    print(f"Saved metrics to: {METRICS_PATH}", flush=True)
    print(f"Saved per-class metrics to: {PER_CLASS_METRICS_PATH}", flush=True)
    print(f"Saved synthetic dataset to: {SYNTH_DIR}", flush=True)
    print(f"Pipeline successfully completed!", flush=True)


if __name__ == "__main__":
    main()
