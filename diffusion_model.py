"""
GastroGen / GastroLens — Conditional Diffusion Model (DDPM / DDIM) Inference Engine
Official PyTorch Implementation for 8-Class Endoscopic Pathology Synthesis

Architecture: Multi-scale Conditional Residual U-Net (9.78M parameters)
Conditioning: Timestep Sinusoidal Embeddings + Class Embeddings + Classifier-Free Guidance (CFG)
Sampling: Fast Denoising Diffusion Implicit Models (DDIM, 20-50 steps)
"""

import os
import io
import time
import json
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

# Import the exact trained network architecture and schedules
from train_diffusion import (
    ConditionalUNet,
    DiffusionSchedule,
    denormalize
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "models", "diffusion", "diffusion_best.pth")
METRICS_PATH = os.path.join(ROOT_DIR, "metrics", "diffusion", "evaluation_metrics.json")
PER_CLASS_METRICS_PATH = os.path.join(ROOT_DIR, "metrics", "diffusion", "per_class_metrics.json")
LOSS_LOG_PATH = os.path.join(ROOT_DIR, "metrics", "diffusion", "training_loss_log.csv")

CLASS_NAMES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis"
]

DIFFUSION_CLASSES = [
    {
        "id": "polyps",
        "name": "Polyps",
        "category": "Pathological",
        "ssim": 0.1973,
        "psnr": 9.85,
        "mse": 0.1043,
        "description": "Circumscribed adenomatous mucosal neoplasms with distinctive glandular architecture."
    },
    {
        "id": "ulcerative-colitis",
        "name": "Ulcerative Colitis",
        "category": "Pathological",
        "ssim": 0.1151,
        "psnr": 9.24,
        "mse": 0.1197,
        "description": "Diffuse mucosal erythema, granularity, contact friability, and micro-ulcerations."
    },
    {
        "id": "esophagitis",
        "name": "Esophagitis",
        "category": "Pathological",
        "ssim": 0.3105,
        "psnr": 11.48,
        "mse": 0.0736,
        "description": "Longitudinal mucosal breaks and distal esophageal erosion from acid reflux."
    },
    {
        "id": "normal-cecum",
        "name": "Normal Cecum",
        "category": "Anatomical",
        "ssim": 0.1646,
        "psnr": 10.00,
        "mse": 0.1006,
        "description": "Healthy proximal colonic landmark showing distinct appendiceal orifice and mucosal folds."
    },
    {
        "id": "normal-pylorus",
        "name": "Normal Pylorus",
        "category": "Anatomical",
        "ssim": 0.3856,
        "psnr": 12.16,
        "mse": 0.0644,
        "description": "Circular gastric muscular sphincter aperture with glistening specular highlights."
    },
    {
        "id": "normal-z-line",
        "name": "Normal Z-Line",
        "category": "Anatomical",
        "ssim": 0.3293,
        "psnr": 11.46,
        "mse": 0.0742,
        "description": "Sharp squamocolumnar mucosal demarcation at the gastroesophageal junction."
    },
    {
        "id": "dyed-lifted-polyps",
        "name": "Dyed-Lifted Polyps",
        "category": "Therapeutic",
        "ssim": 0.1403,
        "psnr": 9.66,
        "mse": 0.1094,
        "description": "Submucosal indigo carmine fluid cushion elevating polyp for EMR snare resection."
    },
    {
        "id": "dyed-resection-margins",
        "name": "Dyed Resection Margins",
        "category": "Therapeutic",
        "ssim": 0.1306,
        "psnr": 9.47,
        "mse": 0.1139,
        "description": "Post-polypectomy mucosal defect margins for R0 complete margin verification."
    }
]


def tensor_to_pil(tensor):
    """Converts (C, H, W) tensor in [-1, 1] or [0, 1] to PIL Image."""
    if tensor.min() < 0.0:
        tensor = denormalize(tensor)
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_base64(pil_img, format="PNG"):
    buffer = io.BytesIO()
    pil_img.save(buffer, format=format)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{b64_str}"


# Cached instances
_diffusion_model = None
_diffusion_schedule = None
_diffusion_device = None


def get_diffusion_device():
    global _diffusion_device
    if _diffusion_device is None:
        if os.environ.get("SPACES_ZERO_GPU") == "1" and os.environ.get("GASTROGEN_ENABLE_ZEROGPU") != "1":
            _diffusion_device = torch.device("cpu")
        else:
            _diffusion_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _diffusion_device


def load_diffusion_engine(device=None):
    global _diffusion_model, _diffusion_schedule, _diffusion_device
    if device is None:
        device = get_diffusion_device()
    _diffusion_device = device

    if _diffusion_model is not None:
        return _diffusion_model, _diffusion_schedule

    model = ConditionalUNet(num_classes=8).to(device)
    timesteps = 300

    from model_hub import resolve_checkpoint
    ckpt_path = resolve_checkpoint([CHECKPOINT_PATH], "diffusion/diffusion_best.pth")

    if ckpt_path and os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)
            if "timesteps" in ckpt:
                timesteps = ckpt["timesteps"]
            print(f"[+] Diffusion Engine successfully loaded on {device} (Epoch {ckpt.get('epoch', 'N/A')})")
        except Exception as e:
            print(f"[-] Error loading diffusion checkpoint: {e}")
    else:
        print(f"[-] Warning: Diffusion checkpoint not found at {CHECKPOINT_PATH}")

    model.eval()
    schedule = DiffusionSchedule(timesteps=timesteps, device=device)

    _diffusion_model = model
    _diffusion_schedule = schedule
    return _diffusion_model, _diffusion_schedule


@torch.no_grad()
def sample_ddim(
    model,
    schedule,
    shape,
    class_labels,
    ddim_steps=25,
    cfg_scale=2.5,
    device="cpu",
    init_noise=None,
    return_progression=False
):
    model.eval()
    b = shape[0]
    if init_noise is not None:
        img = init_noise.clone().to(device)
    else:
        img = torch.randn(shape, device=device)

    step_indices = np.linspace(0, schedule.timesteps - 1, ddim_steps, dtype=int)
    step_pairs = list(zip(step_indices[:-1], step_indices[1:]))[::-1]

    progression = []
    if return_progression:
        progression.append({
            "step": 0,
            "pct": 0,
            "image": pil_to_base64(tensor_to_pil(img[0]))
        })

    use_amp = (device.type == "cuda")
    step_count = len(step_pairs)

    for idx, (prev_step, curr_step) in enumerate(step_pairs):
        t_curr = torch.full((b,), curr_step, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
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

        dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps
        img = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt

        if return_progression:
            # Capture ~6 evenly spaced snapshots
            if (idx + 1) % max(1, step_count // 6) == 0 or idx == step_count - 1:
                pct = int(((idx + 1) / step_count) * 100)
                progression.append({
                    "step": idx + 1,
                    "pct": pct,
                    "image": pil_to_base64(tensor_to_pil(img[0]))
                })

    return img, progression


def generate_diffusion_samples(
    class_name="polyps",
    count=1,
    ddim_steps=25,
    cfg_scale=2.5,
    seed=None,
    return_progression=False,
    device=None
):
    t0 = time.time()
    if device is None:
        device = get_diffusion_device()
    model, schedule = load_diffusion_engine(device)

    clean_cls = class_name.lower().strip() if class_name else "polyps"
    if clean_cls not in CLASS_NAMES:
        clean_cls = "polyps"
    class_idx = CLASS_NAMES.index(clean_cls)

    count = max(1, min(int(count), 8))
    ddim_steps = max(10, min(int(ddim_steps), 50))
    cfg_scale = max(1.0, min(float(cfg_scale), 5.0))

    if seed is not None and str(seed).strip() != "":
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    shape = (count, 3, 128, 128)
    class_labels = torch.full((count,), class_idx, dtype=torch.long, device=device)

    samples_tensor, progression = sample_ddim(
        model=model,
        schedule=schedule,
        shape=shape,
        class_labels=class_labels,
        ddim_steps=ddim_steps,
        cfg_scale=cfg_scale,
        device=device,
        return_progression=return_progression
    )

    images_b64 = []
    for i in range(count):
        pil_img = tensor_to_pil(samples_tensor[i])
        images_b64.append(pil_to_base64(pil_img))

    latency_ms = round((time.time() - t0) * 1000.0, 1)

    # Class metrics
    cls_meta = next((c for c in DIFFUSION_CLASSES if c["id"] == clean_cls), DIFFUSION_CLASSES[0])

    return {
        "success": True,
        "class_name": clean_cls,
        "count": count,
        "ddim_steps": ddim_steps,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "latency_ms": latency_ms,
        "device": str(device),
        "image": images_b64[0],
        "images": images_b64,
        "progression": progression if return_progression else [],
        "metrics": {
            "ssim": cls_meta["ssim"],
            "psnr": cls_meta["psnr"],
            "mse": cls_meta["mse"],
            "category": cls_meta["category"]
        }
    }


def interpolate_diffusion_latent(
    class_a="polyps",
    class_b="normal-cecum",
    steps=8,
    ddim_steps=20,
    cfg_scale=2.5,
    seed=42,
    device=None
):
    t0 = time.time()
    if device is None:
        device = get_diffusion_device()
    model, schedule = load_diffusion_engine(device)

    clean_a = class_a.lower().strip() if class_a in CLASS_NAMES else "polyps"
    clean_b = class_b.lower().strip() if class_b in CLASS_NAMES else "normal-cecum"
    idx_a = CLASS_NAMES.index(clean_a)
    idx_b = CLASS_NAMES.index(clean_b)

    steps = max(3, min(int(steps), 12))
    ddim_steps = max(10, min(int(ddim_steps), 35))

    if seed is not None:
        torch.manual_seed(int(seed))

    z_a = torch.randn(1, 3, 128, 128, device=device)
    z_b = torch.randn(1, 3, 128, 128, device=device)

    alphas = np.linspace(0.0, 1.0, steps)
    frames = []

    for alpha in alphas:
        # Interpolate noise
        z_t = (1.0 - alpha) * z_a + alpha * z_b
        # Select dominant class condition based on interpolation progress
        target_idx = idx_a if alpha < 0.5 else idx_b
        c_label = torch.tensor([target_idx], device=device, dtype=torch.long)

        out_tensor, _ = sample_ddim(
            model=model,
            schedule=schedule,
            shape=(1, 3, 128, 128),
            class_labels=c_label,
            ddim_steps=ddim_steps,
            cfg_scale=cfg_scale,
            device=device,
            init_noise=z_t,
            return_progression=False
        )
        pil_frame = tensor_to_pil(out_tensor[0])
        frames.append({
            "alpha": round(float(alpha), 2),
            "class": clean_a if alpha < 0.5 else clean_b,
            "image": pil_to_base64(pil_frame)
        })

    latency_ms = round((time.time() - t0) * 1000.0, 1)

    return {
        "success": True,
        "class_a": clean_a,
        "class_b": clean_b,
        "steps": steps,
        "latency_ms": latency_ms,
        "frames": frames
    }


def get_diffusion_metrics():
    overall = {"SSIM": 0.2217, "PSNR": 10.41, "MSE": 0.0950}
    per_class = {}

    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                overall = json.load(f)
        except Exception:
            pass

    if os.path.exists(PER_CLASS_METRICS_PATH):
        try:
            with open(PER_CLASS_METRICS_PATH, "r") as f:
                per_class = json.load(f)
        except Exception:
            pass

    return {
        "overall": overall,
        "per_class": per_class,
        "classes": DIFFUSION_CLASSES,
        "model_parameters": 9786435,
        "total_epochs": 100,
        "best_val_loss": 0.00797,
        "hardware": "NVIDIA GeForce RTX 4050 Laptop GPU"
    }
