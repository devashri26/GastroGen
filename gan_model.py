"""
GastroGen — FastGAN (v4) Generative Engine
Official PyTorch Implementation for 8-Class Endoscopic Pathology Synthesis

Architecture: FastGAN with Skip-Layer Excitation (SEBlock), Noise Injection,
and Spectral Normalization on Transposed Convolutions.
"""

import os
import io
import time
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

def sn_conv(*args, **kwargs):
    return nn.utils.spectral_norm(nn.Conv2d(*args, **kwargs))

def sn_convT(*args, **kwargs):
    return nn.utils.spectral_norm(nn.ConvTranspose2d(*args, **kwargs))

class GLU(nn.Module):
    def forward(self, x):
        c = x.size(1) // 2
        return x[:, :c] * torch.sigmoid(x[:, c:])

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class NoiseInjection(nn.Module):
    """Adds per-pixel Gaussian noise scaled by a learned weight (fine stochastic texture)."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        noise = torch.randn(feat.size(0), 1, feat.size(2), feat.size(3), device=feat.device, dtype=feat.dtype)
        return feat + self.weight * noise

class SEBlock(nn.Module):
    """Skip-layer excitation: channel gates computed from a small feature map multiply a large feature map."""
    def __init__(self, ch_small, ch_big):
        super().__init__()
        self.main = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            sn_conv(ch_small, ch_big, 4, 1, 0, bias=False), Swish(),
            sn_conv(ch_big, ch_big, 1, 1, 0, bias=False), nn.Sigmoid()
        )

    def forward(self, feat_small, feat_big):
        return feat_big * self.main(feat_small)

class UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn_conv(cin, cout * 2, 3, 1, 1, bias=False), nn.BatchNorm2d(cout * 2), GLU()
        )

    def forward(self, x):
        return self.block(x)

class UpBlockComp(nn.Module):
    """Up-block with two convolutions and noise injection."""
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            sn_conv(cin, cout * 2, 3, 1, 1, bias=False), NoiseInjection(), nn.BatchNorm2d(cout * 2), GLU(),
            sn_conv(cout, cout * 2, 3, 1, 1, bias=False), NoiseInjection(), nn.BatchNorm2d(cout * 2), GLU()
        )

    def forward(self, x):
        return self.block(x)

class FastGenerator(nn.Module):
    def __init__(self, nz=256, ngf=64):
        super().__init__()
        c = lambda m: max(int(m * ngf), 4)
        c4, c8, c16, c32, c64, c128 = c(16), c(8), c(4), c(2), c(2), c(1)
        self.nz = nz
        self.init = nn.Sequential(sn_convT(nz, c4 * 2, 4, 1, 0, bias=False), nn.BatchNorm2d(c4 * 2), GLU())
        self.feat_8 = UpBlock(c4, c8)
        self.feat_16 = UpBlock(c8, c16)
        self.feat_32 = UpBlockComp(c16, c32)
        self.feat_64 = UpBlock(c32, c64)
        self.feat_128 = UpBlockComp(c64, c128)
        self.se_64 = SEBlock(c4, c64)
        self.se_128 = SEBlock(c8, c128)
        self.to_rgb = sn_conv(c128, 3, 3, 1, 1, bias=False)

    def forward(self, z):
        f4 = self.init(z.view(z.size(0), -1, 1, 1))
        f8 = self.feat_8(f4)
        f16 = self.feat_16(f8)
        f32 = self.feat_32(f16)
        f64 = self.se_64(f4, self.feat_64(f32))
        f128 = self.se_128(f8, self.feat_128(f64))
        return torch.tanh(self.to_rgb(f128))

# =====================================================================
# Model Registry & Per-Class Checkpoint Manager
# =====================================================================

GAN_CLASSES = [
    "polyps",
    "normal-cecum",
    "ulcerative-colitis",
    "esophagitis",
    "normal-pylorus",
    "normal-z-line",
    "dyed-lifted-polyps",
    "dyed-resection-margins"
]

GAN_CLASS_METRICS = {
    "normal-cecum": {"kid": 0.0222, "sharpness": 0.7928, "hf": 1.0395, "vit_consistency": 0.9984, "badge": "Anatomical"},
    "normal-pylorus": {"kid": 0.0959, "sharpness": 0.9918, "hf": 1.0530, "vit_consistency": 0.9904, "badge": "Anatomical"},
    "esophagitis": {"kid": 0.0705, "sharpness": 0.8630, "hf": 0.8814, "vit_consistency": 0.9504, "badge": "Pathological"},
    "ulcerative-colitis": {"kid": 0.0437, "sharpness": 0.9116, "hf": 1.2602, "vit_consistency": 0.9440, "badge": "Pathological"},
    "dyed-lifted-polyps": {"kid": 0.0401, "sharpness": 0.8771, "hf": 0.9978, "vit_consistency": 0.9392, "badge": "Therapeutic"},
    "dyed-resection-margins": {"kid": 0.0325, "sharpness": 0.9514, "hf": 1.2357, "vit_consistency": 0.9312, "badge": "Therapeutic"},
    "polyps": {"kid": 0.0246, "sharpness": 1.0467, "hf": 1.0785, "vit_consistency": 0.8192, "badge": "Pathological"},
    "normal-z-line": {"kid": 0.0977, "sharpness": 0.8610, "hf": 1.0513, "vit_consistency": 0.8080, "badge": "Anatomical"}
}

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

_gan_cache = {}

def get_gan_device():
    if os.environ.get("SPACES_ZERO_GPU") == "1" and os.environ.get("GASTROGEN_ENABLE_ZEROGPU") != "1":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_class_generator(class_name: str, device=None):
    if device is None:
        device = get_gan_device()
    
    clean_cls = class_name.lower().strip()
    if clean_cls in _gan_cache:
        return _gan_cache[clean_cls]

    # Search paths for checkpoints using absolute paths rooted at ROOT_DIR
    candidate_paths = [
        os.path.join(ROOT_DIR, "models", "gan", clean_cls, "best.pth"),
        os.path.join(ROOT_DIR, "models", "gan", clean_cls, "last.pth"),
        os.path.join(ROOT_DIR, "GAN MODELS", "models of 8 clasess", "drive-download-20261022T134539Z-1-001", clean_cls, "best.pth"),
        os.path.join(ROOT_DIR, "GAN MODELS", "models of 8 clasess", "drive-download-20261022T134539Z-1-002", clean_cls, "best.pth"),
        os.path.join(ROOT_DIR, "GAN MODELS", "models of 8 clasess", "drive-download-20261022T134539Z-1-003", clean_cls, "best.pth"),
        # Relative fallbacks
        f"./models/gan/{clean_cls}/best.pth",
        f"../models/gan/{clean_cls}/best.pth",
        f"../../models/gan/{clean_cls}/best.pth",
        f"./models/gan/{clean_cls}/last.pth",
        f"../models/gan/{clean_cls}/last.pth",
    ]

    from model_hub import resolve_checkpoint
    ckpt_path = resolve_checkpoint(candidate_paths, f"gan/{clean_cls}/best.pth")

    if not ckpt_path:
        raise FileNotFoundError(
            f"No FastGAN checkpoint found locally or on Hugging Face Hub for class '{clean_cls}'. Searched:\n" +
            "\n".join(candidate_paths[:4])
        )

    try:
        model = FastGenerator(nz=256, ngf=64).to(device)
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=device)

        state_dict = None
        if isinstance(ckpt, dict):
            state_dict = ckpt.get("G_ema_state_dict", ckpt.get("G_state_dict", ckpt.get("model_state_dict", None)))
        if state_dict is None and isinstance(ckpt, dict):
            state_dict = ckpt

        if state_dict:
            res = model.load_state_dict(state_dict, strict=False)
            if res.missing_keys:
                print(f"[Warning] {len(res.missing_keys)} missing keys loading {clean_cls}: {res.missing_keys[:3]}")
        model.eval()
        _gan_cache[clean_cls] = model
        print(f"[OK] FastGAN generator loaded for '{clean_cls}' from {ckpt_path}")
        return model
    except Exception as e:
        print(f"[Error] Failed to load FastGAN checkpoint from {ckpt_path}: {e}")
        raise

def tensor_to_pil(tensor):
    # tensor in [-1, 1], shape (3, H, W)
    t = (tensor.clamp(-1, 1) + 1.0) / 2.0
    arr = (t.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)

def pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def generate_gan_samples(class_name: str, count: int = 4, seed: int = None, truncation: float = None, device=None):
    t0 = time.time()
    if device is None:
        device = get_gan_device()
        
    model = load_class_generator(class_name, device=device)
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
    n = max(1, min(int(count), 16))
    z = torch.randn(n, 256, device=device)
    
    if truncation is not None and truncation > 0:
        z = torch.clamp(z, -truncation, truncation)
        
    with torch.no_grad():
        out_t = model(z) # shape (N, 3, 128, 128)
        
    images_b64 = []
    for i in range(n):
        pil_img = tensor_to_pil(out_t[i])
        images_b64.append(pil_to_base64_png(pil_img))
        
    latency_ms = round((time.time() - t0) * 1000.0, 1)
    metrics = GAN_CLASS_METRICS.get(class_name, {
        "kid": 0.035,
        "sharpness": 0.90,
        "hf": 1.05,
        "vit_consistency": 0.92,
        "badge": "Pathological"
    })
    
    return {
        "success": True,
        "class_name": class_name,
        "count": n,
        "seed": seed,
        "truncation": truncation,
        "latency_ms": latency_ms,
        "images": images_b64,
        "image": images_b64[0] if images_b64 else "",
        "metrics": metrics
    }

def interpolate_gan_latent(class_name: str, seed_a: int = 42, seed_b: int = 123, steps: int = 8, device=None):
    t0 = time.time()
    if device is None:
        device = get_gan_device()
        
    model = load_class_generator(class_name, device=device)
    
    gen_a = torch.Generator().manual_seed(seed_a)
    gen_b = torch.Generator().manual_seed(seed_b)
    
    z_a = torch.randn(1, 256, generator=gen_a, device=device)
    z_b = torch.randn(1, 256, generator=gen_b, device=device)
    
    steps = max(2, min(int(steps), 16))
    alphas = np.linspace(0.0, 1.0, steps)
    
    frames = []
    with torch.no_grad():
        for alpha in alphas:
            z_interp = (1.0 - alpha) * z_a + alpha * z_b
            out_t = model(z_interp)
            pil_img = tensor_to_pil(out_t[0])
            frames.append(pil_to_base64_png(pil_img))
            
    latency_ms = round((time.time() - t0) * 1000.0, 1)
    return {
        "success": True,
        "class_name": class_name,
        "seed_a": seed_a,
        "seed_b": seed_b,
        "steps": steps,
        "latency_ms": latency_ms,
        "frames": frames
    }

# =====================================================================
# Module 04-B: Latent Inversion & Inpainting of Occluded Regions
# =====================================================================

GAN_INPAINTING_METRICS = {
    "title": "GAN-based inpainting of hidden regions (latent inversion) vs a classical baseline",
    "hole_size": 40,
    "inversion_steps": 250,
    "overall": {
        "GAN": { "psnr_hole": 20.428, "ssim_crop": 0.621 },
        "biharmonic": { "psnr_hole": 23.107, "ssim_crop": 0.746 },
        "mean_fill": { "psnr_hole": 14.188, "ssim_crop": 0.497 }
    },
    "per_class": {
        "dyed-lifted-polyps": { "gan": 18.43, "biharmonic": 21.90, "mean_fill": 13.94 },
        "dyed-resection-margins": { "gan": 17.66, "biharmonic": 19.20, "mean_fill": 13.74 },
        "esophagitis": { "gan": 18.10, "biharmonic": 21.75, "mean_fill": 14.31 },
        "normal-cecum": { "gan": 24.45, "biharmonic": 23.85, "mean_fill": 14.02 },
        "normal-pylorus": { "gan": 20.80, "biharmonic": 25.19, "mean_fill": 12.33 },
        "normal-z-line": { "gan": 20.98, "biharmonic": 25.59, "mean_fill": 16.23 },
        "polyps": { "gan": 20.06, "biharmonic": 22.94, "mean_fill": 14.77 },
        "ulcerative-colitis": { "gan": 22.95, "biharmonic": 24.43, "mean_fill": 14.17 }
    }
}

def get_inversion_generator(class_name: str, device=None):
    if device is None:
        device = get_gan_device()
    clean_cls = class_name.lower().strip()
    cache_key = f"{clean_cls}_inv"
    if cache_key in _gan_cache:
        return _gan_cache[cache_key]

    base_model = load_class_generator(clean_cls, device=device)
    inv_model = FastGenerator(nz=256, ngf=64).to(device)
    inv_model.load_state_dict(base_model.state_dict())
    for m in inv_model.modules():
        if isinstance(m, NoiseInjection):
            m.weight.data.zero_()
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)
    _gan_cache[cache_key] = inv_model
    return inv_model

def get_inpainting_benchmark(class_name: str = None):
    clean_cls = class_name.lower().strip() if class_name else "polyps"
    per_class = GAN_INPAINTING_METRICS["per_class"]
    selected_metrics = per_class.get(clean_cls, per_class["polyps"])
    
    return {
        "success": True,
        "title": GAN_INPAINTING_METRICS["title"],
        "class_name": clean_cls,
        "hole_size": GAN_INPAINTING_METRICS["hole_size"],
        "inversion_steps": GAN_INPAINTING_METRICS["inversion_steps"],
        "overall": GAN_INPAINTING_METRICS["overall"],
        "per_class": per_class,
        "selected_metrics": selected_metrics,
        "full_benchmark_url": "/samples/gan_inpainting_benchmark.png",
        "class_strip_url": f"/samples/inpainting_{clean_cls}.png"
    }

def run_gan_inpaint(
    image_b64: str = None,
    class_name: str = "polyps",
    hole_size: int = 40,
    steps: int = 50,
    seed: int = 123,
    y0: int = None,
    x0: int = None,
    device=None
):
    t0 = time.time()
    if device is None:
        device = get_gan_device()

    clean_cls = class_name.lower().strip() if class_name else "polyps"
    
    # 1. Acquire 128x128 RGB PIL image
    pil_gt = None
    if image_b64:
        try:
            if "," in image_b64:
                image_b64 = image_b64.split(",")[1]
            raw_bytes = base64.b64decode(image_b64)
            pil_gt = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        except Exception as e:
            print(f"[Warning] Failed to decode input image for inpaint: {e}")
            pil_gt = None

    if pil_gt is None:
        # Load reference sample or generate one from model
        sample_path = os.path.join(ROOT_DIR, "frontend", "public", "samples", f"{clean_cls}.png")
        if not os.path.exists(sample_path):
            sample_path = os.path.join(ROOT_DIR, "data_dir_v2", clean_cls)
            if os.path.exists(sample_path):
                import glob
                imgs = glob.glob(os.path.join(sample_path, "*.jpg")) + glob.glob(os.path.join(sample_path, "*.png"))
                if imgs:
                    sample_path = imgs[0]
        if os.path.exists(sample_path) and os.path.isfile(sample_path):
            pil_gt = Image.open(sample_path).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        else:
            # Fallback: synthesize one clean image with generator
            gen_model = load_class_generator(clean_cls, device=device)
            with torch.no_grad():
                z_init = torch.randn(1, 256, device=device)
                pil_gt = tensor_to_pil(gen_model(z_init)[0])

    arr_gt = np.array(pil_gt).astype(np.float32) / 255.0  # (128, 128, 3) in [0, 1]
    gt_t = torch.from_numpy(arr_gt).permute(2, 0, 1).unsqueeze(0).to(device) # (1, 3, 128, 128)
    x = gt_t * 2.0 - 1.0 # in [-1, 1]

    # 2. Construct binary hole mask (1 = observed context, 0 = hidden hole)
    hole_sz = max(16, min(int(hole_size), 64))
    if y0 is None or x0 is None:
        # Center the hole
        y0 = (128 - hole_sz) // 2
        x0 = (128 - hole_sz) // 2
    else:
        y0 = max(0, min(int(y0), 128 - hole_sz))
        x0 = max(0, min(int(x0), 128 - hole_sz))

    mask_t = torch.ones(1, 1, 128, 128, device=device)
    mask_t[:, :, y0:y0 + hole_sz, x0:x0 + hole_sz] = 0.0
    hole_t = 1.0 - mask_t

    # 3. Create masked visual preview (hole occluded with neutral gray 0.5)
    masked_t = gt_t * mask_t + hole_t * 0.5
    pil_masked = tensor_to_pil(masked_t[0] * 2.0 - 1.0)

    # 4. Invert latent space via FastGAN Generator
    g_inv = get_inversion_generator(clean_cls, device=device)
    denom = (mask_t.sum() * 3.0).clamp_min(1.0)
    
    n_candidates = 32
    torch_gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        zc = torch.randn(n_candidates, 1, 256, generator=torch_gen).to(device)
        errs = []
        for k in range(n_candidates):
            pred_k = g_inv(zc[k])
            err = (((pred_k - x) ** 2) * mask_t).sum() / denom
            errs.append(err)
        best_k = torch.stack(errs).argmin()
        z0 = zc[best_k].clone()

    z = z0.clone().requires_grad_(True)
    steps_count = max(20, min(int(steps), 120))
    lambda_z = 1e-3
    lr = 0.05
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_adam = torch.zeros_like(z)
    v_adam = torch.zeros_like(z)

    for step_idx in range(1, steps_count + 1):
        out = g_inv(z)
        loss_px = (((out - x) * mask_t) ** 2).sum() / denom
        loss_lo = F.mse_loss(F.avg_pool2d(out * mask_t, 8), F.avg_pool2d(x * mask_t, 8))
        loss = loss_px + loss_lo + lambda_z * (z ** 2).mean()
        if z.grad is not None:
            z.grad.zero_()
        loss.backward()
        # Manual Adam step avoids torch.optim's CUDA-graph accelerator check on ZeroGPU CPU hosts
        with torch.no_grad():
            g = z.grad
            m_adam.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v_adam.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            m_hat = m_adam / (1.0 - beta1 ** step_idx)
            v_hat = v_adam / (1.0 - beta2 ** step_idx)
            z.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

    with torch.no_grad():
        gan_out = g_inv(z)
        gan01 = ((gan_out.clamp(-1, 1) + 1.0) / 2.0)
        gan_comp01 = mask_t * gt_t + hole_t * gan01
        pil_gan_fill = tensor_to_pil(gan_comp01[0] * 2.0 - 1.0)

    # 5. Compute Classical Baseline: Biharmonic inpainting & Mean fill
    hole_bool = (hole_t[0, 0].cpu().numpy() > 0.5)
    try:
        from skimage.restoration import inpaint_biharmonic
        bih_arr = inpaint_biharmonic(arr_gt, hole_bool, channel_axis=-1)
        bih_arr = np.clip(bih_arr, 0.0, 1.0)
        pil_biharmonic = Image.fromarray((bih_arr * 255.0).round().astype(np.uint8))
        bih_t = torch.from_numpy(bih_arr).permute(2, 0, 1).unsqueeze(0).to(device)
    except Exception as e:
        print(f"[Warning] Biharmonic inpaint fallback to blur: {e}")
        known_mean = (gt_t * mask_t).sum(dim=(2, 3), keepdim=True) / mask_t.sum().clamp_min(1.0)
        bih_t = gt_t * mask_t + hole_t * known_mean
        pil_biharmonic = tensor_to_pil(bih_t[0] * 2.0 - 1.0)

    # 6. Quantitative PSNR & SSIM on the occluded hole
    hole_pixels = hole_t.sum() * 3.0
    def calc_hole_psnr(pred_t):
        mse_hole = (((pred_t - gt_t) ** 2) * hole_t).sum() / hole_pixels
        return float(10.0 * torch.log10(1.0 / mse_hole.clamp_min(1e-10)))

    psnr_gan = round(calc_hole_psnr(gan_comp01), 2)
    psnr_biharmonic = round(calc_hole_psnr(bih_t), 2)
    known_mean = (gt_t * mask_t).sum(dim=(2, 3), keepdim=True) / mask_t.sum().clamp_min(1.0)
    mean_fill_t = gt_t * mask_t + hole_t * known_mean
    psnr_mean_fill = round(calc_hole_psnr(mean_fill_t), 2)

    latency_ms = round((time.time() - t0) * 1000.0, 1)

    return {
        "success": True,
        "class_name": clean_cls,
        "hole_size": hole_sz,
        "inversion_steps": steps_count,
        "latency_ms": latency_ms,
        "psnr": {
            "gan": psnr_gan,
            "biharmonic": psnr_biharmonic,
            "mean_fill": psnr_mean_fill
        },
        "images": {
            "original": pil_to_base64_png(pil_gt),
            "masked": pil_to_base64_png(pil_masked),
            "gan_fill": pil_to_base64_png(pil_gan_fill),
            "biharmonic": pil_to_base64_png(pil_biharmonic)
        },
        "benchmark_summary": GAN_INPAINTING_METRICS["per_class"].get(clean_cls, {
            "gan": 20.06,
            "biharmonic": 22.94,
            "mean_fill": 14.77
        })
    }

