import sys
print("[1] Loading app_fastapi module...", flush=True)
import app_fastapi
from fastapi.testclient import TestClient

print("[2] Creating TestClient...", flush=True)
client = TestClient(app_fastapi.app)

print("\n============================================================", flush=True)
print("   GastroLens / GastroGen — Diffusion API Test Suite", flush=True)
print("============================================================", flush=True)

# 1. Test /api/diffusion/classes
print("\n[1/4] Testing GET /api/diffusion/classes...")
res = client.get("/api/diffusion/classes")
print(f"Status: {res.status_code}")
data = res.json()
print(f"Classes found: {len(data.get('classes', []))} classes")
assert res.status_code == 200 and len(data.get('classes', [])) == 8

# 2. Test /api/diffusion/metrics
print("\n[2/4] Testing GET /api/diffusion/metrics...")
res = client.get("/api/diffusion/metrics")
print(f"Status: {res.status_code}")
data = res.json()
overall = data.get("overall", {})
print(f"Overall Metrics: SSIM={overall.get('SSIM'):.4f} | PSNR={overall.get('PSNR'):.2f} dB | Params={data.get('model_parameters')}")
assert res.status_code == 200

# 3. Test /api/diffusion/generate
print("\n[3/4] Testing POST /api/diffusion/generate (Fast 5 DDIM steps on GPU)...")
res = client.post("/api/diffusion/generate", json={
    "class_name": "polyps",
    "count": 1,
    "ddim_steps": 5,
    "cfg_scale": 2.5,
    "seed": 42
})
print(f"Status: {res.status_code}")
data = res.json()
print(f"Latency: {data.get('latency_ms')} ms | Device: {data.get('device')} | Image size: {len(data.get('image', ''))} chars")
assert res.status_code == 200 and data.get("success") is True and len(data.get("image", "")) > 1000

# 4. Test /api/diffusion/interpolate
print("\n[4/4] Testing POST /api/diffusion/interpolate (3 morph steps)...")
res = client.post("/api/diffusion/interpolate", json={
    "class_a": "polyps",
    "class_b": "normal-cecum",
    "steps": 3,
    "ddim_steps": 5,
    "cfg_scale": 2.5,
    "seed": 42
})
print(f"Status: {res.status_code}")
data = res.json()
print(f"Latency: {data.get('latency_ms')} ms | Frames count: {len(data.get('frames', []))}")
assert res.status_code == 200 and data.get("success") is True and len(data.get("frames", [])) == 3

print("\n============================================================")
print("  >>> ALL DIFFUSION API ENDPOINTS PASSED SUCCESSFULLY! <<<  ")
print("============================================================\n")
