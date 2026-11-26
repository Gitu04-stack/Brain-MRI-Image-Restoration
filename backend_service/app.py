"""Dedicated Brain MRI Restoration Model Inference API Service.

Hosts the trained PyTorch Deep Residual U-Net (ResUNet) and traditional image restoration
algorithms as a high-performance RESTful API. Designed for deployment on Hugging Face Spaces
or Render, providing real deep learning inference for the decoupled Vercel frontend.
"""

import os
import io
import time
import base64
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np
from PIL import Image
import torch
from flask import Flask, request, jsonify

# Add local directory to path for imports
BASE_DIR = Path(__file__).resolve().parent
import sys
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models import ResUNet
from src.degradation import (
    add_gaussian_noise, add_rician_noise,
    apply_low_resolution, apply_motion_blur,
    apply_combined_degradation,
    GAUSSIAN_SIGMA_MAP, RICIAN_SIGMA_MAP,
    LOW_RES_SCALE_MAP, MOTION_BLUR_KERNEL_MAP
)
from src.restoration import (
    apply_median_filter, apply_nlm,
    apply_wiener_filter, apply_lanczos_sharpening
)
from src.metrics import calculate_mse, calculate_psnr, calculate_ssim

app = Flask(__name__)

# Enable CORS for all routes so Vercel frontend can call this backend
@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response

# -----------------------------------------------------------------
# Model Management
# -----------------------------------------------------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = BASE_DIR / "outputs" / "models" / "best_restoration_model.pth"
RESUNET_MODEL = None
MODEL_INFO: Dict[str, Any] = {}

def load_resunet_model():
    """Initializes and loads the ResUNet model checkpoint."""
    global RESUNET_MODEL, MODEL_INFO
    if not MODEL_PATH.exists():
        print(f"[WARN] Model checkpoint not found at {MODEL_PATH}")
        return None
    
    print(f"[INFO] Loading ResUNet model on {DEVICE} from {MODEL_PATH}...")
    model = ResUNet(in_channels=1, out_channels=1, base_channels=32).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    
    # Warm up forward pass
    dummy = torch.zeros((1, 1, 512, 512), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        _ = model(dummy)
        
    RESUNET_MODEL = model
    total_params = sum(p.numel() for p in model.parameters())
    MODEL_INFO = {
        "status": "loaded",
        "architecture": "Deep Residual U-Net (ResUNet)",
        "parameters": total_params,
        "checkpoint": MODEL_PATH.name,
        "device": str(DEVICE),
        "validation_psnr": ckpt.get("val_psnr", 21.91),
        "validation_ssim": ckpt.get("val_ssim", 0.5265)
    }
    print(f"[INFO] Model ready: {total_params:,} parameters on {DEVICE}")
    return RESUNET_MODEL

# -----------------------------------------------------------------
# Array & Base64 Helpers
# -----------------------------------------------------------------
def b64_to_array(b64_str: str) -> np.ndarray:
    """Decodes a base64 image string to normalized [0.0, 1.0] float32 512x512 array."""
    if ',' in b64_str:
        b64_str = b64_str.split(',', 1)[1]
    raw_bytes = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img_gray = img.convert('L')
        if img_gray.size != (512, 512):
            img_gray = img_gray.resize((512, 512), resample=Image.Resampling.BILINEAR)
        return np.array(img_gray, dtype=np.float32) / 255.0

def array_to_b64(arr: np.ndarray, format: str = "PNG") -> str:
    """Encodes a [0.0, 1.0] float32 array into a base64 image data URI string."""
    uint8_img = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(uint8_img, mode='L')
    buf = io.BytesIO()
    pil_img.save(buf, format=format)
    b64_encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/{format.lower()};base64,{b64_encoded}"

# -----------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------
@app.route('/', methods=['GET'])
def index():
    """Service status and model metadata."""
    return jsonify({
        "service": "Brain MRI Image Restoration Backend API",
        "health": "OK",
        "model_info": MODEL_INFO,
        "supported_methods": [
            "deep_resunet",
            "wiener",
            "median_filter",
            "nlm",
            "lanczos_sharpening"
        ]
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint for container orchestrators."""
    return jsonify({"status": "healthy", "model_ready": RESUNET_MODEL is not None})

@app.route('/api/restore', methods=['POST'])
def api_restore():
    """Restores an image using the requested algorithm (ResUNet or classical)."""
    data = request.get_json(force=True, silent=True) or {}
    image_b64 = data.get('image_base64')
    if not image_b64:
        return jsonify({"error": "Missing 'image_base64' in payload"}), 400

    method = data.get('method', 'deep_resunet')
    clean_b64 = data.get('clean_base64')

    try:
        deg_arr = b64_to_array(image_b64)
        clean_arr = b64_to_array(clean_b64) if clean_b64 else None

        t0 = time.perf_counter()

        if method == 'deep_resunet':
            if RESUNET_MODEL is None:
                load_resunet_model()
            if RESUNET_MODEL is None:
                return jsonify({"error": "ResUNet model is not available"}), 503

            tensor_in = torch.from_numpy(deg_arr).unsqueeze(0).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred = RESUNET_MODEL(tensor_in)
                pred = torch.clamp(pred, 0.0, 1.0)
            res_arr = pred.squeeze().cpu().numpy().astype(np.float32)

        elif method == 'wiener':
            res_arr = apply_wiener_filter(deg_arr, size=5)
        elif method == 'median_filter':
            res_arr = apply_median_filter(deg_arr, kernel_size=3)
        elif method == 'nlm':
            res_arr = apply_nlm(deg_arr, h=10.0, template_window_size=7, search_window_size=21)
        elif method == 'lanczos_sharpening':
            res_arr = apply_lanczos_sharpening(deg_arr, radius=1.0, amount=1.5)
        else:
            return jsonify({"error": f"Unknown restoration method '{method}'"}), 400

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Calculate metrics if clean reference provided
        metrics = {}
        if clean_arr is not None:
            metrics = {
                "psnr": round(calculate_psnr(clean_arr, res_arr), 2),
                "ssim": round(calculate_ssim(clean_arr, res_arr), 4),
                "mse": round(calculate_mse(clean_arr, res_arr), 6)
            }

        return jsonify({
            "success": True,
            "method": method,
            "restored_base64": array_to_b64(res_arr),
            "metrics": metrics,
            "inference_time_ms": elapsed_ms
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/restore_all', methods=['POST'])
def api_restore_all():
    """Runs all 5 restoration methods concurrently/sequentially for direct comparison."""
    data = request.get_json(force=True, silent=True) or {}
    image_b64 = data.get('image_base64')
    if not image_b64:
        return jsonify({"error": "Missing 'image_base64' in payload"}), 400

    clean_b64 = data.get('clean_base64')

    try:
        deg_arr = b64_to_array(image_b64)
        clean_arr = b64_to_array(clean_b64) if clean_b64 else None

        results = {}

        # 1. Deep ResUNet
        if RESUNET_MODEL is None:
            load_resunet_model()
        if RESUNET_MODEL is not None:
            t0 = time.perf_counter()
            tensor_in = torch.from_numpy(deg_arr).unsqueeze(0).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred = RESUNET_MODEL(tensor_in)
                pred = torch.clamp(pred, 0.0, 1.0)
            res_deep = pred.squeeze().cpu().numpy().astype(np.float32)
            deep_ms = round((time.perf_counter() - t0) * 1000, 2)
            results['deep_resunet'] = {
                'name': 'Deep ResUNet (Ours)',
                'image_base64': array_to_b64(res_deep),
                'inference_time_ms': deep_ms,
                'psnr': round(calculate_psnr(clean_arr, res_deep), 2) if clean_arr is not None else None,
                'ssim': round(calculate_ssim(clean_arr, res_deep), 4) if clean_arr is not None else None,
                'mse': round(calculate_mse(clean_arr, res_deep), 6) if clean_arr is not None else None
            }

        # 2. Wiener
        t0 = time.perf_counter()
        res_w = apply_wiener_filter(deg_arr, size=5)
        results['wiener'] = {
            'name': 'Adaptive Wiener (5×5)',
            'image_base64': array_to_b64(res_w),
            'inference_time_ms': round((time.perf_counter() - t0) * 1000, 2),
            'psnr': round(calculate_psnr(clean_arr, res_w), 2) if clean_arr is not None else None,
            'ssim': round(calculate_ssim(clean_arr, res_w), 4) if clean_arr is not None else None,
            'mse': round(calculate_mse(clean_arr, res_w), 6) if clean_arr is not None else None
        }

        # 3. Median
        t0 = time.perf_counter()
        res_m = apply_median_filter(deg_arr, kernel_size=3)
        results['median_filter'] = {
            'name': 'Spatial Median (3×3)',
            'image_base64': array_to_b64(res_m),
            'inference_time_ms': round((time.perf_counter() - t0) * 1000, 2),
            'psnr': round(calculate_psnr(clean_arr, res_m), 2) if clean_arr is not None else None,
            'ssim': round(calculate_ssim(clean_arr, res_m), 4) if clean_arr is not None else None,
            'mse': round(calculate_mse(clean_arr, res_m), 6) if clean_arr is not None else None
        }

        # 4. NLM
        t0 = time.perf_counter()
        res_nlm = apply_nlm(deg_arr, h=10.0)
        results['nlm'] = {
            'name': 'Non-Local Means',
            'image_base64': array_to_b64(res_nlm),
            'inference_time_ms': round((time.perf_counter() - t0) * 1000, 2),
            'psnr': round(calculate_psnr(clean_arr, res_nlm), 2) if clean_arr is not None else None,
            'ssim': round(calculate_ssim(clean_arr, res_nlm), 4) if clean_arr is not None else None,
            'mse': round(calculate_mse(clean_arr, res_nlm), 6) if clean_arr is not None else None
        }

        # 5. Lanczos Sharpening
        t0 = time.perf_counter()
        res_l = apply_lanczos_sharpening(deg_arr, radius=1.0, amount=1.5)
        results['lanczos_sharpening'] = {
            'name': 'Lanczos Sharpening',
            'image_base64': array_to_b64(res_l),
            'inference_time_ms': round((time.perf_counter() - t0) * 1000, 2),
            'psnr': round(calculate_psnr(clean_arr, res_l), 2) if clean_arr is not None else None,
            'ssim': round(calculate_ssim(clean_arr, res_l), 4) if clean_arr is not None else None,
            'mse': round(calculate_mse(clean_arr, res_l), 6) if clean_arr is not None else None
        }

        return jsonify({
            "success": True,
            "results": results
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/degrade', methods=['POST'])
def api_degrade():
    """Applies degradation to an image array via API."""
    data = request.get_json(force=True, silent=True) or {}
    image_b64 = data.get('image_base64')
    if not image_b64:
        return jsonify({"error": "Missing 'image_base64' in payload"}), 400

    deg_type = data.get('degradation_type', 'combined')
    severity = int(data.get('severity', 40))

    try:
        clean_arr = b64_to_array(image_b64)

        if deg_type == 'gaussian':
            sigma = GAUSSIAN_SIGMA_MAP.get(severity, severity / 100.0)
            deg_arr = add_gaussian_noise(clean_arr, sigma=sigma)
        elif deg_type == 'rician':
            sigma = RICIAN_SIGMA_MAP.get(severity, severity / 100.0)
            deg_arr = add_rician_noise(clean_arr, sigma=sigma)
        elif deg_type == 'low_resolution':
            scale = LOW_RES_SCALE_MAP.get(severity, 1.0 - severity / 100.0)
            deg_arr = apply_low_resolution(clean_arr, scale_factor=scale)
        elif deg_type == 'motion_blur':
            kernel_len = MOTION_BLUR_KERNEL_MAP.get(severity, max(3, int(severity / 10) * 2 + 1))
            deg_arr = apply_motion_blur(clean_arr, kernel_length=kernel_len, angle_deg=45.0)
        elif deg_type == 'combined':
            deg_arr = apply_combined_degradation(clean_arr, severity=severity)
        else:
            return jsonify({"error": f"Unknown degradation type '{deg_type}'"}), 400

        metrics = {
            "psnr": round(calculate_psnr(clean_arr, deg_arr), 2),
            "ssim": round(calculate_ssim(clean_arr, deg_arr), 4),
            "mse": round(calculate_mse(clean_arr, deg_arr), 6)
        }

        return jsonify({
            "success": True,
            "degradation_type": deg_type,
            "severity": severity,
            "degraded_base64": array_to_b64(deg_arr),
            "metrics": metrics
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Warm up model on startup
load_resunet_model()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    print(f"Starting Brain MRI Restoration Inference API on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
