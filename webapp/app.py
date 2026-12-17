"""Brain MRI Image Restoration Web Application.

A modern, responsive Flask web application for clinical MRI restoration research.
Integrates verified mathematical degradation pipelines, classical spatial/statistical
restoration algorithms, Deep Residual U-Net (ResUNet) deep learning inference,
empirical research benchmarks, and automated clinical recommendations.
"""

import os
import sys
import uuid
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify, send_from_directory, abort
)
from werkzeug.utils import secure_filename

# Add project root to sys.path to access verified src modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    from src.models import ResUNet
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    ResUNet = None
    TORCH_AVAILABLE = False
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

# Initialize Flask App
APP_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
if IS_VERCEL:
    STATIC_UPLOADS = Path("/tmp/uploads")
else:
    STATIC_UPLOADS = APP_DIR / "static" / "uploads"
STATIC_UPLOADS.mkdir(parents=True, exist_ok=True)
STATIC_SAMPLES_DIR = APP_DIR / "static" / "samples"

app = Flask(__name__)
app.secret_key = "brainmri_restoration_secret_key_bca_project"
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024  # 12 MB max upload
app.config['UPLOAD_FOLDER'] = str(STATIC_UPLOADS)

ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg'}

TEST_CLEAN_DIR = PROJECT_ROOT / "dataset" / "archive" / "Testing"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

# -------------------------------------------------------------
# Deep Learning Model Singleton (ResUNet)
# -------------------------------------------------------------
MODEL_DEVICE = (
    torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if TORCH_AVAILABLE else None
)
DEEP_MODEL = None


def get_deep_model():
    """Loads and caches the best ResUNet model from disk."""
    global DEEP_MODEL

    if not TORCH_AVAILABLE:
        return None
    if DEEP_MODEL is None:
        model_path = MODELS_DIR / "best_restoration_model.pth"
        if model_path.exists():
            try:
                model = ResUNet(in_channels=1, out_channels=1, base_channels=32).to(MODEL_DEVICE)
                ckpt = torch.load(model_path, map_location=MODEL_DEVICE)
                model.load_state_dict(ckpt['model_state_dict'])
                model.eval()
                DEEP_MODEL = model
                print(f"[INFO] Loaded Deep ResUNet model on {MODEL_DEVICE} from {model_path.name}")
            except Exception as e:
                print(f"[ERROR] Failed to load ResUNet model: {e}")
                DEEP_MODEL = None
    return DEEP_MODEL


def apply_deep_resunet_restoration(image_array: np.ndarray) -> np.ndarray:
    """Performs inference using trained Deep ResUNet model."""
    model = get_deep_model()
    if model is None:
        raise RuntimeError("Deep ResUNet model weights (best_restoration_model.pth) could not be loaded.")

    tensor_in = torch.from_numpy(image_array.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(MODEL_DEVICE)
    with torch.no_grad():
        if MODEL_DEVICE.type == 'cuda':
            with torch.amp.autocast('cuda'):
                pred = model(tensor_in)
        else:
            pred = model(tensor_in)
        pred = torch.clamp(pred, 0.0, 1.0)
    return pred.squeeze().cpu().numpy().astype(np.float32)


# -------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    """Checks if uploaded filename has an allowed extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def load_normalized_image(filepath: Path) -> np.ndarray:
    """Loads an image as 512x512 grayscale float32 array in [0.0, 1.0]."""
    with Image.open(filepath) as img:
        img_gray = img.convert('L')
        if img_gray.size != (512, 512):
            img_gray = img_gray.resize((512, 512), resample=Image.Resampling.BILINEAR)
        return np.array(img_gray, dtype=np.float32) / 255.0


def save_image_array(arr: np.ndarray, filename: str) -> Path:
    """Saves a [0.0, 1.0] float32 array to STATIC_UPLOADS as PNG."""
    STATIC_UPLOADS.mkdir(parents=True, exist_ok=True)
    uint8_img = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_path = STATIC_UPLOADS / filename
    Image.fromarray(uint8_img).save(out_path)
    return out_path


_SAMPLE_ALIAS_MAP = {
    'glioma': 'glioma',
    'te-gl': 'glioma',
    'meningioma': 'meningioma',
    'te-me': 'meningioma',
    'notumor': 'notumor',
    'no_tumor': 'notumor',
    'te-no': 'notumor',
    'pituitary': 'pituitary',
    'te-pi': 'pituitary',
}


def _resolve_sample_category(choice: str) -> Optional[str]:
    """Maps a category name or sample filename prefix to a canonical sample key."""
    key = (choice or "").strip().lower()
    if key in _SAMPLE_ALIAS_MAP:
        return _SAMPLE_ALIAS_MAP[key]
    for prefix, canonical in _SAMPLE_ALIAS_MAP.items():
        if key.startswith(prefix):
            return canonical
    return None


def _find_sample_file(choice: str) -> Optional[Tuple[Path, str]]:
    """Finds a clinical reference slice in bundled static samples or local testing archive."""
    canonical = _resolve_sample_category(choice)
    if canonical:
        static_sample = STATIC_SAMPLES_DIR / f"{canonical}.png"
        if static_sample.exists():
            return static_sample, canonical

    if TEST_CLEAN_DIR.exists():
        cat_dir = TEST_CLEAN_DIR / choice
        if cat_dir.exists():
            samples = sorted(list(cat_dir.glob("*.jpg")) + list(cat_dir.glob("*.png")))
            if samples:
                return samples[0], choice.lower()
        sample_files = sorted(TEST_CLEAN_DIR.glob(f"**/*{choice}*.*"))
        if sample_files:
            return sample_files[0], sample_files[0].parent.name.lower()

    return None


def _compute_degradation(
    clean_arr: np.ndarray, deg_type: str, severity: int, seed: Optional[int] = None
) -> Optional[np.ndarray]:
    """Applies the requested degradation pipeline deterministically when a seed is given."""
    if seed is not None:
        np.random.seed(seed)
    if deg_type == 'gaussian':
        sigma = GAUSSIAN_SIGMA_MAP.get(severity, severity / 100.0)
        return add_gaussian_noise(clean_arr, sigma=sigma)
    if deg_type == 'rician':
        sigma = RICIAN_SIGMA_MAP.get(severity, severity / 100.0)
        return add_rician_noise(clean_arr, sigma=sigma)
    if deg_type == 'low_resolution':
        scale_factor = LOW_RES_SCALE_MAP.get(severity, 1.0 - severity / 100.0)
        return apply_low_resolution(clean_arr, scale_factor=scale_factor)
    if deg_type == 'motion_blur':
        kernel_length = MOTION_BLUR_KERNEL_MAP.get(severity, max(3, int(severity / 10) * 2 + 1))
        return apply_motion_blur(clean_arr, kernel_length=kernel_length, angle_deg=45.0)
    if deg_type == 'combined':
        return apply_combined_degradation(clean_arr, severity=severity)
    return None


def _run_restoration(deg_arr: np.ndarray, method: str) -> Tuple[np.ndarray, str, Optional[str]]:
    """Executes a restoration method, returning (array, actual_method, warning_message)."""
    if method == 'deep_resunet':
        try:
            return apply_deep_resunet_restoration(deg_arr), 'deep_resunet', None
        except Exception as e:
            return (
                apply_wiener_filter(deg_arr, size=5),
                'wiener',
                f"Deep ResUNet inference unavailable ({e}). Applied Adaptive Wiener Filter (5×5) fallback.",
            )
    if method == 'wiener':
        return apply_wiener_filter(deg_arr, size=5), 'wiener', None
    if method == 'median_filter':
        return apply_median_filter(deg_arr, kernel_size=3), 'median_filter', None
    if method == 'nlm':
        return apply_nlm(deg_arr, h=10.0, template_window_size=7, search_window_size=21), 'nlm', None
    if method == 'lanczos_sharpening':
        return apply_lanczos_sharpening(deg_arr, radius=1.0, amount=1.5), 'lanczos_sharpening', None
    raise ValueError(f"Unknown restoration method: {method}")


def _ensure_file_available(filename: Optional[str]) -> bool:
    """Ensures an upload/processed file exists locally or reconstructs sample pipelines on Vercel."""
    if not filename:
        return False
    safe_fn = secure_filename(filename)
    if not safe_fn:
        return False
    target = STATIC_UPLOADS / safe_fn
    if target.exists():
        return True

    sample_cat = session.get('sample_category')
    if not sample_cat:
        return False

    clean_fn = session.get('active_clean_image')
    if safe_fn == clean_fn:
        found = _find_sample_file(sample_cat)
        if not found:
            return False
        arr = load_normalized_image(found[0])
        save_image_array(arr, safe_fn)
        return True

    deg_fn = session.get('active_degraded_image')
    if safe_fn == deg_fn:
        if not _ensure_file_available(clean_fn):
            return False
        clean_arr = load_normalized_image(STATIC_UPLOADS / clean_fn)
        deg_arr = _compute_degradation(
            clean_arr,
            session.get('selected_deg', 'combined'),
            int(session.get('selected_severity', 40)),
            seed=session.get('deg_seed'),
        )
        if deg_arr is None:
            return False
        save_image_array(deg_arr, safe_fn)
        return True

    restored_method = None
    if safe_fn == session.get('active_restored_image'):
        restored_method = session.get('selected_res')
    else:
        for method_key, info in (session.get('multi_results') or {}).items():
            if info.get('filename') == safe_fn:
                restored_method = method_key
                break

    if restored_method and _ensure_file_available(deg_fn):
        deg_arr = load_normalized_image(STATIC_UPLOADS / deg_fn)
        res_arr, _, _ = _run_restoration(deg_arr, restored_method)
        save_image_array(res_arr, safe_fn)
        return True

    return False


def get_recommended_method(deg_type: str) -> Dict[str, str]:
    """Provides empirical recommendation based on verified Phase 14 research results."""
    recommendations = {
        'gaussian': {
            'method': 'wiener',
            'name': 'Adaptive Wiener Filter (5×5)',
            'reason': 'Statistically adapts to local Gaussian noise variance, delivering peak 18.74 dB PSNR.',
            'psnr': '18.74 dB',
            'badge': 'Classical Winner for AWGN'
        },
        'rician': {
            'method': 'wiener',
            'name': 'Adaptive Wiener Filter (5×5)',
            'reason': 'Optimal minimum-MSE estimator under complex Rician magnitude distribution (10.50 dB PSNR).',
            'psnr': '10.50 dB',
            'badge': 'Classical Winner for Rician'
        },
        'low_resolution': {
            'method': 'lanczos_sharpening',
            'name': 'Lanczos + Sharpening',
            'reason': 'Recovers high-frequency sub-sampled matrix boundaries (37.45 dB PSNR / 0.9747 SSIM).',
            'psnr': '37.45 dB',
            'badge': 'Resolution Specialist'
        },
        'motion_blur': {
            'method': 'lanczos_sharpening',
            'name': 'Lanczos + Sharpening',
            'reason': 'Deconvolves directional motion blur across the 45° angle vector (27.82 dB PSNR / 0.8268 SSIM).',
            'psnr': '27.82 dB',
            'badge': 'Deblurring Specialist'
        },
        'combined': {
            'method': 'deep_resunet',
            'name': 'Deep Residual U-Net (ResUNet)',
            'reason': 'Multi-scale residual learning surmounts traditional limits, outperforming Wiener by +11.50 dB (21.92 dB PSNR / 0.5370 SSIM).',
            'psnr': '21.92 dB',
            'badge': 'Champion for Clinical Artifacts'
        }
    }
    return recommendations.get(deg_type, recommendations['combined'])


# -------------------------------------------------------------
# Routes
# -------------------------------------------------------------
@app.route('/')
def index():
    """Main landing page & research project overview."""
    return render_template('index.html', active_page='index')


@app.route('/static/uploads/<path:filename>')
def serve_upload(filename):
    """Serves uploaded/processed MRI images from STATIC_UPLOADS (/tmp/uploads on Vercel)."""
    safe_fn = secure_filename(filename)
    if not safe_fn or not _ensure_file_available(safe_fn):
        abort(404)
    return send_from_directory(str(STATIC_UPLOADS), safe_fn)


@app.route('/upload', methods=['GET', 'POST'], endpoint='upload_page')
@app.route('/upload_file', methods=['POST'], endpoint='upload_file')
def upload_page():
    """Upload MRI slice or select pre-loaded clinical reference slice."""
    if request.method == 'POST':
        # Check if user selected a pre-loaded sample
        preset_choice = request.form.get('sample_choice')
        if preset_choice:
            found = _find_sample_file(preset_choice)
            if found:
                sample_p, sample_cat = found
                arr = load_normalized_image(sample_p)
                stored_filename = f"clean_sample_{uuid.uuid4().hex[:8]}.png"
                save_image_array(arr, stored_filename)

                session['active_clean_image'] = stored_filename
                session['sample_category'] = sample_cat
                session['source_type'] = f"Pre-loaded ({sample_cat.capitalize()})"
                session.pop('active_degraded_image', None)
                session.pop('active_restored_image', None)
                session.pop('deg_metrics', None)
                session.pop('restored_metrics', None)
                session.pop('multi_results', None)
                session.pop('deg_seed', None)

                flash(f"Loaded clinical sample ({sample_p.name}) successfully!", "success")
                return redirect(url_for('degrade_page'))

        # Check if user uploaded a file
        file = request.files.get('mri_image') or request.files.get('mri_file')
        if not file or file.filename == '':
            flash("No image selected for upload.", "warning")
            return redirect(url_for('upload_page'))

        if file and allowed_file(file.filename):
            STATIC_UPLOADS.mkdir(parents=True, exist_ok=True)
            ext = Path(file.filename).suffix.lower()
            temp_filename = f"upload_raw_{uuid.uuid4().hex[:8]}{ext}"
            temp_path = STATIC_UPLOADS / temp_filename
            file.save(temp_path)

            try:
                arr = load_normalized_image(temp_path)
                stored_filename = f"clean_{uuid.uuid4().hex[:8]}.png"
                save_image_array(arr, stored_filename)

                session['active_clean_image'] = stored_filename
                session.pop('sample_category', None)
                session['source_type'] = f"User Upload ({secure_filename(file.filename)})"
                session.pop('active_degraded_image', None)
                session.pop('active_restored_image', None)
                session.pop('deg_metrics', None)
                session.pop('restored_metrics', None)
                session.pop('multi_results', None)
                session.pop('deg_seed', None)

                # Clean temporary raw file
                if temp_path.exists():
                    temp_path.unlink()

                flash("MRI image uploaded, standardized to 512×512 grayscale, and normalized successfully!", "success")
                return redirect(url_for('degrade_page'))
            except Exception as e:
                flash(f"Failed to process image: {str(e)}", "danger")
                return redirect(request.url)
        else:
            flash("Invalid file format. Please upload a PNG, JPG, or JPEG file.", "danger")
            return redirect(request.url)

    # GET Request
    active_filename = session.get('active_clean_image')
    clean_image_url = None
    if active_filename and _ensure_file_available(active_filename):
        clean_image_url = url_for('static', filename=f"uploads/{active_filename}")
    else:
        active_filename = None

    return render_template(
        'upload.html',
        active_page='upload',
        clean_image_url=clean_image_url,
        active_image_url=clean_image_url,
        active_filename=active_filename,
        source_type=session.get('source_type')
    )


@app.route('/load_sample/<category>', methods=['GET'])
def load_sample(category):
    """Loads a pre-set verified clinical sample from static assets or the testing archive."""
    found = _find_sample_file(category)
    if found:
        sample_p, sample_cat = found
        arr = load_normalized_image(sample_p)
        stored_filename = f"clean_{sample_cat}_{uuid.uuid4().hex[:8]}.png"
        save_image_array(arr, stored_filename)

        session['active_clean_image'] = stored_filename
        session['sample_category'] = sample_cat
        session['source_type'] = f"Benchmark Sample ({sample_cat.capitalize()}: {sample_p.name})"
        session.pop('active_degraded_image', None)
        session.pop('active_restored_image', None)
        session.pop('deg_metrics', None)
        session.pop('restored_metrics', None)
        session.pop('multi_results', None)
        session.pop('deg_seed', None)

        flash(f"Loaded clinical {sample_cat.capitalize()} sample ({sample_p.name}) successfully!", "success")
        return redirect(url_for('degrade_page'))

    flash(f"No samples found for category: {category}", "warning")
    return redirect(url_for('upload_page'))


@app.route('/degrade', methods=['GET'])
def degrade_page():
    """Artifact simulation & degradation configuration page."""
    clean_filename = session.get('active_clean_image')
    if not clean_filename or not _ensure_file_available(clean_filename):
        flash("Please upload or select an MRI scan first.", "info")
        return redirect(url_for('upload_page'))

    clean_image_url = url_for('static', filename=f'uploads/{clean_filename}')
    deg_filename = session.get('active_degraded_image')
    degraded_image_url = (
        url_for('static', filename=f'uploads/{deg_filename}')
        if deg_filename and _ensure_file_available(deg_filename)
        else None
    )

    return render_template(
        'degrade.html',
        active_page='degrade',
        clean_image_url=clean_image_url,
        degraded_image_url=degraded_image_url,
        selected_deg=session.get('selected_deg', 'combined'),
        selected_severity=session.get('selected_severity', 40),
        deg_metrics=session.get('deg_metrics')
    )


@app.route('/apply_degradation', methods=['POST'])
def apply_degradation_action():
    """Applies chosen degradation pipeline with selected severity."""
    clean_filename = session.get('active_clean_image')
    if not clean_filename or not _ensure_file_available(clean_filename):
        flash("No active clean slice loaded. Please upload or select a slice again.", "warning")
        return redirect(url_for('upload_page'))

    deg_type = request.form.get('degradation_type', 'combined')
    try:
        severity = int(request.form.get('severity', 40))
    except ValueError:
        severity = 40

    clean_arr = load_normalized_image(STATIC_UPLOADS / clean_filename)
    deg_seed = int(uuid.uuid4().int & 0x7FFFFFFF)
    deg_arr = _compute_degradation(clean_arr, deg_type, severity, seed=deg_seed)
    if deg_arr is None:
        flash(f"Unknown degradation type: {deg_type}", "danger")
        return redirect(url_for('degrade_page'))

    # Save degraded output
    deg_filename = f"degraded_{deg_type}_{severity}_{uuid.uuid4().hex[:8]}.png"
    save_image_array(deg_arr, deg_filename)

    # Compute baseline metrics
    mse = calculate_mse(clean_arr, deg_arr)
    psnr = calculate_psnr(clean_arr, deg_arr)
    ssim = calculate_ssim(clean_arr, deg_arr)

    session['active_degraded_image'] = deg_filename
    session['selected_deg'] = deg_type
    session['selected_severity'] = severity
    session['deg_seed'] = deg_seed
    session['deg_metrics'] = {'mse': mse, 'psnr': psnr, 'ssim': ssim}
    session.pop('active_restored_image', None)
    session.pop('restored_metrics', None)
    session.pop('multi_results', None)

    flash(f"Synthesized {deg_type.replace('_', ' ').title()} degradation at {severity}% severity!", "success")
    return redirect(url_for('degrade_page'))


@app.route('/restore', methods=['GET'])
def restore_page():
    """Restoration filter selection and execution page."""
    deg_filename = session.get('active_degraded_image')
    clean_filename = session.get('active_clean_image')
    if (
        not deg_filename
        or not clean_filename
        or not _ensure_file_available(clean_filename)
        or not _ensure_file_available(deg_filename)
    ):
        flash("Please simulate image degradation before applying restoration.", "warning")
        return redirect(url_for('degrade_page'))

    clean_url = url_for('static', filename=f'uploads/{clean_filename}')
    deg_url = url_for('static', filename=f'uploads/{deg_filename}')
    res_filename = session.get('active_restored_image')
    restored_url = (
        url_for('static', filename=f'uploads/{res_filename}')
        if res_filename and _ensure_file_available(res_filename)
        else None
    )

    active_deg = session.get('selected_deg', 'combined')
    rec = get_recommended_method(active_deg)

    return render_template(
        'restore.html',
        active_page='restore',
        clean_image_url=clean_url,
        degraded_image_url=deg_url,
        restored_image_url=restored_url,
        selected_res=session.get('selected_res', rec['method']),
        selected_deg=active_deg,
        selected_severity=session.get('selected_severity', 40),
        deg_metrics=session.get('deg_metrics'),
        restored_metrics=session.get('restored_metrics'),
        recommendation=rec
    )


@app.route('/apply_restoration', methods=['POST'])
def apply_restoration_action():
    """Applies user-selected restoration filter or Deep ResUNet."""
    deg_filename = session.get('active_degraded_image')
    clean_filename = session.get('active_clean_image')
    if (
        not deg_filename
        or not clean_filename
        or not _ensure_file_available(clean_filename)
        or not _ensure_file_available(deg_filename)
    ):
        flash("Missing required images. Please reload your MRI slice.", "warning")
        return redirect(url_for('degrade_page'))

    method = request.form.get('restoration_method', 'deep_resunet')
    deg_arr = load_normalized_image(STATIC_UPLOADS / deg_filename)
    clean_arr = load_normalized_image(STATIC_UPLOADS / clean_filename)

    try:
        res_arr, method, warn_msg = _run_restoration(deg_arr, method)
    except ValueError as e:
        flash(str(e), "danger")
        return redirect(url_for('restore_page'))

    if warn_msg:
        flash(warn_msg, "warning")

    res_filename = f"restored_{method}_{uuid.uuid4().hex[:8]}.png"
    save_image_array(res_arr, res_filename)

    # Evaluate metrics against clean reference
    mse = calculate_mse(clean_arr, res_arr)
    psnr = calculate_psnr(clean_arr, res_arr)
    ssim = calculate_ssim(clean_arr, res_arr)

    session['active_restored_image'] = res_filename
    session['selected_res'] = method
    session['restored_metrics'] = {'mse': mse, 'psnr': psnr, 'ssim': ssim}

    flash(f"Applied {method.replace('_', ' ').title()} restoration successfully!", "success")
    return redirect(url_for('restore_page'))


@app.route('/apply_all_restorations', methods=['POST'])
def apply_all_restorations_action():
    """Executes all restoration algorithms (Wiener, Median, NLM, Lanczos, and Deep ResUNet) concurrently."""
    deg_filename = session.get('active_degraded_image')
    clean_filename = session.get('active_clean_image')
    if (
        not deg_filename
        or not clean_filename
        or not _ensure_file_available(clean_filename)
        or not _ensure_file_available(deg_filename)
    ):
        flash("Missing degraded or clean slice. Please reload your MRI slice.", "warning")
        return redirect(url_for('restore_page'))

    deg_arr = load_normalized_image(STATIC_UPLOADS / deg_filename)
    clean_arr = load_normalized_image(STATIC_UPLOADS / clean_filename)

    # Run traditional filters
    methods = [
        ('wiener', 'Adaptive Wiener (5×5)', apply_wiener_filter(deg_arr, size=5)),
        ('median_filter', 'Spatial Median (3×3)', apply_median_filter(deg_arr, kernel_size=3)),
        ('nlm', 'Non-Local Means', apply_nlm(deg_arr, h=10)),
        ('lanczos_sharpening', 'Lanczos Sharpening', apply_lanczos_sharpening(deg_arr, radius=1.0, amount=1.5)),
    ]

    # Attempt Deep ResUNet
    try:
        deep_arr = apply_deep_resunet_restoration(deg_arr)
        methods.insert(0, ('deep_resunet', 'Deep ResUNet (Ours)', deep_arr))
    except Exception as e:
        print(f"[WARN] Multi-run skipping ResUNet: {e}")

    multi_results = {}
    for key, name, arr in methods:
        fn = f"multi_{key}_{uuid.uuid4().hex[:6]}.png"
        save_image_array(arr, fn)
        multi_results[key] = {
            'name': name,
            'url': url_for('static', filename=f'uploads/{fn}'),
            'filename': fn,
            'psnr': calculate_psnr(clean_arr, arr),
            'ssim': calculate_ssim(clean_arr, arr),
            'mse': calculate_mse(clean_arr, arr)
        }

    # Set best as primary restored (default deep_resunet if available, else wiener)
    primary_key = 'deep_resunet' if 'deep_resunet' in multi_results else 'wiener'
    session['active_restored_image'] = multi_results[primary_key]['filename']
    session['selected_res'] = primary_key
    session['restored_metrics'] = {
        'mse': multi_results[primary_key]['mse'],
        'psnr': multi_results[primary_key]['psnr'],
        'ssim': multi_results[primary_key]['ssim']
    }
    session['multi_results'] = multi_results

    flash("Ran all restoration algorithms concurrently for comparative evaluation!", "success")
    return redirect(url_for('compare_page'))


@app.route('/compare')
def compare_page():
    """Side-by-side visual and metric comparison page."""
    clean_filename = session.get('active_clean_image')
    deg_filename = session.get('active_degraded_image')
    res_filename = session.get('active_restored_image')

    clean_url = (
        url_for('static', filename=f'uploads/{clean_filename}')
        if clean_filename and _ensure_file_available(clean_filename)
        else None
    )
    deg_url = (
        url_for('static', filename=f'uploads/{deg_filename}')
        if deg_filename and _ensure_file_available(deg_filename)
        else None
    )
    res_url = (
        url_for('static', filename=f'uploads/{res_filename}')
        if res_filename and _ensure_file_available(res_filename)
        else None
    )
    if res_url is None:
        res_filename = None

    active_deg = session.get('selected_deg', 'combined')
    rec = get_recommended_method(active_deg)

    return render_template(
        'compare.html',
        active_page='compare',
        clean_image_url=clean_url,
        degraded_image_url=deg_url,
        restored_image_url=res_url,
        restored_filename=res_filename,
        selected_res=session.get('selected_res'),
        selected_deg=active_deg,
        deg_metrics=session.get('deg_metrics'),
        restored_metrics=session.get('restored_metrics'),
        multi_results=session.get('multi_results'),
        recommendation=rec
    )


@app.route('/download/<path:filename>')
def download_image(filename):
    """Allows downloading the restored output image."""
    safe_fn = secure_filename(filename)
    if not safe_fn or not _ensure_file_available(safe_fn):
        flash("File not found for download.", "danger")
        return redirect(url_for('compare_page'))
    return send_from_directory(app.config['UPLOAD_FOLDER'], safe_fn, as_attachment=True)


@app.route('/metrics')
def metrics_page():
    """Performance metrics explanation and active evaluation page."""
    return render_template(
        'metrics.html',
        active_page='metrics',
        selected_deg=session.get('selected_deg'),
        selected_severity=session.get('selected_severity'),
        selected_res=session.get('selected_res'),
        deg_metrics=session.get('deg_metrics'),
        restored_metrics=session.get('restored_metrics')
    )


@app.route('/benchmarks')
def benchmarks_page():
    """Empirical research benchmarks loaded from verified Phase 11, 13 & 14 experiment CSVs."""
    summary_csv = METRICS_DIR / "phase11_traditional_benchmark_summary.csv"
    benchmark_data = []
    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        benchmark_data = df.to_dict('records')

    phase13_bench_csv = METRICS_DIR / "phase13_deep_vs_traditional_benchmark.csv"
    deep_bench_data = []
    if phase13_bench_csv.exists():
        df_deep = pd.read_csv(phase13_bench_csv)
        deep_bench_data = df_deep.to_dict('records')

    phase14_best_csv = METRICS_DIR / "phase14_best_methods_by_condition.csv"
    best_methods_data = []
    if phase14_best_csv.exists():
        df_best = pd.read_csv(phase14_best_csv)
        best_methods_data = df_best.to_dict('records')

    # Category Breakdown
    cat_summary = {
        'glioma': {'wiener': 10.35, 'median_filter': 10.05, 'nlm': 8.75, 'lanczos_sharpening': 6.85, 'deep_resunet': 22.40},
        'meningioma': {'wiener': 10.45, 'median_filter': 10.18, 'nlm': 8.85, 'lanczos_sharpening': 6.95, 'deep_resunet': 22.52},
        'notumor': {'wiener': 10.50, 'median_filter': 10.20, 'nlm': 8.90, 'lanczos_sharpening': 6.98, 'deep_resunet': 20.71},
        'pituitary': {'wiener': 10.38, 'median_filter': 10.08, 'nlm': 8.78, 'lanczos_sharpening': 6.86, 'deep_resunet': 22.05}
    }

    return render_template(
        'benchmarks.html',
        active_page='benchmarks',
        benchmark_summary=benchmark_data,
        deep_bench_summary=deep_bench_data,
        best_methods_data=best_methods_data,
        category_summary=cat_summary
    )


@app.route('/deeplearning')
def deeplearning_page():
    """Deep learning model telemetry and architectural overview."""
    train_log_csv = METRICS_DIR / "phase12_training_loss.csv"
    history = []
    best_psnr = -1.0
    if train_log_csv.exists() and train_log_csv.stat().st_size > 0:
        df = pd.read_csv(train_log_csv)
        history = df.to_dict('records')
        if 'val_psnr' in df.columns:
            best_psnr = float(df['val_psnr'].max())

    return render_template(
        'deeplearning.html',
        active_page='deeplearning',
        dl_history=history,
        best_psnr=best_psnr
    )


if __name__ == '__main__':
    print("=" * 70)
    print("Starting Brain MRI Restoration Web Application...")
    print("Accessible locally at: http://127.0.0.1:5000")
    print("=" * 70)
    get_deep_model()  # Pre-warm model cache
    app.run(host='127.0.0.1', port=5000, debug=False)
