"""Metrics module for Brain MRI restoration project.
Provides MSE, PSNR, SSIM, and experiment logging tools.
"""

from pathlib import Path
from typing import Union, Dict, Any
import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from skimage.metrics import structural_similarity
except ImportError:
    structural_similarity = None


def calculate_mse(clean: np.ndarray, degraded: np.ndarray) -> float:
    """Calculates Mean Squared Error between clean reference and degraded/restored image.
    
    MSE = (1 / (M * N)) * sum((clean - degraded)^2)
    """
    diff = clean.astype(np.float64) - degraded.astype(np.float64)
    return float(np.mean(diff ** 2))


def calculate_psnr(clean: np.ndarray, degraded: np.ndarray, max_val: float = 1.0) -> float:
    """Calculates Peak Signal-to-Noise Ratio (dB) between clean and degraded/restored image.
    
    PSNR = 10 * log10(max_val^2 / MSE)
    """
    mse = calculate_mse(clean, degraded)
    if mse == 0.0:
        return 99.0  # Convention for identical images
    return float(10.0 * np.log10((max_val ** 2) / mse))


def calculate_ssim(clean: np.ndarray, degraded: np.ndarray, max_val: float = 1.0) -> float:
    """Calculates Structural Similarity Index (SSIM) between clean and degraded/restored image."""
    if structural_similarity is not None:
        return float(structural_similarity(clean, degraded, data_range=max_val))
    # Closed-form SSIM (Wang et al. 2004) when skimage is not installed
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    mu_x = float(np.mean(clean))
    mu_y = float(np.mean(degraded))
    sigma_x_sq = float(np.var(clean))
    sigma_y_sq = float(np.var(degraded))
    sigma_xy = float(np.mean((clean - mu_x) * (degraded - mu_y)))
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return float(np.clip(numerator / (denominator + 1e-12), -1.0, 1.0))


def save_metrics(df: pd.DataFrame, output_path: Union[str, Path]) -> None:
    """Saves metrics dataframe to CSV format."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)
