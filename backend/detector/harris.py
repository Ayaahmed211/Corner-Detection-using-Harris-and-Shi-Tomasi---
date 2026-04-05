
import numpy as np
from scipy.ndimage import convolve, maximum_filter
from PIL import Image
import io
import base64
import time


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def _to_grayscale(img_array: np.ndarray) -> np.ndarray:
    """Convert an H×W×C image to float64 grayscale in [0, 1]."""
    if img_array.ndim == 2:
        return img_array.astype(np.float64) / 255.0
    # Weighted luminance conversion (ITU-R BT.601)
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float64) / 255.0


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a 2-D Gaussian kernel of given size and sigma."""
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _sobel_gradients(gray: np.ndarray):
    """
    Compute image gradients Ix and Iy using the Sobel operator (hand-coded).
    Sobel kernels:
        Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        Ky = Kx.T
    """
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = Kx.T

    Ix = convolve(gray, Kx, mode='reflect')
    Iy = convolve(gray, Ky, mode='reflect')
    return Ix, Iy


def _build_structure_matrix(Ix, Iy, window_size: int, sigma: float):
    """
    Compute per-pixel elements of the structure (second-moment) matrix M:
        Ixx = Ix² smoothed with Gaussian
        Iyy = Iy² smoothed with Gaussian
        Ixy = Ix·Iy smoothed with Gaussian
    """
    gauss = _gaussian_kernel(window_size, sigma)

    Ixx = convolve(Ix * Ix, gauss, mode='reflect')
    Iyy = convolve(Iy * Iy, gauss, mode='reflect')
    Ixy = convolve(Ix * Iy, gauss, mode='reflect')

    return Ixx, Iyy, Ixy


def _non_max_suppression(response: np.ndarray, nms_size: int) -> np.ndarray:
    """Keep only pixels that are the local maximum in a (nms_size × nms_size) window."""
    local_max = maximum_filter(response, size=nms_size)
    return response == local_max


# ──────────────────────────────────────────────
#  Harris Corner Response
# ──────────────────────────────────────────────

def harris_response(Ixx, Iyy, Ixy, k: float = 0.05) -> np.ndarray:
    """
    R = det(M) - k · trace(M)²
      det(M)   = Ixx·Iyy - Ixy²
      trace(M) = Ixx + Iyy
    """
    det   = Ixx * Iyy - Ixy ** 2
    trace = Ixx + Iyy
    return det - k * (trace ** 2)


# ──────────────────────────────────────────────
#  λ- (Minimum Eigenvalue) Response  — Shi-Tomasi
# ──────────────────────────────────────────────

def lambda_minus_response(Ixx, Iyy, Ixy) -> np.ndarray:
    """
    Minimum eigenvalue of M at every pixel:
        λ- = (trace/2) - sqrt((trace/2)² - det)
    which equals:
        λ- = 0.5 * [(Ixx+Iyy) - sqrt((Ixx-Iyy)²  + 4·Ixy²)]
    """
    half_trace = (Ixx + Iyy) / 2.0
    disc = np.sqrt(np.maximum(((Ixx - Iyy) / 2.0) ** 2 + Ixy ** 2, 0.0))
    return half_trace - disc


# ──────────────────────────────────────────────
#  Main entry-point called by Django views
# ──────────────────────────────────────────────

def detect_corners(
    pil_image: Image.Image,
    method: str = "harris",          # "harris" | "lambda_minus" | "both"
    k: float = 0.05,                 # Harris sensitivity constant
    window_size: int = 5,            # Gaussian smoothing window
    sigma: float = 1.0,              # Gaussian sigma
    threshold_ratio: float = 0.01,   # fraction of max response kept
    nms_size: int = 7,               # non-max suppression window
) -> dict:
    """
    Detect corners in a PIL image using Harris and/or λ-.

    Returns a dict with:
        harris_result  | lambda_result  (base64 PNG overlays)
        harris_count   | lambda_count   (number of keypoints)
        harris_time    | lambda_time    (seconds)
        total_time
    """
    img_array = np.array(pil_image.convert("RGB"))
    gray = _to_grayscale(img_array)

    # ── shared pre-processing ───────────────────────────────────────────────
    t0 = time.perf_counter()
    Ix, Iy = _sobel_gradients(gray)
    Ixx, Iyy, Ixy = _build_structure_matrix(Ix, Iy, window_size, sigma)
    t_preprocess = time.perf_counter() - t0

    result = {"total_time": 0.0}

    # ── Harris ──────────────────────────────────────────────────────────────
    if method in ("harris", "both"):
        t_start = time.perf_counter()

        R_harris = harris_response(Ixx, Iyy, Ixy, k)

        # threshold
        thresh = threshold_ratio * R_harris.max()
        corners_harris = (R_harris > thresh) & _non_max_suppression(R_harris, nms_size)

        t_harris = time.perf_counter() - t_start + t_preprocess

        points_harris = list(zip(*np.where(corners_harris)))  # (row, col) pairs
        result["harris_time"]   = round(t_harris, 4)
        result["harris_count"]  = len(points_harris)
        result["harris_result"] = _overlay_to_base64(img_array, points_harris, color=(255, 0, 0))

    # ── λ- ──────────────────────────────────────────────────────────────────
    if method in ("lambda_minus", "both"):
        t_start = time.perf_counter()

        R_lambda = lambda_minus_response(Ixx, Iyy, Ixy)

        thresh = threshold_ratio * R_lambda.max()
        corners_lambda = (R_lambda > thresh) & _non_max_suppression(R_lambda, nms_size)

        t_lambda = time.perf_counter() - t_start + t_preprocess

        points_lambda = list(zip(*np.where(corners_lambda)))
        result["lambda_time"]   = round(t_lambda, 4)
        result["lambda_count"]  = len(points_lambda)
        result["lambda_result"] = _overlay_to_base64(img_array, points_lambda, color=(0, 200, 0))

    result["total_time"] = round(time.perf_counter() - t0, 4)
    return result


# ──────────────────────────────────────────────
#  Visualisation helper
# ──────────────────────────────────────────────

def _overlay_to_base64(img_array: np.ndarray, points: list, color=(255, 0, 0)) -> str:
    """Draw detected corners on the image and return as a base64-encoded PNG string."""
    overlay = img_array.copy()

    # Draw a small cross (+) at each corner
    r, g, b = color
    radius = 4
    for row, col in points:
        for d in range(-radius, radius + 1):
            # horizontal arm
            c = col + d
            if 0 <= c < overlay.shape[1]:
                overlay[row, c] = [r, g, b]
            # vertical arm
            rr = row + d
            if 0 <= rr < overlay.shape[0]:
                overlay[rr, col] = [r, g, b]

    pil_out = Image.fromarray(overlay.astype(np.uint8))
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")