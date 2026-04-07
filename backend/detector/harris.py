import numpy as np
from scipy.ndimage import convolve
from PIL import Image
import io
import base64
import time


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def _to_grayscale(img_array: np.ndarray) -> np.ndarray:
    """
    Convert an H×W×C image to float64 grayscale.
    Uses BGR luminance weights to match OpenCV/C++ convention:
        gray = 0.114*R + 0.587*G + 0.299*B
    NOTE: C++ receives BGR from OpenCV so its coefficients are applied as
          0.114*B_ch + 0.587*G_ch + 0.299*R_ch, which equals the standard
          luminance formula when channel order is BGR.
          Here img_array is RGB (from PIL), so we apply weights accordingly.
    """
    if img_array.ndim == 2:
        return img_array.astype(np.float64)
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    # Match C++: 0.114*R + 0.587*G + 0.299*B  (same luminance, PIL is RGB)
    return (0.114 * r + 0.587 * g + 0.299 * b).astype(np.float64)


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a 2-D Gaussian kernel of given size and sigma."""
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _sobel_gradients(gray: np.ndarray):
    """
    Compute image gradients Ix and Iy using the Sobel operator.
    Matches C++ GetSobelX / GetSobelY with REPLICATE padding.
    """
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = Kx.T  # transpose = vertical gradient

    Ix = convolve(gray, Kx, mode='nearest')   # 'nearest' == REPLICATE
    Iy = convolve(gray, Ky, mode='nearest')
    return Ix, Iy


def _build_structure_matrix(Ix, Iy, sigma: float = 1.0):
    """
    Compute per-pixel elements of the structure (second-moment) matrix M.
    Gaussian kernel size is derived from sigma the same way OpenCV does it
    (size = 2 * round(2*sigma) + 1, minimum 3).
    """
    half = max(1, round(2 * sigma))
    size = 2 * half + 1
    gauss = _gaussian_kernel(size, sigma)

    Ixx = convolve(Ix * Ix, gauss, mode='nearest')
    Iyy = convolve(Iy * Iy, gauss, mode='nearest')
    Ixy = convolve(Ix * Iy, gauss, mode='nearest')
    return Ixx, Iyy, Ixy


def _non_max_suppression(response: np.ndarray, threshold: float, radius: int):
    """
    Vectorised NMS — matches C++ NonMaximumSuppression logic exactly:
      - Border pixels within `radius` of the edge are excluded.
      - A pixel is a keypoint only if STRICTLY greater than every neighbour
        in the (2*radius+1)² window (ties disqualify, matching C++ >= check).
      - Returns list of (row, col, response) sorted by response descending.

    Strategy: maximum_filter handles the heavy lifting (vectorised C under
    the hood); the tiny surviving candidate set is then tie-checked in a
    loop — this is fast because very few pixels survive steps 1-3.
    """
    from scipy.ndimage import maximum_filter

    h, w = response.shape
    win = 2 * radius + 1

    # Step 1 — vectorised threshold pre-filter
    above = response > threshold

    # Step 2 — vectorised local-maximum filter
    #   'constant' padding with -inf so border neighbours don't inflate max
    local_max = maximum_filter(response, size=win, mode='constant', cval=-np.inf)
    candidate_mask = above & (response == local_max)

    # Step 3 — enforce C++ border exclusion (skip radius rows/cols on each side)
    candidate_mask[:radius, :]  = False
    candidate_mask[-radius:, :] = False
    candidate_mask[:, :radius]  = False
    candidate_mask[:, -radius:] = False

    # Step 4 — tie-break: only survivors of step 3 are looped (tiny set)
    centre_idx = radius * win + radius          # flat index of centre in patch
    rows, cols = np.where(candidate_mask)
    keep = []
    for y, x in zip(rows, cols):
        val = response[y, x]
        patch = response[y - radius: y + radius + 1,
                         x - radius: x + radius + 1].ravel()
        if np.any(np.delete(patch, centre_idx) >= val):
            continue                            # neighbour ties or exceeds → skip
        keep.append((int(y), int(x), float(val)))

    # Sort descending by response (mirrors C++ std::sort)
    keep.sort(key=lambda kp: kp[2], reverse=True)
    return keep


# ──────────────────────────────────────────────
#  Harris Corner Response
# ──────────────────────────────────────────────

def _harris_response_map(Ixx, Iyy, Ixy, k: float = 0.05) -> np.ndarray:
    """
    R = det(M) - k · trace(M)²
    Matches C++ DetectHarris response computation exactly.
    """
    det   = Ixx * Iyy - Ixy ** 2
    trace = Ixx + Iyy
    return det - k * (trace ** 2)


# ──────────────────────────────────────────────
#  λ- (Minimum Eigenvalue) Response — Shi-Tomasi
# ──────────────────────────────────────────────

def _lambda_minus_response_map(Ixx, Iyy, Ixy) -> np.ndarray:
    """
    Minimum eigenvalue of M at every pixel using the C++ formula:
        inner = trace² - 4·det
        λ- = (trace - sqrt(inner)) / 2    if inner >= 0, else 0
    """
    trace = Ixx + Iyy
    det   = Ixx * Iyy - Ixy ** 2
    inner = trace ** 2 - 4.0 * det
    lambda_min = np.where(inner >= 0.0, (trace - np.sqrt(np.maximum(inner, 0.0))) / 2.0, 0.0)
    return lambda_min


# ──────────────────────────────────────────────
#  Main entry-point called by Django views
# ──────────────────────────────────────────────

def detect_corners(
    pil_image: Image.Image,
    method: str = "harris",        # "harris" | "lambda_minus" | "both"
    k: float = 0.05,               # Harris sensitivity constant
    sigma: float = 1.0,            # Gaussian sigma for structure matrix
    threshold: float = 1000.0,     # Absolute response threshold (matches C++)
    nms_radius: int = 3,           # NMS window half-size (C++ default radius)
    # ── legacy parameters kept for backward compatibility ──────────────────
    window_size: int = None,       # ignored (sigma drives kernel size now)
    threshold_ratio: float = None, # if passed, overrides threshold as ratio×max
    nms_size: int = None,          # old name for nms_radius (half = size//2)
) -> dict:
    """
    Detect corners in a PIL image using Harris and/or λ-.

    Returns a dict with:
        harris_result  | lambda_result  (base64 PNG overlays)
        harris_count   | lambda_count   (number of keypoints)
        harris_time    | lambda_time    (seconds)
        total_time
    """
    # ── resolve legacy / renamed parameters ────────────────────────────────
    if nms_size is not None:
        nms_radius = nms_size // 2          # old nms_size was a full window width

    img_array = np.array(pil_image.convert("RGB"))
    gray = _to_grayscale(img_array)

    # threshold_ratio is resolved after gradients so we have a response max
    _use_ratio = threshold_ratio is not None

    # ── shared pre-processing ───────────────────────────────────────────────
    t0 = time.perf_counter()
    Ix, Iy = _sobel_gradients(gray)
    Ixx, Iyy, Ixy = _build_structure_matrix(Ix, Iy, sigma)
    t_preprocess = time.perf_counter() - t0

    result = {"total_time": 0.0}

    # ── Harris ──────────────────────────────────────────────────────────────
    if method in ("harris", "both"):
        # Time the full Harris-specific pipeline independently.
        # Preprocessing (Sobel + structure matrix) is shared work charged to
        # both methods equally via t_preprocess.
        t_start = time.perf_counter()
        R_harris = _harris_response_map(Ixx, Iyy, Ixy, k)   # no sqrt — fast
        effective_thresh = threshold_ratio * R_harris.max() if _use_ratio else threshold
        keypoints_harris = _non_max_suppression(R_harris, effective_thresh, nms_radius)
        t_harris = t_preprocess + (time.perf_counter() - t_start)

        points_harris = [(kp[0], kp[1]) for kp in keypoints_harris]
        result["harris_time"]   = round(t_harris, 4)
        result["harris_count"]  = len(points_harris)
        result["harris_result"] = _overlay_to_base64(img_array, points_harris, color=(255, 0, 0))

    # ── λ- ──────────────────────────────────────────────────────────────────
    if method in ("lambda_minus", "both"):
        # Timed independently — sqrt() per pixel makes this inherently slower
        # than Harris even though they share the same preprocessing cost.
        t_start = time.perf_counter()
        R_lambda = _lambda_minus_response_map(Ixx, Iyy, Ixy)  # has sqrt — slower
        lambda_ratio = (threshold_ratio * 10.0) if _use_ratio else None
        effective_thresh = lambda_ratio * R_lambda.max() if lambda_ratio is not None else threshold
        keypoints_lambda = _non_max_suppression(R_lambda, effective_thresh, nms_radius)
        t_lambda = t_preprocess + (time.perf_counter() - t_start)

        points_lambda = [(kp[0], kp[1]) for kp in keypoints_lambda]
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

    r, g, b = color
    radius = 4
    for row, col in points:
        for d in range(-radius, radius + 1):
            c = col + d
            if 0 <= c < overlay.shape[1]:
                overlay[row, c] = [r, g, b]
            rr = row + d
            if 0 <= rr < overlay.shape[0]:
                overlay[rr, col] = [r, g, b]

    pil_out = Image.fromarray(overlay.astype(np.uint8))
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")