
import numpy as np
from scipy.ndimage import convolve
import time
from PIL import Image, ImageDraw
import io
import base64
import random

# ──────────────────────────────────────────────
#  1. Gradients
# ──────────────────────────────────────────────

def _compute_gradients(image: np.ndarray):
    """Compute pixel-wise gradients magnitude and orientation."""
    Kx = np.array([[-1, 0, 1]])
    Ky = Kx.T
    
    Ix = convolve(image, Kx, mode='reflect')
    Iy = convolve(image, Ky, mode='reflect')
    
    magnitude = np.hypot(Ix, Iy)
    orientation = np.rad2deg(np.arctan2(Iy, Ix)) % 360  
    
    return magnitude, orientation

# ──────────────────────────────────────────────
#  2. The SIFT Descriptor
# ──────────────────────────────────────────────

def compute_sift_descriptors_for_points(gray_image: np.ndarray, keypoints: list):
    """
    Takes a grayscale image and a list of (row, col) keypoints from Harris/Lambda.
    Returns:
        - valid_keypoints: list of (row, col) that weren't too close to the edge.
        - descriptors: list of 128-D numpy arrays (the SIFT features).
        - compute_time: time taken in seconds.
    """
    t_start = time.perf_counter()
    
    mag, ori = _compute_gradients(gray_image)
    descriptors = []
    valid_keypoints = [] 
    
    window_width = 16
    half_window = window_width // 2
    
    # Gaussian weighting for the 16x16 window
    weighting_sigma = window_width / 2.0
    ax = np.arange(-half_window, half_window)
    xx, yy = np.meshgrid(ax, ax)
    gaussian_weights = np.exp(-(xx**2 + yy**2) / (2.0 * weighting_sigma**2))
    
    for (r, c) in keypoints:
        # 1. Check bounds (skip points too close to the image edge)
        if r - half_window < 0 or r + half_window >= gray_image.shape[0] or \
           c - half_window < 0 or c + half_window >= gray_image.shape[1]:
            continue
            
        # 2. Extract 16x16 window and apply weights
        window_mag = mag[r - half_window : r + half_window, c - half_window : c + half_window] 
        window_ori = ori[r - half_window : r + half_window, c - half_window : c + half_window]
        window_mag = window_mag * gaussian_weights
        
        # 3. Find Dominant Orientation (36-bin histogram)
        hist = np.zeros(36)
        for i in range(window_width):
            for j in range(window_width):
                bin_idx = int(window_ori[i, j] / 10) % 36
                hist[bin_idx] += window_mag[i, j]
                
        # Parabolic interpolation for accurate angle
        peak_bin = np.argmax(hist)
        left_bin = hist[(peak_bin - 1) % 36]
        center_val = hist[peak_bin]
        right_bin = hist[(peak_bin + 1) % 36]
        
        denominator = 2.0 * (left_bin - 2 * center_val + right_bin)
        offset = 0 if abs(denominator) < 1e-6 else (left_bin - right_bin) / denominator
            
        exact_bin = (peak_bin + offset) % 36
        dominant_angle_deg = exact_bin * 10.0
        
        # 4. Generate 128-D Descriptor (4x4 grid of 8-bin histograms)
        descriptor = []
        for i in range(4):
            for j in range(4):
                sub_mag = window_mag[i*4 : (i+1)*4, j*4 : (j+1)*4]
                sub_ori = window_ori[i*4 : (i+1)*4, j*4 : (j+1)*4]
                
                # Make rotation-invariant by subtracting dominant angle
                sub_ori_rot = (sub_ori - dominant_angle_deg) % 360
                
                sub_hist, _ = np.histogram(sub_ori_rot, bins=8, range=(0, 360), weights=sub_mag)
                descriptor.extend(sub_hist)
                
        # 5. Normalize (Illumination invariance)
        descriptor = np.array(descriptor)
        norm = np.linalg.norm(descriptor)
        if norm > 0: 
            descriptor = descriptor / norm
            
        # Clip at 0.2 and re-normalize (Standard Lowe thresholding)
        descriptor = np.clip(descriptor, 0, 0.2)
        descriptor = descriptor / (np.linalg.norm(descriptor) + 1e-6)
        
        descriptors.append(descriptor)
        valid_keypoints.append((r, c))
        
    t_desc = time.perf_counter() - t_start
    return valid_keypoints, descriptors, round(t_desc, 4)

# ──────────────────────────────────────────────
#  3. Visualization Helper
# ──────────────────────────────────────────────

def draw_sift_keypoints_to_base64(img_array: np.ndarray, keypoints: list) -> str:
    """Draw OpenCV-style colored rings for the keypoints."""
    pil_out = Image.fromarray(img_array.astype(np.uint8))
    draw = ImageDraw.Draw(pil_out)
    
    fixed_radius = 4  # Fixed radius because Harris points don't calculate scale
    
    for r, c in keypoints:
        # Generate a distinct random color for each keypoint
        color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        
        left_up = (c - fixed_radius, r - fixed_radius)
        right_down = (c + fixed_radius, r + fixed_radius)
        
        # Draw only the circle outline to match OpenCV
        draw.ellipse([left_up, right_down], outline=color, width=1)

    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")