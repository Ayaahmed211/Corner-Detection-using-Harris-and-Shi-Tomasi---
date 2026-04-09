

# import numpy as np
# from scipy.ndimage import gaussian_filter, convolve
# from PIL import Image, ImageDraw
# import io
# import base64
# import time
# import random

# # ──────────────────────────────────────────────
# #  1. Utilities & Gradients
# # ──────────────────────────────────────────────

# def _to_grayscale(img_array: np.ndarray) -> np.ndarray:
#     """Convert an H×W×C image to float64 grayscale in [0, 1]."""
#     if img_array.ndim == 2:
#         return img_array.astype(np.float64) / 255.0
#     r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
#     return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float64) / 255.0

# def _compute_gradients(image: np.ndarray):
#     Kx = np.array([[-1, 0, 1]])
#     Ky = Kx.T
#     Ix = convolve(image, Kx, mode='reflect')
#     Iy = convolve(image, Ky, mode='reflect')
#     magnitude = np.hypot(Ix, Iy)
#     orientation = np.rad2deg(np.arctan2(Iy, Ix)) % 360  
#     return magnitude, orientation

# # ──────────────────────────────────────────────
# #  2. Scale Space & Pyramids (INCREMENTAL BLURRING)
# # ──────────────────────────────────────────────

# def generate_gaussian_pyramid(image: np.ndarray, num_octaves: int, scales_per_octave: int, sigma: float):
#     """
#     Generate Gaussian blurred images using exact incremental blurring to match OpenCV.
#     """
#     k = 2 ** (1.0 / scales_per_octave)
#     gaussian_pyramid = []
    
#     # Assume the original image has an inherent blur of 0.5. 
#     # Blur it to reach the starting sigma (usually 1.6)
#     initial_sigma = np.sqrt(sigma**2 - 0.5**2)
#     base_image = gaussian_filter(image, initial_sigma)
    
#     for oct_idx in range(num_octaves):
#         octave_images = [base_image]
        
#         for s in range(1, scales_per_octave + 3):
#             # Calculate the incremental sigma needed to go from scale (s-1) to scale (s)
#             prev_sigma = sigma * (k ** (s - 1))
#             curr_sigma = sigma * (k ** s)
#             incremental_sigma = np.sqrt(curr_sigma**2 - prev_sigma**2)
            
#             # Blur the PREVIOUS image in the octave, not the base image
#             blurred = gaussian_filter(octave_images[-1], incremental_sigma)
#             octave_images.append(blurred)
            
#         gaussian_pyramid.append(octave_images)
        
#         # The base image for the next octave is the one with 2*sigma blur (index scales_per_octave)
#         base_image = octave_images[scales_per_octave][::2, ::2] 
        
#     return gaussian_pyramid

# def generate_dog_pyramid(gaussian_pyramid: list):
#     dog_pyramid = []
#     for octave_images in gaussian_pyramid:
#         dog_images = []
#         for i in range(len(octave_images) - 1):
#             dog_images.append(octave_images[i+1] - octave_images[i])
#         dog_pyramid.append(dog_images)
#     return dog_pyramid

# # ──────────────────────────────────────────────
# #  3. Keypoint Detection (Strict Extrema)
# # ──────────────────────────────────────────────

# def is_local_extremum(dog_images, layer, row, col):
#     """Strictly check if pixel is absolute max or min in 3x3x3 neighborhood."""
#     val = dog_images[layer][row, col]
    
#     patch = np.stack([
#         dog_images[layer - 1][row-1:row+2, col-1:col+2],
#         dog_images[layer][row-1:row+2, col-1:col+2],
#         dog_images[layer + 1][row-1:row+2, col-1:col+2]
#     ])
    
#     # Must be strictly greater/less than all other 26 neighbors
#     is_max = val > 0 and np.all(val >= patch) and np.sum(patch == val) == 1
#     is_min = val < 0 and np.all(val <= patch) and np.sum(patch == val) == 1
    
#     return is_max or is_min

# def filter_edge_response(dog_image, row, col, edge_thresh=10.0):
#     Dxx = dog_image[row, col+1] + dog_image[row, col-1] - 2 * dog_image[row, col]
#     Dyy = dog_image[row+1, col] + dog_image[row-1, col] - 2 * dog_image[row, col]
#     Dxy = (dog_image[row+1, col+1] - dog_image[row+1, col-1] - 
#            dog_image[row-1, col+1] + dog_image[row-1, col-1]) / 4.0
           
#     trace = Dxx + Dyy
#     det = (Dxx * Dyy) - (Dxy ** 2)
    
#     if det <= 0:
#         return False
        
#     response = (trace ** 2) / det
#     threshold_ratio = ((edge_thresh + 1) ** 2) / edge_thresh
#     return response < threshold_ratio

# def find_keypoints(dog_pyramid, contrast_thresh, scales_per_octave):
#     keypoints = []
    
#     # OpenCV internally scales the contrast threshold based on the number of layers
#     # This prevents the algorithm from being too strict and missing keypoints.
#     actual_thresh = contrast_thresh / scales_per_octave
    
#     for octave_idx, dog_images in enumerate(dog_pyramid):
#         for layer in range(1, len(dog_images) - 1):
#             for row in range(1, dog_images[layer].shape[0] - 1):
#                 for col in range(1, dog_images[layer].shape[1] - 1):
                    
#                     if abs(dog_images[layer][row, col]) < actual_thresh:
#                         continue
                        
#                     if not is_local_extremum(dog_images, layer, row, col):
#                         continue
                        
#                     if filter_edge_response(dog_images[layer], row, col):
#                         scale_factor = 2 ** octave_idx
#                         keypoints.append((row * scale_factor, col * scale_factor, octave_idx, layer))
                        
#     return keypoints

# # ──────────────────────────────────────────────
# #  4. Descriptors
# # ──────────────────────────────────────────────

# def compute_descriptors(image: np.ndarray, keypoints: list, scales_per_octave: int, base_sigma: float):
#     mag, ori = _compute_gradients(image)
#     descriptors = []
#     rich_keypoints = [] 
    
#     window_width = 16
#     half_window = window_width // 2
#     k = 2 ** (1.0 / scales_per_octave)
    
#     weighting_sigma = window_width / 2.0
#     ax = np.arange(-half_window, half_window)
#     xx, yy = np.meshgrid(ax, ax)
#     gaussian_weights = np.exp(-(xx**2 + yy**2) / (2.0 * weighting_sigma**2))
    
#     for (r, c, oct_idx, layer) in keypoints:
#         if r - half_window < 0 or r + half_window >= image.shape[0] or \
#            c - half_window < 0 or c + half_window >= image.shape[1]:
#             continue
            
#         actual_scale = base_sigma * (2 ** oct_idx) * (k ** layer)
        
#         # OpenCV standard visualization radius multiplier
#         visual_radius = actual_scale * 1.5 
        
#         window_mag = mag[r - half_window : r + half_window, c - half_window : c + half_window]
#         window_ori = ori[r - half_window : r + half_window, c - half_window : c + half_window]
#         window_mag = window_mag * gaussian_weights
        
#         hist = np.zeros(36)
#         for i in range(window_width):
#             for j in range(window_width):
#                 bin_idx = int(window_ori[i, j] / 10) % 36
#                 hist[bin_idx] += window_mag[i, j]
                
#         peak_bin = np.argmax(hist)
#         left_bin = hist[(peak_bin - 1) % 36]
#         center_val = hist[peak_bin]
#         right_bin = hist[(peak_bin + 1) % 36]
        
#         denominator = 2.0 * (left_bin - 2 * center_val + right_bin)
#         offset = 0 if abs(denominator) < 1e-6 else (left_bin - right_bin) / denominator
            
#         exact_bin = (peak_bin + offset) % 36
#         dominant_angle_deg = exact_bin * 10.0
        
#         descriptor = []
#         for i in range(4):
#             for j in range(4):
#                 sub_mag = window_mag[i*4 : (i+1)*4, j*4 : (j+1)*4]
#                 sub_ori = window_ori[i*4 : (i+1)*4, j*4 : (j+1)*4]
#                 sub_ori_rot = (sub_ori - dominant_angle_deg) % 360
#                 sub_hist, _ = np.histogram(sub_ori_rot, bins=8, range=(0, 360), weights=sub_mag)
#                 descriptor.extend(sub_hist)
                
#         descriptor = np.array(descriptor)
#         norm = np.linalg.norm(descriptor)
#         if norm > 0: descriptor = descriptor / norm
            
#         descriptor = np.clip(descriptor, 0, 0.2)
#         descriptor = descriptor / (np.linalg.norm(descriptor) + 1e-6)
        
#         descriptors.append(descriptor)
#         rich_keypoints.append((r, c, visual_radius))
        
#     return rich_keypoints, descriptors

# # ──────────────────────────────────────────────
# #  5. Django View Wrapper & Visualization
# # ──────────────────────────────────────────────

# def _overlay_to_base64(img_array: np.ndarray, rich_keypoints: list) -> str:
#     """Draw simple colored rings matching OpenCV default behavior."""
#     pil_out = Image.fromarray(img_array.astype(np.uint8))
#     draw = ImageDraw.Draw(pil_out)
    
#     for r, c, radius in rich_keypoints:
#         color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
#         r_viz = max(1.5, radius) # Keep circles relatively small like OpenCV
        
#         left_up = (c - r_viz, r - r_viz)
#         right_down = (c + r_viz, r + r_viz)
        
#         # Draw only the circle outline (no fill, no orientation line)
#         draw.ellipse([left_up, right_down], outline=color, width=1)

#     buf = io.BytesIO()
#     pil_out.save(buf, format="PNG")
#     return base64.b64encode(buf.getvalue()).decode("utf-8")

# def detect_sift(
#     pil_image: Image.Image,
#     num_octaves: int = 3,
#     scales_per_octave: int = 3,
#     sigma: float = 1.6,
#     contrast_thresh: float = 0.04  # Default OpenCV value
# ) -> dict:
    
#     img_array = np.array(pil_image.convert("RGB"))
#     gray = _to_grayscale(img_array)
    
#     t0 = time.perf_counter()
    
#     gauss_pyr = generate_gaussian_pyramid(gray, num_octaves, scales_per_octave, sigma)
#     dog_pyr = generate_dog_pyramid(gauss_pyr)
    
#     # Passing scales_per_octave so threshold scales accurately
#     raw_keypoints = find_keypoints(dog_pyr, contrast_thresh, scales_per_octave)
    
#     rich_keypoints, descriptors = compute_descriptors(gray, raw_keypoints, scales_per_octave, sigma)
    
#     t_sift = time.perf_counter() - t0
    
#     return {
#         "sift_time": round(t_sift, 4),
#         "sift_count": len(rich_keypoints),
#         "sift_result": _overlay_to_base64(img_array, rich_keypoints), 
#         "total_time": round(t_sift, 4)
#     }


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