
import numpy as np
import time
from PIL import Image, ImageDraw
import io
import base64

# ── 1. Import Harris Detectors ──
from .harris import (
    _to_grayscale,
    _sobel_gradients,
    _build_structure_matrix,
    _harris_response_map,
    _non_max_suppression
)

# ── 2. Import SIFT Descriptor ──
from .sift import compute_sift_descriptors_for_points


def match_features(images, filenames, method="both"):
    """
    Perform feature matching between multiple images using SSD and NCC.
    """
    if len(images) < 2:
        raise ValueError("At least 2 images required for matching")

    if method not in ["ssd", "ncc", "both"]:
        raise ValueError("Method must be 'ssd', 'ncc', or 'both'")

    keypoints_list = []
    descriptors_list = []

    for img in images:
        try:
            # Convert to float grayscale
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)

            if img.ndim == 3:
                gray = _to_grayscale(img)
            else:
                gray = img.astype(np.float64) / 255.0

            # ── 1. Find points using Harris ──
            Ix, Iy = _sobel_gradients(gray)
            Ixx, Iyy, Ixy = _build_structure_matrix(Ix, Iy, sigma=1.0)
            R_harris = _harris_response_map(Ixx, Iyy, Ixy, k=0.05)
            
            # Use a standard threshold to get a good number of points
            thresh = 0.01 * R_harris.max()
            harris_kps = _non_max_suppression(R_harris, thresh, radius=3)
            points = [(kp[0], kp[1]) for kp in harris_kps]

            # ── 2. Compute SIFT Descriptors for those points ──
            valid_keypoints, descriptors, _ = compute_sift_descriptors_for_points(gray, points)

            if descriptors is None or len(descriptors) == 0:
                raise ValueError("SIFT descriptor computation failed or found no features")

            descriptors_array = np.array(descriptors)

            keypoints_list.append(valid_keypoints)
            descriptors_list.append(descriptors_array)

        except Exception as e:
            raise ValueError(f"Feature detection failed: {str(e)}")

    # Perform matching between all pairs
    pairs = []

    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            img_a = images[i]
            img_b = images[j]
            kp_a = keypoints_list[i]
            kp_b = keypoints_list[j]
            des_a = descriptors_list[i]
            des_b = descriptors_list[j]

            if method in ["ssd", "both"]:
                result_ssd = _match_ssd(img_a, img_b, kp_a, kp_b, des_a, des_b, filenames[i], filenames[j])
                pairs.append(result_ssd)

            if method in ["ncc", "both"]:
                result_ncc = _match_ncc(img_a, img_b, kp_a, kp_b, des_a, des_b, filenames[i], filenames[j])
                pairs.append(result_ncc)

    return pairs


def _match_ssd(img_a, img_b, kp_a, kp_b, des_a, des_b, filename_a, filename_b):
    start_time = time.perf_counter()
    matches = _match_features_ssd(des_a, des_b)
    computation_time = (time.perf_counter() - start_time) * 1000
    result_img_base64 = _draw_matches_pil(img_a, img_b, kp_a, kp_b, matches)

    return {
        "image_a": filename_a,
        "image_b": filename_b,
        "method": "ssd",
        "good_matches": len(matches),
        "computation_time_ms": round(computation_time, 2),
        "result_image_base64": result_img_base64
    }


def _match_ncc(img_a, img_b, kp_a, kp_b, des_a, des_b, filename_a, filename_b):
    start_time = time.perf_counter()
    matches = _match_features_ncc(des_a, des_b)
    computation_time = (time.perf_counter() - start_time) * 1000
    result_img_base64 = _draw_matches_pil(img_a, img_b, kp_a, kp_b, matches)

    return {
        "image_a": filename_a,
        "image_b": filename_b,
        "method": "ncc",
        "good_matches": len(matches),
        "computation_time_ms": round(computation_time, 2),
        "result_image_base64": result_img_base64
    }


def _match_features_ssd(des1, des2, ratio_thresh=0.75):
    dist_matrix = np.sum((des1[:, np.newaxis] - des2[np.newaxis, :]) ** 2, axis=2)
    sorted_indices = np.argsort(dist_matrix, axis=1)
    best_matches = sorted_indices[:, 0]
    second_best_matches = sorted_indices[:, 1]

    best_distances = dist_matrix[np.arange(len(des1)), best_matches]
    second_best_distances = dist_matrix[np.arange(len(des1)), second_best_matches]

    ratio_mask = best_distances < ratio_thresh * second_best_distances

    matches = []
    for i, (best_idx, is_good) in enumerate(zip(best_matches, ratio_mask)):
        if is_good:
            matches.append((i, best_idx))

    return matches


def _match_features_ncc(des1, des2, ratio_thresh=0.75):
    des1_norm = des1 / (np.linalg.norm(des1, axis=1, keepdims=True) + 1e-8)
    des2_norm = des2 / (np.linalg.norm(des2, axis=1, keepdims=True) + 1e-8)
    
    similarity_matrix = np.dot(des1_norm, des2_norm.T)
    
    sorted_indices = np.argsort(similarity_matrix, axis=1)[:, ::-1]
    best_matches = sorted_indices[:, 0]
    second_best_matches = sorted_indices[:, 1]
    
    best_similarities = similarity_matrix[np.arange(len(des1)), best_matches]
    second_best_similarities = similarity_matrix[np.arange(len(des1)), second_best_matches]
    
    ratio_mask = (best_similarities - second_best_similarities) > (1 - ratio_thresh)
    
    matches = [(i, best_matches[i]) for i, is_good in enumerate(ratio_mask) if is_good]
    return matches


def _draw_matches_pil(img_a, img_b, kp_a, kp_b, matches):
    """Draw matches using PIL, accounting for (row, col) tuples."""
    if img_a.ndim == 2: img_a_rgb = np.stack([img_a, img_a, img_a], axis=2)
    else: img_a_rgb = img_a

    if img_b.ndim == 2: img_b_rgb = np.stack([img_b, img_b, img_b], axis=2)
    else: img_b_rgb = img_b

    h_a, w_a = img_a_rgb.shape[:2]
    h_b, w_b = img_b_rgb.shape[:2]

    combined_height = max(h_a, h_b)
    combined_width = w_a + w_b

    combined_img = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)
    combined_img[:h_a, :w_a] = img_a_rgb[:h_a, :w_a]
    combined_img[:h_b, w_a:w_a+w_b] = img_b_rgb[:h_b, :w_b]

    pil_img = Image.fromarray(combined_img)
    draw = ImageDraw.Draw(pil_img)

    fixed_radius = 3 # Fixed radius since Harris points don't have intrinsic scale

    # Draw left keypoints
    for kp in kp_a:
        row, col = kp  # Updated to expect just row, col
        color = (255, 0, 0)
        draw.ellipse([col - fixed_radius, row - fixed_radius, col + fixed_radius, row + fixed_radius], outline=color, width=1)

    # Draw right keypoints
    for kp in kp_b:
        row, col = kp
        col += w_a  # Offset for right image
        color = (0, 255, 0)
        draw.ellipse([col - fixed_radius, row - fixed_radius, col + fixed_radius, row + fixed_radius], outline=color, width=1)

    # Draw match lines
    for match in matches:
        idx1, idx2 = match
        row1, col1 = kp_a[idx1]
        row2, col2 = kp_b[idx2]

        x1, y1 = col1, row1
        x2, y2 = col2 + w_a, row2  

        color = (0, 255, 255)  
        draw.line([x1, y1, x2, y2], fill=color, width=1)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")