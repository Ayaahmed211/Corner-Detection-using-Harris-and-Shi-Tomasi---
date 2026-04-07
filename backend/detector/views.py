
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from PIL import Image
import numpy as np

from .harris import detect_corners
from .sift import detect_sift
from .matching import match_features

@csrf_exempt
@require_http_methods(["POST"])
def detect_view(request):
    if 'image' not in request.FILES:
        return JsonResponse({"error": "No image file provided."}, status=400)

    image_file = request.FILES['image']
    method = request.POST.get("method", "both")

    try:
        pil_image = Image.open(image_file)
        pil_image.load()
    except Exception as e:
        return JsonResponse({"error": f"Cannot open image: {str(e)}"}, status=400)

    # ── ROUTE SIFT ──
    if method == "sift":
        try:
            # You can also parse custom SIFT parameters from request.POST here
            result = detect_sift(pil_image)
            return JsonResponse(result)
        except Exception as e:
            return JsonResponse({"error": f"SIFT failed: {str(e)}"}, status=500)

    # ── ROUTE HARRIS / LAMBDA ──
    # Existing parsing...
    k = float(request.POST.get("k", 0.05))
    sigma = float(request.POST.get("sigma", 1.0))
    threshold_ratio = float(request.POST.get("threshold_ratio", 0.01))
    nms_size = int(request.POST.get("nms_size", 7))

    try:
        result = detect_corners(
            pil_image=pil_image,
            method=method,
            k=k,
            sigma=sigma,
            threshold_ratio=threshold_ratio,
            nms_size=nms_size,
        )
        return JsonResponse(result)
    except Exception as e:
        return JsonResponse({"error": f"Detection failed: {str(e)}"}, status=500)
    
    # Add this to the very bottom of views.py

@csrf_exempt
@require_http_methods(["POST"])
def match_view(request):
    """Feature matching endpoint using SSD and NCC."""
    # Check for images
    if 'images' not in request.FILES:
        return JsonResponse({"error": "No image files provided. Use 'images' field for multiple files."}, status=400)
    
    image_files = request.FILES.getlist('images')
    if len(image_files) < 2:
        return JsonResponse({"error": "At least 2 images required for matching."}, status=400)
    
    method = request.POST.get("method", "both")
    if method not in ["ssd", "ncc", "both"]:
        return JsonResponse({"error": "Method must be 'ssd', 'ncc', or 'both'."}, status=400)
    
    # Load and convert images
    images = []
    filenames = []
    for img_file in image_files:
        try:
            pil_image = Image.open(img_file)
            pil_image.load()
            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            images.append(np.array(pil_image))
            filenames.append(img_file.name)
        except Exception as e:
            return JsonResponse({"error": f"Cannot process image {img_file.name}: {str(e)}"}, status=400)
    
    try:
        # Perform feature matching
        pairs = match_features(images, filenames, method)
        
        response = {
            "method": method,
            "pairs": pairs
        }
        
        return JsonResponse(response)
        
    except ValueError as e:
        return JsonResponse({"error": str(e)}, status=400)
    except Exception as e:
        return JsonResponse({"error": f"Matching failed: {str(e)}"}, status=500)

@require_http_methods(["GET"])
def health_view(request):
    """Simple health check endpoint."""
    return JsonResponse({"status": "ok", "message": "Detector API is running."})