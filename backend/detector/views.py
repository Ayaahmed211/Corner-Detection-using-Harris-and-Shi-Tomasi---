
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from PIL import Image

from .harris import detect_corners
from .sift import detect_sift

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

@require_http_methods(["GET"])
def health_view(request):
    """Simple health check endpoint."""
    return JsonResponse({"status": "ok", "message": "Detector API is running."})