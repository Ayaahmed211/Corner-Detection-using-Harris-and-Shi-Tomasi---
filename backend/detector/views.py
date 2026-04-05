import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from PIL import Image

from .harris import detect_corners


@csrf_exempt
@require_http_methods(["POST"])
def detect_view(request):
    """
    POST /api/detect/
    Accepts multipart/form-data with:
        image   — image file (PNG / JPEG / BMP / TIFF)
        method  — "harris" | "lambda_minus" | "both"  (default: "both")
        k       — Harris k constant                    (default: 0.05)
        sigma   — Gaussian sigma                       (default: 1.0)
        threshold_ratio — fraction of max response     (default: 0.01)
        nms_size        — NMS window size              (default: 7)

    Returns JSON with base64-encoded result images and timing stats.
    """
    if 'image' not in request.FILES:
        return JsonResponse({"error": "No image file provided."}, status=400)

    image_file = request.FILES['image']

    # Parse parameters safely
    method          = request.POST.get("method", "both")
    k               = float(request.POST.get("k", 0.05))
    sigma           = float(request.POST.get("sigma", 1.0))
    threshold_ratio = float(request.POST.get("threshold_ratio", 0.01))
    nms_size        = int(request.POST.get("nms_size", 7))

    if method not in ("harris", "lambda_minus", "both"):
        return JsonResponse({"error": "method must be 'harris', 'lambda_minus', or 'both'."}, status=400)

    try:
        pil_image = Image.open(image_file)
        pil_image.load()  # ensure it's fully read before processing
    except Exception as e:
        return JsonResponse({"error": f"Cannot open image: {str(e)}"}, status=400)

    try:
        result = detect_corners(
            pil_image=pil_image,
            method=method,
            k=k,
            sigma=sigma,
            threshold_ratio=threshold_ratio,
            nms_size=nms_size,
        )
    except Exception as e:
        return JsonResponse({"error": f"Detection failed: {str(e)}"}, status=500)

    return JsonResponse(result)


@require_http_methods(["GET"])
def health_view(request):
    return JsonResponse({"status": "ok", "message": "Harris Detector API is running."})