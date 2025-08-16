from django.shortcuts import render

# Create your views here.
import json
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from .ml_model import predict_price
from django.shortcuts import render

@csrf_exempt  # disable CSRF for API endpoint (safe if no session cookies)
def predict_price_view(request):
    if request.method == "POST":
        try:
            if request.content_type == "application/json":
                data = json.loads(request.body)
            else:
                data = request.POST.dict()

            price = predict_price(data)
            return JsonResponse({"predicted_price": round(price, 2)})
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)

    return JsonResponse({"error": "POST request required"}, status=400)

def predict_page(request):
    return render(request, "predictor/index.html")