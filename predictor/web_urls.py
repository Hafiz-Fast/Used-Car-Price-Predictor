from django.urls import path
from .views import predict_page

urlpatterns = [
    path("", predict_page, name="predict_page"),
]