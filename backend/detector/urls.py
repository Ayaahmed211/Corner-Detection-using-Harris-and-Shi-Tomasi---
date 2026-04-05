from django.urls import path
from . import views

urlpatterns = [
    path('detect/', views.detect_view, name='detect'),
    path('health/', views.health_view, name='health'),
]