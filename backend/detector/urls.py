from django.urls import path
from . import views

urlpatterns = [
    path('detect/', views.detect_view, name='detect'),
    path('match/', views.match_view, name='match'),
    path('health/', views.health_view, name='health'),
]