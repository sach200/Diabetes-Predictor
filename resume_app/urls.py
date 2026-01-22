from django.urls import path
from . import views

urlpatterns = [
    path('', views.resume, name='resume'),
    path('contact/', views.contact, name='contact'),
    path('download/', views.download_resume, name='download_resume'),
    path('analytics/', views.analytics, name='analytics'),
]