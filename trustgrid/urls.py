from django.urls import path

from checker import views

urlpatterns = [path('', views.home), path('api/check', views.check)]
