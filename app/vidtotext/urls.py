from django.urls import path
from . import views

app_name = "vidtotext"

urlpatterns = [
    path("", views.index, name="index"),
]
