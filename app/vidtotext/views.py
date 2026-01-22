from django.shortcuts import render
from django.http import HttpResponse


def index(request):
    """Homepage view."""
    return HttpResponse("Django Docker Template - Application is running!")
