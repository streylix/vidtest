from django import forms
from django.contrib.auth.forms import UserCreationForm, UserChangeForm
from .models import AppUser


class AppUserCreationForm(UserCreationForm):
    """Form for creating new users."""

    class Meta:
        model = AppUser
        fields = ("email",)


class AppUserChangeForm(UserChangeForm):
    """Form for updating users."""

    class Meta:
        model = AppUser
        fields = ("email",)
