"""Strict configuration loading without runtime ML dependencies."""

from .models import AppConfig, load_config

__all__ = ["AppConfig", "load_config"]
