from __future__ import annotations

from ..types import Provider
from .ollama import create_ollama
from .openrouter import create_openrouter

PROVIDERS = ("ollama", "openrouter")


def get_provider(name: str, api_key: str | None = None, base_url: str | None = None) -> Provider:
    if name == "ollama":
        return create_ollama(base_url)
    if name == "openrouter":
        if not api_key:
            raise ValueError("openrouter needs an API key")
        return create_openrouter(api_key)
    raise ValueError(f"unknown provider '{name}', available: {', '.join(PROVIDERS)}")
