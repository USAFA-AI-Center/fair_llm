# fairlib.core.config_schemas.py

from pydantic import BaseModel, Field
from typing import Optional, Dict, List

"""
This module defines the canonical Pydantic schemas for the application's configuration.

By using these models, we ensure that the settings loaded from `settings.yml` are
always validated, type-safe, and have a predictable structure. This prevents
runtime errors caused by missing or malformed configuration and provides a clear,
documented reference for all available settings.
"""

class APIKeys(BaseModel):
    """
    Schema for storing API keys for various third-party services.
    
    Fields are marked as Optional, allowing the application to function even
    if some keys are not provided (e.g., if only using local models).
    """
    openai_api_key: Optional[str] = "None"
    """The API key for OpenAI services (e.g., 'sk-...')"""
    
    anthropic_api_key: Optional[str] = None
    """The API key for Anthropic services."""


class SearchEngineSettings(BaseModel):
    """
    Schema for storing search engine related data.
    """
    google_cse_search_api: Optional[str] = None
    """The API key for Google CSE Web searches."""

    google_cse_search_engine_id: Optional[str] = None
    """ID of Google CSE search engine."""

    web_search_cache_ttl: Optional[int]
    web_search_cache_max_size: Optional[int]
    web_search_max_results: Optional[int]

class ModelSettings(BaseModel):
    """
    Schema for defining the settings of a single language model.
    
    This allows the application to configure multiple models and refer to them
    by a key in the main settings file.
    """
    provider: str
    """The name of the provider, e.g., 'openai', 'anthropic', 'local_ollama'."""
    
    model_name: str
    """The specific name of the model, e.g., 'gpt-4-turbo', 'claude-3-opus-20240229'."""
    
    temperature: float = 0.7
    """The sampling temperature for the model's output (0.0 to 1.0). Defaults to 0.7."""


class SecuritySettings(BaseModel):
    """
    Schema for configuring the framework's security features.
    """
    enable_input_validation: bool = True
    """If True, the input validator will scan user prompts for malicious patterns."""
    
    # placeholder for future sandboxing configuration
    # sandbox_type: str = "none" 


class AppSettings(BaseModel):
    """
    The main configuration schema for the entire FAIR-LLM application.
    
    This model aggregates all other configuration schemas and serves as the top-level
    object for application settings.
    """
    api_keys: APIKeys
    """A nested object containing all third-party API keys."""
    
    models: Dict[str, ModelSettings]
    """
    A dictionary mapping a custom alias (e.g., 'default_gpt', 'fast_claude')
    to its specific model settings.
    """
    
    default_model: str
    """
    The key (from the 'models' dictionary) of the model to be used by default
    across the application.
    """

    security: SecuritySettings = Field(default_factory=SecuritySettings)
    """
    A nested object for security settings. `default_factory` ensures that if this
    section is missing from the YAML file, a default `SecuritySettings` object
    is created.
    """

    search_engine: SearchEngineSettings
