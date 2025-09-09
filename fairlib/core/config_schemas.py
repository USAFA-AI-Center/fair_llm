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
    openai_api_key: Optional[str] = None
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
    
    web_search_cache_ttl: Optional[int] = 3600
    web_search_cache_max_size: Optional[int] = 1000
    web_search_max_results: Optional[int] = 10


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
    
    max_input_length: int = 10000
    """Maximum allowed input length for security purposes."""
    
    # placeholder for future sandboxing configuration
    # sandbox_type: str = "none" 


class SearchEngineSettings(BaseModel):
    """Schema for web search engine configuration."""
    google_cse_search_api: Optional[str] = None
    """Google Custom Search Engine API key."""
    
    google_cse_search_engine_id: Optional[str] = None
    """Google Custom Search Engine ID."""
    
    web_search_cache_ttl: int = 3600
    """Cache TTL for web search results in seconds."""
    
    web_search_cache_max_size: int = 1000
    """Maximum number of cached search results."""
    
    web_search_max_results: int = 10
    """Maximum number of search results to return."""


class RAGSystemSettings(BaseModel):
    """Schema for RAG (Retrieval-Augmented Generation) system configuration."""
    
    class PathsSettings(BaseModel):
        files_directory: str = "./docs"
        vector_store_dir: str = "./out/faiss_store"
    
    class DocumentProcessingSettings(BaseModel):
        supported_extensions: List[str] = [".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx", ".md"]
        max_chunk_chars: int = 1500
        enable_ocr: bool = True
        ocr_dpi: int = 200
    
    class EmbeddingsSettings(BaseModel):
        embedding_model: str = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        batch_size: int = 64
    
    class RetrievalSettings(BaseModel):
        default_top_k: int = 15
        pool_multiplier: int = 3
        max_initial_retrieval_docs: int = 75
        rerank_enabled: bool = True
    
    class VectorStoreSettings(BaseModel):
        backend: str = "faiss"
        use_gpu: bool = False
        index_type: str = "FLAT"
    
    paths: PathsSettings = Field(default_factory=PathsSettings)
    document_processing: DocumentProcessingSettings = Field(default_factory=DocumentProcessingSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)


class CacheSettings(BaseModel):
    """Schema for cache configuration."""
    query_cache_enabled: bool = True
    max_cache_size: int = 1000
    cache_ttl: int = 3600
    redis_url: Optional[str] = None


class LLMSettings(BaseModel):
    """Schema for LLM configuration."""
    max_retries: int = 3
    timeout: int = 120
    streaming_enabled: bool = True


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
    
    search_engine: SearchEngineSettings = Field(default_factory=SearchEngineSettings)
    """Web search engine configuration."""
    
    rag_system: RAGSystemSettings = Field(default_factory=RAGSystemSettings)
    """RAG system configuration."""
    
    cache: CacheSettings = Field(default_factory=CacheSettings)
    """Cache configuration."""
    
    llm: LLMSettings = Field(default_factory=LLMSettings)
    """LLM configuration."""
