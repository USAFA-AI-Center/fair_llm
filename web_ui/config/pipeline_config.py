"""
Configuration models and validation for OpenWebUI pipelines
"""
from pydantic import BaseModel, Field
from typing import List, Optional
import os


class PipelineConfig(BaseModel):
    """OpenWebUI pipeline configuration with validation"""
    
    # Pipeline metadata for OpenWebUI
    pipelines: List[str] = ["*"]
    priority: int = 0

    # File Upload Configuration
    file_upload_enabled: bool = Field(default=True, description="Enable file uploads")
    max_file_size_mb: int = Field(default=50, ge=1, le=500, description="Maximum file size in MB")
    allowed_file_extensions: List[str] = Field(
        default=[".pdf", ".txt", ".docx", ".xlsx", ".csv", ".json", ".md", ".pptx"],
        description="Allowed file extensions"
    )
    file_processing_timeout: int = Field(default=120, ge=30, description="File processing timeout in seconds")
    
    # Retry Configuration for pipeline operations
    MAX_RETRIES: int = Field(default=3, ge=0, le=10, description="Maximum retry attempts")
    RETRY_DELAY: float = Field(default=1.0, ge=0.1, description="Initial retry delay seconds")
    BACKOFF_MULTIPLIER: float = Field(default=2.0, ge=1.0, description="Retry backoff multiplier")
    
    # Timeout Configuration for pipeline operations
    AGENT_TIMEOUT: int = Field(default=120, ge=30, description="Agent operation timeout")
    WORKER_TIMEOUT: int = Field(default=60, ge=15, description="Worker task timeout")
    TOTAL_REQUEST_TIMEOUT: int = Field(default=300, ge=60, description="Total request timeout")
    
    # Monitoring and Logging
    ENABLE_DETAILED_LOGGING: bool = Field(default=True, description="Enable detailed logging")
    ENABLE_METRICS_COLLECTION: bool = Field(default=True, description="Enable metrics collection")
    METRICS_RETENTION_HOURS: int = Field(default=24, ge=1, description="Metrics retention hours")
    
    class Config:
        env_file = ".env.production"
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    @classmethod
    def load_from_env(cls, env_file: Optional[str] = None):
        """Load configuration from environment file"""
        if env_file and os.path.exists(env_file):
            return cls(_env_file=env_file)
        return cls()