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
    
    # OpenAI API Configuration (for multi-agent pipeline)
    OPENAI_API_KEY: str = Field(default="", description="OpenAI API key")
    OPENAI_MODEL: str = Field(default="gpt-4", description="OpenAI model name")
    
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