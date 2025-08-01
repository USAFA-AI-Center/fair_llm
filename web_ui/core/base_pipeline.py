"""
Base Pipeline Abstract Class
All pipeline implementations inherit from this
"""

from abc import ABC, abstractmethod
from typing import Union, Generator, Iterator, List, Dict, Any

from web_ui.config.pipeline_config import PipelineConfig

class BasePipeline(ABC):
    """
    Abstract base class for all pipeline implementations
    
    This defines the interface that all pipelines must implement,
    ensuring consistency across different pipeline types.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.name = "Base Pipeline"
        self.description = "Abstract base pipeline"
        self.allow_files = True
    
    def inlet(self, body: dict, user: dict = None) -> dict:
        """
        Pre-process requests before process_request
        Ensures file uploads always trigger the pipeline
        """
        return body
    
    def outlet(self, body: dict, user: dict = None) -> dict:
        """
        Post-process responses after process_request
        Default implementation - can be overridden by subclasses
        """
        return body

    @abstractmethod
    async def startup(self):
        """Initialize the pipeline"""
        pass
    
    @abstractmethod
    async def shutdown(self):
        """Cleanup pipeline resources"""
        pass
    
    @abstractmethod
    def process_request(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """Process a user request and return response"""
        pass
    
    @abstractmethod
    async def update_configuration(self, new_config: PipelineConfig):
        """Update pipeline configuration"""
        pass
    
    def get_capabilities(self) -> List[str]:
        """Return list of pipeline capabilities"""
        return []
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return pipeline health information"""
        return {
            "status": "unknown",
            "name": self.name,
            "description": self.description
        }
    
    def supports_files(self) -> bool:
        """Check if pipeline supports file uploads"""
        return self.allow_files