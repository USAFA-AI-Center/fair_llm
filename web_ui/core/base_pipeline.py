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