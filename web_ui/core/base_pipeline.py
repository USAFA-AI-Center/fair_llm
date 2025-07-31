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
        if not self.allow_files:
            return body
        
        has_files = any(key in body and body.get(key) for key in ["files", "file", "uploads", "attachments"])
        
        if has_files:
            messages = body.get("messages", [])
            
            # Check if there's a user message
            has_user_message = False
            if messages and len(messages) > 0:
                last_message = messages[-1]
                user_content = last_message.get("content", "").strip()
                has_user_message = bool(user_content)
            
            if not has_user_message:
                # No user message - inject a placeholder
                if messages:
                    messages[-1]["content"] = "[File Upload]"
                else:
                    body["messages"] = [{
                        "role": "user", 
                        "content": "[File Upload]"
                    }]
                
                # Mark this as a file-only upload
                body["__file_only_upload__"] = True
        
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