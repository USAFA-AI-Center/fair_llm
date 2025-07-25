"""
Enhanced Pipeline Registry
All pipeline definitions live here, main_pipeline discovers them automatically
"""

import logging
from typing import Dict, List, Optional, Any, NamedTuple
from dataclasses import dataclass

from ..config.pipeline_config import PipelineConfig
from .base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


@dataclass
class PipelineDefinition:
    """Complete pipeline definition with all metadata"""
    type_id: str
    display_name: str
    description: str
    model_variants: List[Dict[str, Any]]
    capabilities: List[str]
    factory_func: Optional[callable] = None


class PipelineRegistry:    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self._pipeline_definitions: Dict[str, PipelineDefinition] = {}
        self._pipeline_instances: Dict[str, BasePipeline] = {}
        
        # Auto-register all available pipelines
        self._register_all_available_pipelines()
        
        logger.info(f"Pipeline registry initialized with {len(self._pipeline_definitions)} pipeline types")
    
    def _register_all_available_pipelines(self):
        """
        Register all available pipeline types
        THIS IS THE ONLY PLACE YOU NEED TO ADD NEW PIPELINES!
        """
        
        # Test Pipeline
        self.register_pipeline_definition(PipelineDefinition(
            type_id="hello_test",
            display_name="Hello Test Pipeline",
            description="Simple test pipeline for validation and testing",
            model_variants=[
                {
                    "id": "hello-test-default",
                    "name": "Hello Test Pipeline",
                    "model_type": "default"
                }
            ],
            capabilities=["chat", "test", "echo"]
        ))
        
        # Multi-Agent Data Pipeline
        self.register_pipeline_definition(PipelineDefinition(
            type_id="multiagent_data",
            display_name="Multi-Agent Data Team",
            description="Advanced data analysis using specialized AI agents for research, extraction, and visualization",
            model_variants=[
                {
                    "id": "multiagent-data-hf",
                    "name": "Multi-Agent Data Team (HuggingFace)",
                    "model_type": "hf",
                    "description": "Uses local HuggingFace models for data analysis"
                },
                {
                    "id": "multiagent-data-openai", 
                    "name": "Multi-Agent Data Team (OpenAI)",
                    "model_type": "openai",
                    "description": "Uses OpenAI models for enhanced data analysis"
                }
            ],
            capabilities=["research", "data_extraction", "visualization", "web_search", "analysis"]
        ))
        
        # Library Assistant Pipeline
        self.register_pipeline_definition(PipelineDefinition(
            type_id="library_assistant",
            display_name="FAIR Library Assistant",
            description="AI-powered assistant for FAIR library with RAG document search, file processing, and data visualization",
            model_variants=[
                {
                    "id": "fair-library-assistant-rag",
                    "name": "FAIR Library Assistant (RAG-Enhanced)",
                    "model_type": "rag",
                    "description": "Full-featured library assistant with document retrieval and analysis"
                },
                {
                    "id": "fair-library-assistant-fast",
                    "name": "FAIR Library Assistant (Fast Mode)",
                    "model_type": "fast",
                    "description": "Quick responses without deep document search"
                }
            ],
            capabilities=[
                "document_search",
                "semantic_search",
                "file_upload_processing",
                "pdf_analysis",
                "ocr_extraction",
                "excel_processing",
                "powerpoint_analysis",
                "data_visualization",
                "graph_generation",
                "citation_management",
                "research_assistance",
                "summary_generation",
                "comparative_analysis"
            ]
        ))
        
        logger.info("All pipeline definitions registered successfully")
    
    def register_pipeline_definition(self, definition: PipelineDefinition):
        """Register a complete pipeline definition"""
        self._pipeline_definitions[definition.type_id] = definition
        logger.info(f"Registered pipeline: {definition.type_id} with {len(definition.model_variants)} variant(s)")
    
    def get_all_models_for_openwebui(self) -> List[Dict[str, Any]]:
        """
        Generate all OpenWebUI models from registered pipeline definitions
        This is called by main_pipeline.py to discover available models
        """
        models = []
        
        for definition in self._pipeline_definitions.values():
            for variant in definition.model_variants:
                model = {
                    "id": variant["id"],
                    "name": variant["name"],
                    "meta": {
                        "description": variant.get("description", definition.description),
                        "capabilities": definition.capabilities,
                        "pipeline_type": definition.type_id,
                        "model_type": variant.get("model_type", "default")
                    }
                }
                models.append(model)
        
        logger.info(f"Generated {len(models)} models for OpenWebUI discovery")
        return models
    
    def get_pipeline_type_from_model_id(self, model_id: str) -> Optional[str]:
        """
        Extract pipeline type from model ID using registered definitions
        No hardcoded routing logic needed!
        """
        # First try exact match on registered model IDs
        for type_id, definition in self._pipeline_definitions.items():
            for variant in definition.model_variants:
                if variant["id"] == model_id:
                    logger.info(f"Exact match: {model_id} → {type_id}")
                    return type_id
        
        # Fallback pattern matching for backwards compatibility
        for type_id, definition in self._pipeline_definitions.items():
            # Check if any part of the type_id appears in model_id
            type_patterns = [
                type_id,
                type_id.replace("_", "-"),
                type_id.replace("_", "")
            ]
            
            for pattern in type_patterns:
                if pattern in model_id:
                    logger.info(f"Pattern match: {model_id} → {type_id} (pattern: {pattern})")
                    return type_id
        
        logger.warning(f"Could not determine pipeline type for model_id: {model_id}")
        return None
    
    def get_model_variant_info(self, model_id: str) -> Dict[str, Any]:
        """Get model variant information from model ID"""
        for definition in self._pipeline_definitions.items():
            for variant in definition[1].model_variants:
                if variant["id"] == model_id:
                    return variant
        return {"model_type": "default"}
    
    def get_pipeline_definition(self, type_id: str) -> Optional[PipelineDefinition]:
        """Get pipeline definition by type ID"""
        return self._pipeline_definitions.get(type_id)
    
    def get_all_pipeline_types(self) -> List[str]:
        """Get list of all registered pipeline types"""
        return list(self._pipeline_definitions.keys())
    
    def get_pipeline_info(self, type_id: str) -> Dict[str, Any]:
        """Get detailed information about a pipeline type"""
        definition = self._pipeline_definitions.get(type_id)
        if not definition:
            return {"error": f"Pipeline type '{type_id}' not found"}
        
        return {
            "type_id": definition.type_id,
            "display_name": definition.display_name,
            "description": definition.description,
            "capabilities": definition.capabilities,
            "model_variants": definition.model_variants,
            "available": type_id in self._pipeline_instances
        }
    
    def get_pipeline(self, type_id: str) -> Optional[BasePipeline]:
        """Get or create pipeline instance"""
        if type_id not in self._pipeline_instances:
            self._pipeline_instances[type_id] = self._create_pipeline(type_id)
        
        return self._pipeline_instances[type_id]
    
    def _create_pipeline(self, type_id: str) -> Optional[BasePipeline]:
        """
        Factory method to create pipeline instances
        ADD NEW PIPELINE FACTORY CASES HERE
        """
        if type_id not in self._pipeline_definitions:
            logger.error(f"Unknown pipeline type: {type_id}")
            return None
        
        try:
            logger.info(f"Creating pipeline instance for type: {type_id}")
            
            # Factory cases for each pipeline type
            if type_id == "hello_test":
                from .hello_pipeline import HelloPipeline
                return HelloPipeline(self.config)
            
            elif type_id == "multiagent_data":
                try:
                    from .multiagent_pipeline import MultiAgentPipeline
                    return MultiAgentPipeline(self.config)
                except ImportError:
                    logger.warning(f"MultiAgentPipeline not implemented yet, falling back to HelloPipeline")
                    from .hello_pipeline import HelloPipeline
                    return HelloPipeline(self.config)
                
            elif type_id == "library_assistant":
                from .library_assistant_pipeline import LibraryAssistantPipeline
                return LibraryAssistantPipeline(self.config)
            
            else:
                logger.error(f"No factory implementation for pipeline type: {type_id}")
                return None
                
        except Exception as e:
            logger.error(f"Error creating pipeline {type_id}: {e}")
            return None
    
    async def startup_all_pipelines(self):
        """Initialize all pipeline instances"""
        logger.info("Starting up all pipeline instances...")
        
        for pipeline in self._pipeline_instances.values():
            try:
                await pipeline.startup()
            except Exception as e:
                logger.error(f"Error starting pipeline: {e}")
        
        logger.info("Pipeline startup complete")
    
    async def shutdown_all_pipelines(self):
        """Shutdown all pipeline instances"""
        logger.info("Shutting down all pipeline instances...")
        
        for pipeline in self._pipeline_instances.values():
            try:
                await pipeline.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down pipeline: {e}")
        
        self._pipeline_instances.clear()
        logger.info("Pipeline shutdown complete")
    
    async def update_configuration(self, new_config: PipelineConfig):
        """Update configuration for all pipelines"""
        logger.info("Updating configuration for all pipelines...")
        
        self.config = new_config
        
        for pipeline in self._pipeline_instances.values():
            try:
                await pipeline.update_configuration(new_config)
            except Exception as e:
                logger.error(f"Error updating pipeline configuration: {e}")
        
        logger.info("Configuration update complete")