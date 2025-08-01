"""
Main Pipeline Entry Point for OpenWebUI - Auto-discovering Factory
This file provides a generic Pipeline class that automatically discovers
all pipeline types from the registry.
"""

import sys
from pathlib import Path
from typing import List, Union, Generator, Iterator

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from web_ui.config.pipeline_config import PipelineConfig
    from web_ui.core.pipeline_registry import PipelineRegistry
    
    MODULES_AVAILABLE = True
    print("Pipeline modules loaded successfully")
    
except ImportError as e:
    print(f"Pipeline modules not available: {e}")
    import traceback
    traceback.print_exc()
    MODULES_AVAILABLE = False


class Pipeline:    
    def __init__(self):
        # Generic pipeline metadata (required by OpenWebUI)
        self.type = "manifold"
        self.id = "ai_pipeline_system"
        self.name = ""

        # Make sure allow files in checked in openWebUI model iterface
        self.allow_files = True
        self.file_handler = True

        # Try to run webUI with minial features. We handle those for now.
        self.enable_websearch = False
        self.enable_memory = False
        self.enable_tools = False
        self.enable_functions = False
        
        if not MODULES_AVAILABLE:
            # Fallback when modules aren't available
            self.pipelines = [{"id": "error", "name": "Modules not available"}]
            self.valves = None
            self._registry = None
            print("Pipeline system initialized in fallback mode")
            return
        
        try:
            # Load configuration
            self.valves = PipelineConfig()
            print("Pipeline Configuration loaded")
            
            # Initialize pipeline registry (this auto-registers all pipelines)
            self._registry = PipelineRegistry(self.valves)
            print("Pipeline registry initialized")
            
            # Auto-discover all models from registry (OpenWebUI looks for this class attribute)
            self.pipelines = self._registry.get_all_models_for_openwebui()
            
            # Log successful initialization
            pipeline_names = [p['name'] for p in self.pipelines]
            print(f"Pipeline system initialized with {len(self.pipelines)} models:")
            for name in pipeline_names:
                print(f"   - {name}")
            
        except Exception as e:
            print(f"Error initializing pipeline system: {e}")
            import traceback
            traceback.print_exc()
            
            # Fallback state
            self.pipelines = [{"id": "error", "name": f"Initialization error: {str(e)}"}]
            self.valves = None
            self._registry = None
    
    def pipe(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """
        Process request through appropriate pipeline
        Uses registry for intelligent routing
        """
        print(f"Pipeline system received request:")
        print(f"   Model ID: '{model_id}'")
        print(f"   Message: '{user_message[:50]}{'...' if len(user_message) > 50 else ''}'")
        print(f"   Has files: {any(key in body for key in ['files', 'file']) if body else False}")
        
        # Check system availability
        if not MODULES_AVAILABLE or not self._registry:
            error_msg = "Pipeline system not available - modules failed to load"
            print(error_msg)
            return error_msg
        
        # Use registry to determine pipeline type
        pipeline_type = self._registry.get_pipeline_type_from_model_id(model_id)
        
        if not pipeline_type:
            available_models = [f"'{p['id']}'" for p in self.pipelines]
            error_msg = f"Unknown model '{model_id}'. Available models: {', '.join(available_models)}"
            print(error_msg)
            return error_msg
        
        print(f"Routing to pipeline type: '{pipeline_type}'")
        
        # Get pipeline instance from registry
        pipeline_instance = self._registry.get_pipeline(pipeline_type)
        
        if not pipeline_instance:
            available_types = self._registry.get_all_pipeline_types()
            error_msg = f"Pipeline '{pipeline_type}' could not be created. Available types: {available_types}"
            print(error_msg)
            return error_msg
        
        # Call inlet on the specific pipeline instance if it has one
        print(f"Calling inlet on pipeline '{pipeline_type}'")
        body = pipeline_instance.inlet(body)

        if body.get("__file_only_upload__"):
            print(f"File-only upload detected by pipeline inlet")
        
        # Enhance request body with model variant and pipeline information
        enhanced_body = body.copy() if body else {}
        variant_info = self._registry.get_model_variant_info(model_id)
        
        enhanced_body.update({
            'model_variant_info': variant_info,
            'pipeline_type': pipeline_type,
            'original_model_id': model_id,
            'model_type': variant_info.get('model_type', 'default')
        })
        
        print(f"Enhanced request with variant info: {variant_info.get('model_type', 'default')}")
        
        # Process request through the specific pipeline
        try:
            print(f"Executing pipeline '{pipeline_type}'...")
            result = pipeline_instance.process_request(user_message, model_id, messages, enhanced_body)

            if hasattr(pipeline_instance, 'outlet'):
                body = pipeline_instance.outlet(body)

            print(f"Pipeline '{pipeline_type}' completed successfully")
            return result
            
        except Exception as e:
            error_msg = f"Pipeline '{pipeline_type}' error: {str(e)}"
            print(error_msg)
            print("Error traceback:")
            import traceback
            traceback.print_exc()
            return error_msg
    
    def get_available_pipeline_types(self) -> List[str]:
        """Return list of available pipeline types for debugging"""
        if not self._registry:
            return []
        return self._registry.get_all_pipeline_types()
    
    def get_pipeline_info(self, pipeline_type: str) -> dict:
        """Get information about a specific pipeline type"""
        if not self._registry:
            return {"error": "Registry not available"}
        return self._registry.get_pipeline_info(pipeline_type)
    
    def get_system_status(self) -> dict:
        """Get overall system status for debugging"""
        return {
            "modules_available": MODULES_AVAILABLE,
            "registry_available": self._registry is not None,
            "total_models": len(self.pipelines),
            "pipeline_types": self.get_available_pipeline_types(),
            "models": [{"id": p["id"], "name": p["name"]} for p in self.pipelines]
        }
    
    async def on_startup(self):
        """Handle pipeline system startup"""
        print("Pipeline system starting up...")
        
        if self._registry:
            try:
                await self._registry.startup_all_pipelines()
                print("All pipelines started successfully")
            except Exception as e:
                print(f"Error during pipeline startup: {e}")
        else:
            print("Registry not available - skipping pipeline startup")
    
    async def on_shutdown(self):
        """Handle pipeline system shutdown"""
        print("Pipeline system shutting down...")
        
        if self._registry:
            try:
                await self._registry.shutdown_all_pipelines()
                print("All pipelines shut down successfully")
            except Exception as e:
                print(f"Error during pipeline shutdown: {e}")
        else:
            print("Registry not available - skipping pipeline shutdown")
    
    async def on_valves_updated(self):
        """Handle configuration updates"""
        print("Pipeline system configuration updated...")
        
        if self._registry:
            try:
                await self._registry.update_configuration(self.valves)
                
                # Refresh available models when configuration changes
                self.pipelines = self._registry.get_all_models_for_openwebui()
                
                pipeline_names = [p['name'] for p in self.pipelines]
                print(f"Configuration updated - {len(self.pipelines)} models available:")
                for name in pipeline_names:
                    print(f"   - {name}")
                    
            except Exception as e:
                print(f"Error updating configuration: {e}")
        else:
            print("Registry not available - skipping configuration update")