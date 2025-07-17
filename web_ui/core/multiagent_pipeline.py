from .base_pipeline import BasePipeline

class MultiAgentPipeline(BasePipeline):
    def __init__(self, config):
        super().__init__(config)
        self.name = "🤖 Multi-Agent Data Team"
        self.description = "Research → Extract → Visualize workflow"
    
    async def startup(self):
        """Initialize the pipeline"""
        print(f"{self.name} started up successfully!")
    
    async def shutdown(self):
        """Cleanup pipeline resources"""
        print(f"{self.name} shutting down")
    
    def process_request(self, user_message, model_id, messages, body):
        """Process a user request"""
        return f"Hello from {self.name}! You said: '{user_message}' via model: {model_id}"
    
    async def update_configuration(self, new_config):
        """Update pipeline configuration"""
        self.config = new_config
        print(f"{self.name} configuration updated")
    
    def get_capabilities(self):
        """Return pipeline capabilities"""
        return ["greeting", "echo", "testing"]