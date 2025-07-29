# web_ui/pipelines/library_assistant_config.py
"""
Library Assistant Pipeline-specific configuration
This extends the base PipelineConfig with library-specific settings
"""
from web_ui.config.pipeline_config import PipelineConfig
from pydantic import Field
from typing import Dict, List, Optional


class LibraryAssistantModels(PipelineConfig):
    """Model assignments for Library Assistant tasks"""
    final_model: str = Field(default="openai_gpt4", description="Primary model for generating responses")
    error_check_model: str = Field(default="deepseek_7b", description="Model for checking and correcting errors")
    chart_model: str = Field(default="deepseek_32b", description="Model for generating chart/visualization code")
    extract_agent: str = Field(default="codellama_7b", description="Model for code extraction and cleaning")
    json_agent: str = Field(default="nuextract", description="Model for JSON extraction from text")
    math_helper_model: Optional[str] = Field(default="qwen2_math", description="Optional model for mathematical computations")


class ChartingSettings(PipelineConfig):
    """Chart generation settings specific to Library Assistant"""
    keywords: List[str] = Field(
        default_factory=lambda: [
            "plot", "chart", "graph", "visuali", "figure", "diagram",
            "draw", "show me a", "create a", "make a"
        ],
        description="Keywords that trigger chart generation"
    )
    max_generation_attempts: int = Field(default=12, ge=1, description="Maximum attempts for generating valid chart code")
    output_filename: str = Field(default="output.png", description="Default filename for generated charts")
    script_filename: str = Field(default="chart.py", description="Filename for generated chart scripts")
    max_eda_chars: int = Field(default=3000, ge=100, description="Maximum characters for exploratory data analysis")
    max_answer_context_chars: int = Field(default=2500, ge=100, description="Maximum answer context for chart generation")
    max_eda_summary_chars: int = Field(default=1500, ge=100, description="Maximum characters for EDA summary")


class LibraryAssistantPipelineConfig(PipelineConfig):
    """
    Complete configuration for the Library Assistant pipeline.
    This includes all pipeline-specific settings that don't belong in the generic RAG system.
    """
    # Pipeline identification
    pipeline_name: str = Field(default="library_assistant", description="Pipeline identifier")
    pipeline_version: str = Field(default="1.0.0", description="Pipeline version")
    
    # Model assignments
    models: LibraryAssistantModels = Field(default_factory=LibraryAssistantModels)
    
    # Charting configuration
    charting: ChartingSettings = Field(default_factory=ChartingSettings)
    
    # Library-specific retrieval settings
    bibliography_top_k: int = Field(default=10, ge=1, description="Number of documents for bibliography generation")
    max_context_chars: int = Field(default=20000, ge=100, description="Maximum characters of context to provide to LLM")
    
    # Conversation management
    max_conversation_history: int = Field(default=10, ge=1, description="Maximum conversation history length")
    
    # Library-specific cache settings
    max_query_cache_size: int = Field(default=100, ge=1, description="Maximum number of cached query responses")
    
    # Feature flags
    enable_charting: bool = Field(default=True, description="Enable chart generation features")
    enable_bibliography: bool = Field(default=True, description="Enable bibliography generation")
    enable_math_helper: bool = Field(default=True, description="Enable math helper model")
    
    # Admin commands
    admin_commands: List[str] = Field(
        default_factory=lambda: ["/search", "/rebuild", "/stats", "/clear", "/debug"],
        description="Available admin commands"
    )
    
    @classmethod
    def get_default_config(cls) -> "LibraryAssistantPipelineConfig":
        """Get default configuration for Library Assistant pipeline"""
        return cls()