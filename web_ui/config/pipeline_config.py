"""
Configuration models and validation
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Set
import os


class PipelineConfig(BaseModel):
    """Production pipeline configuration with validation"""
    
    # Pipeline metadata
    pipelines: List[str] = ["*"]
    priority: int = 0
    
    # Model Configuration
    HF_MODEL_NAME: str = Field(default="dolphin3-qwen25-3b", description="HuggingFace model name")
    MAX_STEPS: int = Field(default=15, ge=5, le=50, description="Maximum agent steps")
    OPENAI_API_KEY: str = Field(default="", description="OpenAI API key")
    OPENAI_MODEL: str = Field(default="gpt-4", description="OpenAI model name")
    
    # Retry Configuration
    MAX_RETRIES: int = Field(default=3, ge=0, le=10, description="Maximum retry attempts")
    RETRY_DELAY: float = Field(default=1.0, ge=0.1, description="Initial retry delay seconds")
    BACKOFF_MULTIPLIER: float = Field(default=2.0, ge=1.0, description="Retry backoff multiplier")
    
    # Timeout Configuration
    AGENT_TIMEOUT: int = Field(default=120, ge=30, description="Agent operation timeout")
    WORKER_TIMEOUT: int = Field(default=60, ge=15, description="Worker task timeout")
    TOTAL_REQUEST_TIMEOUT: int = Field(default=300, ge=60, description="Total request timeout")
    
    # Monitoring and Logging
    ENABLE_DETAILED_LOGGING: bool = Field(default=True, description="Enable detailed logging")
    ENABLE_METRICS_COLLECTION: bool = Field(default=True, description="Enable metrics collection")
    METRICS_RETENTION_HOURS: int = Field(default=24, ge=1, description="Metrics retention hours")
    
    # RAG Configuration (from llm_config.py)
    embedding_model: str = Field(
        default="sentence-transformers/multi-qa-mpnet-base-dot-v1",
        description="Embedding model for RAG"
    )
    cross_encoder_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for reranking"
    )
    chunk_size: int = Field(
        default=1500,
        ge=100,
        le=5000,
        description="Maximum chunk size for text splitting"
    )
    top_k: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Number of documents to retrieve"
    )
    files_directory: str = Field(
        default="docs/",
        description="Directory containing documents to index"
    )
    faiss_store_dir: str = Field(
        default="faiss_store",
        description="Directory for FAISS index storage"
    )
    
    # File Processing Configuration
    supported_extensions: Set[str] = Field(
        default={".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx"},
        description="Supported file extensions for document processing"
    )
    
    # LLM Model Names (from llm_config.py)
    error_check_model: str = Field(default="deepseek-r1:7b", description="Model for error checking")
    final_model: str = Field(default="deepseek-r1:70b", description="Final answer generation model")
    final_model_assistant: str = Field(default="deepseek-r1:70b", description="Assistant model")
    math_helper_model: str = Field(default="qwen2-math:7b", description="Math helper model")
    deepseek_32b_model: str = Field(default="deepseek-r1:32b", description="Chart generation model")
    deepseek_70b_model: str = Field(default="deepseek-r1:70b", description="Main answer model")
    extract_agent: str = Field(default="codellama:7b", description="Code extraction model")
    json_agent: str = Field(default="nuextract", description="JSON extraction model")
    
    # Retrieval Parameters (from llm_config.py)
    max_retries_llm: int = Field(default=3, description="Maximum LLM retry attempts")
    retrieval_default_top_k: int = Field(default=15, description="Default top K for retrieval")
    retrieval_bibliography_top_k: int = Field(default=10, description="Top K for bibliography")
    retrieval_pool_multiplier: int = Field(default=3, description="Multiplier for retrieval pool")
    max_initial_retrieval_docs: int = Field(default=75, description="Maximum initial retrieval documents")
    
    # Charting Parameters (from llm_config.py)
    chart_keywords: List[str] = Field(
        default=[
            "plot", "chart", "graph", "visuali", "figure", "diagram",
            "draw", "show me a", "create a", "make a"
        ],
        description="Keywords that indicate chart request"
    )
    max_chart_generation_attempts: int = Field(default=12, description="Max chart generation attempts")
    chart_image_output_filename: str = Field(default="output.png", description="Chart output filename")
    chart_script_filename: str = Field(default="da.py", description="Chart script filename")
    
    # Text Processing Parameters (from llm_config.py)
    max_semantic_chunk_chars: int = Field(default=1500, description="Max chars per semantic chunk")
    max_context_chars_for_final_answer: int = Field(default=20000, description="Max context chars for answer")
    max_eda_chars_for_prompt: int = Field(default=3000, description="Max EDA chars for prompt")
    max_answer_context_for_chart_code_gen: int = Field(default=2500, description="Max context for chart generation")
    max_eda_summary_for_chart_code_gen: int = Field(default=1500, description="Max EDA summary for chart")
    
    # Prompt Templates (from llm_config.py)
    prompt_template: str = Field(
        default=(
            "You are a world-class, highly meticulous assistant. Provide a step-by-step, data-backed, and thorough answer.\n"
            "User Question: {question}\n\nContext (document snippets):\n{context}\n\nAnswer:"
        ),
        description="Default prompt template"
    )
    
    prompt_template_with_chart_focus: str = Field(
        default=(
            "You are a world-class, highly meticulous assistant. Your primary goal is to provide a comprehensive answer. "
            "Additionally, the user is interested in a visualization. Therefore, your answer MUST facilitate this by:\n"
            "1. Clearly identifying data points (labels, values, x/y axes) that can be charted from the context and EDA.\n"
            "2. Crucially, embedding a directly plottable JSON object in your answer. This JSON should use keys like 'chart_type', 'labels', 'values' (or 'x', 'y'). "
            "   Example: {{\"chart_type\": \"bar\", \"labels\": [\"A\", \"B\"], \"values\": [10, 20]}}\n"
            "   Ensure this JSON is complete and ready for use by a plotting script.\n\n"
            "User Question: {question}\n\nContext (document snippets):\n{context}\n\nExploratory Data Analysis (for charting):\n{eda_summary}\n\nAnswer (including the plottable JSON object if data is found):"
        ),
        description="Prompt template for chart generation"
    )
    
    error_check_prompt: str = Field(
        default=(
            "Correct the following sentence for any syntax and coherence issues. "
            "Return only the corrected sentence:\n{question}"
        ),
        description="Error checking prompt"
    )
    
    # Computed properties for paths
    @property
    def faiss_index_path(self) -> str:
        return os.path.join(self.faiss_store_dir, "index.faiss")
    
    @property
    def faiss_mapping_path(self) -> str:
        return os.path.join(self.faiss_store_dir, "mapping.pkl")
    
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