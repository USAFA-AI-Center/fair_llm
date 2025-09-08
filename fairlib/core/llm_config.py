import os

# ─── Global Config and Constants ─────────────────────────────────────────────────
FILES_DIRECTORY = "docs/"
FAISS_STORE_DIR = "faiss_store" # Renamed to avoid conflict with a potential variable name
FAISS_INDEX_PATH = os.path.join(FAISS_STORE_DIR, "index.faiss")
FAISS_MAPPING_PATH = os.path.join(FAISS_STORE_DIR, "mapping.pkl")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx", ".py", ".md"}
EMBEDDING_MODEL_NAME = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# LLM Model Names
ERROR_CHECK_MODEL = "deepseek-r1:7b"
FINAL_MODEL = "deepseek-r1:70b"
FINAL_MODEL_ASSISTANT = "deepseek-r1:70b"
MATH_HELPER_MODEL = "qwen2-math:7b"     # Not explicitly used in the final flow, but kept for reference
DEEPSEEK_32B_MODEL = "deepseek-r1:32b" # Used for chart code generation/fixing
DEEPSEEK_70B_MODEL = "deepseek-r1:70b" # Used for main answer
EXTRACT_AGENT = "codellama:7b"        # Used for stricter code cleaning
JSON_AGENT = "nuextract"              # Used for JSON extraction from text

# LLM and Retrieval Parameters
MAX_RETRIES_LLM = 3
RETRIEVAL_DEFAULT_TOP_K = 15
RETRIEVAL_BIBLIOGRAPHY_TOP_K = 10
RETRIEVAL_POOL_MULTIPLIER = 3
MAX_INITIAL_RETRIEVAL_DOCS = 75

# Charting Parameters
CHART_KEYWORDS = [
    "plot", "chart", "graph", "visuali", "figure", "diagram",
    "draw", "show me a", "create a", "make a"
]
MAX_CHART_GENERATION_ATTEMPTS = 12 # Max attempts for generating and fixing chart code
CHART_IMAGE_OUTPUT_FILENAME = "output.png"
CHART_SCRIPT_FILENAME = "da.py"

# Prompt Templates
PROMPT_TEMPLATE = (
    "You are a world-class, highly meticulous assistant. Provide a step-by-step, data-backed, and thorough answer.\n"
    "User Question: {question}\n\nContext (document snippets):\n{context}\n\nAnswer:"
)
PROMPT_TEMPLATE_WITH_CHART_FOCUS = (
    "You are a world-class, highly meticulous assistant. Your primary goal is to provide a comprehensive answer. "
    "Additionally, the user is interested in a visualization. Therefore, your answer MUST facilitate this by:\n"
    "1. Clearly identifying data points (labels, values, x/y axes) that can be charted from the context and EDA.\n"
    "2. Crucially, embedding a directly plottable JSON object in your answer. This JSON should use keys like 'chart_type', 'labels', 'values' (or 'x', 'y'). "
    "   Example: {{\"chart_type\": \"bar\", \"labels\": [\"A\", \"B\"], \"values\": [10, 20]}}\n"
    "   Ensure this JSON is complete and ready for use by a plotting script.\n\n"
    "User Question: {question}\n\nContext (document snippets):\n{context}\n\nExploratory Data Analysis (for charting):\n{eda_summary}\n\nAnswer (including the plottable JSON object if data is found):"
)
ERROR_CHECK_PROMPT = (
    "Correct the following sentence for any syntax and coherence issues. "
    "Return only the corrected sentence:\n{question}"
)

# Text Processing
MAX_SEMANTIC_CHUNK_CHARS = 1500
MAX_CONTEXT_CHARS_FOR_FINAL_ANSWER = 20000
MAX_EDA_CHARS_FOR_PROMPT = 3000
MAX_ANSWER_CONTEXT_FOR_CHART_CODE_GEN = 2500
MAX_EDA_SUMMARY_FOR_CHART_CODE_GEN = 1500