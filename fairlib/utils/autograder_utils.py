# fairlib.utils.autograder_utils.py
"""
================================================================================
            Shared Utilities for the Multi-Agent Autograder Framework
================================================================================

**Purpose:**
This module contains shared, reusable components for both the essay and programming
autograders. By centralizing common logic, we make the overall framework more
modular, maintainable, and easier to extend. This approach prevents code
duplication and ensures that improvements to fairlib.core.functionalities benefit all
tools that use them.

**Components:**
- **DocumentLoader:** A generic class to load text from various file formats
  (`.txt`, `.docx`, `.pdf`, and common source code files).
- **RAG Knowledge Base Setup:** A function to create and populate a vector store
  from course materials, used for context-aware grading.
- **Pydantic Schemas:** Data models (`GradingCriterion`, `FinalGrade`) that
  provide a standardized, structured format for grading output, ensuring
  consistency.
- **Agent Factory:** A helper function (`create_agent`) to simplify the
  instantiation of agents, encapsulating their standard setup.
- **Reporting:** A function (`format_report`) to turn the final structured
  JSON grade into a human-readable text report.
"""
import json
import logging
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError

# --- Optional Dependency Handling ---
# This block ensures that if optional libraries are missing, the program
# informs the user with a helpful message instead of crashing unexpectedly.
try:
    import docx
except ImportError:
    print("WARNING: python-docx not found. To process .docx files, please run 'pip install python-docx'")
    docx = None

try:
    import pypdf
except ImportError:
    print("WARNING: pypdf not found. To process .pdf files, please run 'pip install pypdf'")
    pypdf = None

try:
    import chromadb
except ImportError:
    print("WARNING: chromadb not found. For RAG capabilities, please run 'pip install chromadb'")
    chromadb = None

# --- Framework Imports ---
# Note: We import directly from the source fairlib.modules.here, as this is a utility
# module that might be used by the framework itself. Demo scripts, however,
# should prefer importing from the central `fairlib` API.
from fairlib import (
    Document,
    SimpleAgent,
    ReActPlanner,
    ToolRegistry,
    ToolExecutor,
    SentenceTransformerEmbedder,
    ChromaDBVectorStore,
    LongTermMemory,
    SimpleRetriever,
    WorkingMemory
)

logger = logging.getLogger(__name__)

# --- Perception Module: Document Loading ---
class DocumentLoader:
    """Handles loading and extracting text content from various file formats."""
    # A class attribute defining all file extensions this loader can process.
    SUPPORTED_EXTENSIONS = ['.txt', '.py', '.js', '.java', '.c', '.cpp', '.md', '.pdf', '.docx']

    @staticmethod
    def load_file_content(file_path: Path) -> Optional[str]:
        """
        Loads text content from a single file, supporting various extensions.
        Includes robust error handling for file operations and missing libraries.
        """
        # Immediately reject files with unsupported extensions.
        if file_path.suffix not in DocumentLoader.SUPPORTED_EXTENSIONS:
            logger.warning(f"Skipping unsupported file type: {file_path.name}")
            return None
            
        try:
            content = ""
            # Handle PDF files, checking if the required library is available.
            if file_path.suffix == '.pdf':
                if not pypdf:
                    logger.error(f"Cannot process PDF {file_path.name}, pypdf library is not installed.")
                    return None
                with open(file_path, 'rb') as f:
                    reader = pypdf.PdfReader(f)
                    content = "\n".join(page.extract_text() for page in reader.pages)
            # Handle DOCX files, checking for its library.
            elif file_path.suffix == '.docx':
                if not docx:
                    logger.error(f"Cannot process DOCX {file_path.name}, python-docx library is not installed.")
                    return None
                doc = docx.Document(file_path)
                content = "\n".join(para.text for para in doc.paragraphs)
            # A general-purpose handler for all other text-based formats.
            else:
                # Using errors='ignore' is a fallback for files with potential encoding issues.
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            
            if content:
                logger.info(f"Successfully loaded content from: {file_path.name}")
                return content
            else:
                logger.warning(f"No content extracted from {file_path.name}. File might be empty.")
                return None
        except Exception as e:
            # Catch-all for any other unexpected errors during file processing.
            logger.error(f"Failed to load or parse {file_path.name}: {e}", exc_info=True)
            return None

    @staticmethod
    def load_directory(directory_path: str) -> List[Document]:
        """Loads all supported documents from a specified directory."""
        dir_path = Path(directory_path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        loaded_docs = []
        for file_path in dir_path.iterdir():
            if file_path.is_file():
                content = DocumentLoader.load_file_content(file_path)
                if content:
                    # Wraps the extracted text in the framework's `Document` object.
                    doc = Document(page_content=content, metadata={"source": str(file_path)})
                    loaded_docs.append(doc)
                else:
                    # Log if load_file_content returned None (either skipped unsupported or failed)
                    # load_file_content already logs warnings/errors for specific reasons.
                    logger.debug(f"Skipping file {file_path.name} as no content was loaded.")

        return loaded_docs

# --- RAG Knowledge Base Setup ---
def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """
    Creates and populates a RAG knowledge base from course materials.
    This enables agents to perform fact-checking against course-specific context.
    """
    if not chromadb:
        logger.error("Cannot set up knowledge base because chromadb is not installed.")
        return None
        
    logger.info("Setting up course knowledge base...")
    try:
        course_docs = DocumentLoader.load_directory(materials_path)
        if not course_docs:
            logger.warning("No course materials found to build knowledge base.")
            return None
        
        embedder = SentenceTransformerEmbedder()
        # Using an in-memory ChromaDB client for simplicity. For a production system
        # that needs to persist the knowledge base, you would configure a persistent client.
        chroma_client = chromadb.Client()
        vector_store = ChromaDBVectorStore(client=chroma_client, collection_name="course_kb", embedder=embedder)

        long_term_memory = LongTermMemory(vector_store)
        doc_contents = [doc.page_content for doc in course_docs]
        long_term_memory.vector_store.add_documents(doc_contents)
        
        logger.info(f"✅ Knowledge base created successfully with {len(course_docs)} documents.")
        return long_term_memory
    except Exception as e:
        logger.error(f"Failed to set up knowledge base: {e}", exc_info=True)
        return None

# --- Pydantic Schemas for Standardized Grading ---
# These models enforce a consistent, structured output from the grading agents,
# which is crucial for reliability and for programmatic use of the results.
class GradingCriterion(BaseModel):
    """A Pydantic model for a single criterion in a grading rubric."""
    criterion: str = Field(..., description="The name of the grading criterion (e.g., 'Thesis Statement', 'Code Correctness').")
    score: int = Field(..., description="The score awarded for this criterion (out of the max score).")
    max_score: int = Field(..., description="The maximum possible score for this criterion.")
    justification: str = Field(..., description="A detailed justification for the score, citing specific examples from the submission.")

class FinalGrade(BaseModel):
    """The main Pydantic model representing the complete, structured grade for a submission."""
    graded_criteria: List[GradingCriterion] = Field(..., description="A list of all graded criteria from the rubric.")
    overall_feedback: str = Field(..., description="A high-level summary of the submission's strengths and areas for improvement.")
    final_score: int = Field(..., description="The sum of all scores from the graded criteria.")

# --- Agent Factory ---
def create_agent(llm, role_description, tools=None):
    """
    Helper factory to simplify agent creation.
    Encapsulates the standard setup for a SimpleAgent, ensuring consistency.
    """
    tool_registry = ToolRegistry()
    if tools:
        for tool in tools:
            tool_registry.register_tool(tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry) if tools else None
    # Each agent gets its own short-term memory to avoid contaminating context
    # between different agent runs or different submissions.
    memory = WorkingMemory() 
    
    agent = SimpleAgent(llm, planner, executor, memory)
    agent.role_description = role_description
    return agent

# --- Reporting Utility ---
def format_report(grade_json_str: str, filename: str) -> str:
    """Formats the final JSON grade into a human-readable report."""
    try:
        # First, attempt to load as generic JSON to check for the specific 'error' key
        raw_data = json.loads(grade_json_str)

        # Handle cases where the agent returns an error in the JSON
        if "error" in raw_data:
            return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\n{raw_data['error']}"

        # If no error key, attempt to parse using the Pydantic model for validation
        # This ensures the structure matches the expected FinalGrade schema
        data: FinalGrade = FinalGrade.model_validate_json(grade_json_str)

        report_lines = [f"GRADE REPORT FOR: {filename}\n", "="*40]

        # Use the validated data from the Pydantic model
        total_max_score = sum(item.max_score for item in data.graded_criteria)
        final_score = data.final_score

        report_lines.append(f"FINAL SCORE: {final_score} / {total_max_score}\n")
        report_lines.append("**Overall Feedback:**")
        report_lines.append(data.overall_feedback)
        report_lines.append("\n**Rubric Breakdown:**")

        for item in data.graded_criteria:
            # Strip leading/trailing whitespace from justification for cleaner output
            report_lines.append(f"- {item.criterion} ({item.score}/{item.max_score}): {item.justification.strip()}")

        return "\n".join(report_lines)
    except ValidationError as e:
        # Handle cases where the JSON is valid but doesn't match the Pydantic schema
        logger.error(f"Could not validate the final JSON evaluation against schema for {filename}. Error: {e}. Raw output:\n{grade_json_str}")
        # Include the raw output in the error report for easier debugging
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not validate the final AI evaluation against the expected format. Details: {e}\n\nRaw Output:\n{grade_json_str}"
    except (json.JSONDecodeError, TypeError) as e:
        # If the final output from the agent isn't valid JSON, log it and create an error report.
        logger.error(f"Could not parse the final JSON evaluation for {filename}. Error: {e}. Raw output:\n{grade_json_str}")
        # Include the raw output in the error report for easier debugging
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not parse the final AI evaluation. Details: {e}\n\nRaw Output:\n{grade_json_str}"