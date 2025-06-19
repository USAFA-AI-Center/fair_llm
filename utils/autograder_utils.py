# autograder_utils.py
"""
================================================================================
            Shared Utilities for the Multi-Agent Autograder Framework
================================================================================

**Purpose:**
This module contains shared, reusable components for both the essay and programming
autograders. By centralizing common logic, we make the overall framework more
modular, maintainable, and easier to extend.

**Components:**
- **DocumentLoader:** A generic class to load text from various file formats
  (`.txt`, `.docx`, `.pdf`, and common source code files).
- **RAG Knowledge Base Setup:** A function to create and populate a vector store
  from course materials, used for context-aware grading.
- **Pydantic Schemas:** Data models (`GradingCriterion`, `FinalGrade`) that
  provide a standardized, structured format for grading output.
- **Agent Factory:** A helper function (`create_agent`) to simplify the
  instantiation of agents.
- **Reporting:** A function (`format_report`) to turn the final structured
  JSON grade into a human-readable text report.
"""
import json
import logging
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

# --- Optional Dependency Handling ---
try:
    import docx
except ImportError:
    print("python-docx not found. Please run 'pip install python-docx'")
    docx = None

try:
    import pypdf
except ImportError:
    print("pypdf not found. Please run 'pip install pypdf'")
    pypdf = None

try:
    import chromadb
except ImportError:
    print("chromadb not found. Please run 'pip install chromadb'")
    chromadb = None

# --- Framework Imports ---
from fairlib import (
    Document,
    SimpleAgent,
    ManagerPlanner,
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
    """Handles loading and extracting text from various file formats."""
    SUPPORTED_EXTENSIONS = ['.txt', '.py', '.js', '.java', '.c', '.cpp', '.md', '.pdf', '.docx']

    @staticmethod
    def load_file_content(file_path: Path) -> Optional[str]:
        """Loads text content from a single file, supporting various extensions."""
        if file_path.suffix not in DocumentLoader.SUPPORTED_EXTENSIONS:
            logger.warning(f"Skipping unsupported file type: {file_path.name}")
            return None
            
        try:
            content = ""
            if file_path.suffix == '.pdf' and pypdf:
                with open(file_path, 'rb') as f:
                    reader = pypdf.PdfReader(f)
                    content = "\n".join(page.extract_text() for page in reader.pages)
            elif file_path.suffix == '.docx' and docx:
                doc = docx.Document(file_path)
                content = "\n".join(para.text for para in doc.paragraphs)
            else: # Handles .txt and all code file types
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            
            if content:
                logger.info(f"Successfully loaded content from: {file_path.name}")
                return content
            else:
                logger.warning(f"No content extracted from {file_path.name}.")
                return None
        except Exception as e:
            logger.error(f"Failed to load or parse {file_path.name}: {e}", exc_info=True)
            return None

    @staticmethod
    def load_directory(directory_path: str) -> List[Document]:
        """Loads all supported documents from a directory."""
        if not Path(directory_path).is_dir():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        loaded_docs = []
        for file_path in Path(directory_path).iterdir():
            if file_path.is_file():
                content = DocumentLoader.load_file_content(file_path)
                if content:
                    doc = Document(page_content=content, metadata={"source": str(file_path)})
                    loaded_docs.append(doc)
        
        return loaded_docs

# --- RAG Knowledge Base Setup ---
def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """Creates and populates a RAG knowledge base from course materials."""
    logger.info("Setting up course knowledge base...")
    try:
        course_docs = DocumentLoader.load_directory(materials_path)
        if not course_docs:
            logger.warning("No course materials found to build knowledge base.")
            return None
        
        embedder = SentenceTransformerEmbedder()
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
class GradingCriterion(BaseModel):
    criterion: str = Field(..., description="The name of the grading criterion (e.g., 'Thesis Statement', 'Code Correctness').")
    score: int = Field(..., description="The score awarded for this criterion (out of the max score).")
    max_score: int = Field(..., description="The maximum possible score for this criterion.")
    justification: str = Field(..., description="A detailed justification for the score, citing specific examples from the submission.")

class FinalGrade(BaseModel):
    graded_criteria: List[GradingCriterion] = Field(..., description="A list of all graded criteria from the rubric.")
    overall_feedback: str = Field(..., description="A high-level summary of the submission's strengths and areas for improvement.")
    final_score: int = Field(..., description="The sum of all scores from the graded criteria.")

# --- Agent Factory ---
def create_agent(llm, role_description, tools=None):
    """Helper factory to simplify agent creation."""
    tool_registry = ToolRegistry()
    if tools:
        for tool in tools:
            tool_registry.register_tool(tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry) if tools else None
    memory = WorkingMemory() 
    
    agent = SimpleAgent(llm, planner, executor, memory)
    agent.role_description = role_description
    return agent

# --- Reporting Utility ---
def format_report(grade_json_str: str, filename: str) -> str:
    """Formats the final JSON grade into a human-readable report."""
    try:
        data = json.loads(grade_json_str)
        if "error" in data:
            return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\n{data['error']}"

        report_lines = [f"GRADE REPORT FOR: {filename}\n", "="*40]
        
        # Calculate total possible score for percentage
        total_max_score = sum(item.get('max_score', 0) for item in data.get('graded_criteria', []))
        final_score = data.get('final_score', 0)
        
        report_lines.append(f"FINAL SCORE: {final_score} / {total_max_score}\n")
        report_lines.append("**Overall Feedback:**")
        report_lines.append(data.get('overall_feedback', 'No overall feedback provided.'))
        report_lines.append("\n**Rubric Breakdown:**")
        
        for item in data.get('graded_criteria', []):
            report_lines.append(f"- {item['criterion']} ({item['score']}/{item['max_score']}): {item['justification']}")
        
        return "\n".join(report_lines)
    except (json.JSONDecodeError, TypeError):
        logger.error(f"Could not parse the final JSON evaluation for {filename}. Raw output:\n{grade_json_str}")
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not parse the final AI evaluation. The raw output has been saved for review."

