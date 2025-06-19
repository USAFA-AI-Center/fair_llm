# demo_essay_autograder.py
"""
================================================================================
            Multi-Agent AI Essay Autograder with RAG
================================================================================

** Purpose: **
This script provides a powerful, automated tool for grading student essays,
designed to save educators time and increase grading consistency. It can
process a batch of essays in `.docx`, `.pdf`, or `.txt` format, evaluating
each one against a custom, user-provided rubric.

** Who is this for? **
This tool is for college-level educators, teaching assistants, or any instructor
who needs to grade a large number of subjective papers and wants to leverage
AI to streamline the process while maintaining high standards of fairness and
transparency.

--------------------------------------------------------------------------------

** How It Works: A "Grading Committee" of AI Agents **

This script uses a sophisticated multi-agent system to mimic the collaborative
process of a human grading committee. Instead of one AI trying to do everything,
we have a team of specialists, each with a distinct role:

1.  ** GradingManager (The Lead Instructor): **
    -   Oversees the entire process for each essay.
    -   Delegates specific tasks to its team of worker agents.
    -   Synthesizes all feedback into a final, coherent report.

2.  ** ContentAnalyst (The Subject Matter Expert): **
    -   Focuses exclusively on the essay's content, analyzing the strength of
        arguments, the quality of evidence, and the depth of analysis.

3.  ** FactChecker (The Research Assistant - RAG Powered): **
    -   When provided with course materials (lecture notes, textbooks), this
        agent uses Retrieval-Augmented Generation (RAG) to verify the factual
        accuracy of claims made in the essay against the provided context.
        This ensures the grading is grounded in the course's specific knowledge.

4.  ** ClarityAndStyleChecker (The Writing Tutor): **
    -   Evaluates the mechanics of the writing: grammar, spelling, sentence
        structure, clarity, and overall style. It ignores the content's
        accuracy to focus purely on communication quality.

5.  ** RubricAligner (The Detail-Oriented TA): **
    -   This is the key to fair and consistent grading. It takes the analyses
        from all other agents and its sole job is to fill out a structured
        JSON form based on the specific criteria in the instructor's rubric.
        This forces the AI to justify every point awarded, ensuring transparency.

--------------------------------------------------------------------------------

** How to Use This Tool: A Step-by-Step Guide **

** Step 1: Prepare Your Folders **
Create the following three folders in the same directory as this script:
  - `essays_to_grade/`: Place all student essays (.docx, .pdf, .txt) here.
  - `course_materials/` (Optional): Place any relevant course materials
    (lecture notes, textbook chapters as .txt, .pdf, etc.) here. This will
    activate the RAG-powered FactChecker agent. If you have no materials, you
    can leave this folder empty or omit the `--materials` argument.
  - `graded_essays/`: This is where the final grade reports will be saved.

** Step 2: Create Your Grading Rubric **
Create a text file (e.g., `grading_rubric.txt`) that contains the rubric for
the assignment. Be as detailed as possible, including criteria and point
values. For example:

    - ** Thesis Statement (15 points):** Must be clear, arguable, and located
      in the introduction.
    - ** Argument & Evidence (40 points):** Arguments must be well-supported
      with specific, relevant evidence. Claims should be factually accurate.
    - ...and so on.

** Step 3: Run the Script from Your Terminal **
Open your terminal or command prompt, navigate to the directory containing this
script and your folders, and run the script using the following command structure.

** Basic Usage: **
```bash
python demo_essay_autograder.py --essays essays_to_grade/ --rubric grading_rubric.txt --output graded_essays/
```

** Usage with RAG Fact-Checking: **
```bash
python demo_essay_autograder.py --essays essays_to_grade/ --rubric grading_rubric.txt --output graded_essays/ --materials course_materials/
```

The script will then process each essay in the `essays_to_grade` folder and
generate a detailed `.txt` report for each one in the `graded_essays` folder.

================================================================================
"""

import asyncio
import json
import logging
import os
import argparse
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional, Dict, Any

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

# --- Import all necessary framework components ---
from fairlib import (
    settings,
    Document,
    OpenAIAdapter,
    SimpleAgent,
    ManagerPlanner,
    HierarchicalAgentRunner,
    WorkingMemory,
    ReActPlanner,
    ToolRegistry,
    ToolExecutor,
    AbstractTool,
    SentenceTransformerEmbedder,
    ChromaDBVectorStore,
    LongTermMemory,
    SimpleRetriever
)
from core.interfaces.llm import AbstractChatModel

# --- Set up Logging ---
# Robust logging is essential for debugging a complex multi-agent system.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(name)s] - %(message)s',
    handlers=[
        logging.StreamHandler(), # Log to console
        logging.FileHandler('autograder.log') # Log to a file
    ]
)
logger = logging.getLogger(__name__)

# --- Perception Module - Document & Rubric Loading ---
class DocumentLoader:
    """
    Handles loading and extracting text from various file formats.
    This acts as the system's Perception module for files.
    """
    @staticmethod
    def load_file_content(file_path: Path) -> Optional[str]:
        """Loads text content from a single file."""
        try:
            content = ""
            if file_path.suffix == '.pdf' and pypdf:
                with open(file_path, 'rb') as f:
                    reader = pypdf.PdfReader(f)
                    content = "\n".join(page.extract_text() for page in reader.pages)
            elif file_path.suffix == '.docx' and docx:
                doc = docx.Document(file_path)
                content = "\n".join(para.text for para in doc.paragraphs)
            elif file_path.suffix == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            
            if content:
                logger.info(f"Successfully loaded content from: {file_path.name}")
                return content
            else:
                logger.warning(f"No content extracted from {file_path.name}. It might be empty or an unsupported format.")
                return None
        except Exception as e:
            logger.error(f"Failed to load or parse {file_path.name}: {e}", exc_info=True)
            return None

    @staticmethod
    def load_directory(directory_path: str) -> List[Document]:
        """
        Loads all supported documents from a directory.

        Returns:
            A list of Document objects, each with text content and metadata.
        """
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
    """
    Creates and populates a RAG knowledge base from course materials.

    Args:
        materials_path: Path to the folder with lecture notes, textbooks, etc.

    Returns:
        An initialized LongTermMemory object, or None if setup fails.
    """
    logger.info("Setting up course knowledge base...")
    try:
        # 1. Load documents from the specified directory
        course_docs = DocumentLoader.load_directory(materials_path)
        if not course_docs:
            logger.warning("No course materials found to build knowledge base.")
            return None
        
        # In a real app, you'd use a more sophisticated text splitter.
        # For this demo, we'll treat each file as one chunk.
        
        # 2. Initialize RAG components
        embedder = SentenceTransformerEmbedder()
        # Using an in-memory ChromaDB client for simplicity
        chroma_client = chromadb.Client()
        vector_store = ChromaDBVectorStore(client=chroma_client, collection_name="course_kb", embedder=embedder)

        # 3. Create and populate LongTermMemory
        long_term_memory = LongTermMemory(vector_store)
        doc_contents = [doc.page_content for doc in course_docs]
        long_term_memory.vector_store.add_documents(doc_contents)
        
        logger.info(f"✅ Knowledge base created successfully with {len(course_docs)} documents.")
        return long_term_memory

    except Exception as e:
        logger.error(f"Failed to set up knowledge base: {e}", exc_info=True)
        return None

# --- Define Pydantic Schemas for Structured Grading ---
class GradingCriterion(BaseModel):
    criterion: str = Field(..., description="The name of the grading criterion (e.g., 'Thesis Statement').")
    score: int = Field(..., description="The score awarded for this criterion (out of the max score).")
    max_score: int = Field(..., description="The maximum possible score for this criterion.")
    justification: str = Field(..., description="A detailed justification for why this score was given, citing specific examples from the essay and fact-checking results.")

class FinalGrade(BaseModel):
    graded_criteria: List[GradingCriterion] = Field(..., description="A list of all graded criteria from the rubric.")
    overall_feedback: str = Field(..., description="A summary of the essay's main strengths and areas for improvement, incorporating all analyses.")
    final_score: int = Field(..., description="The sum of all scores from the graded criteria.")

# --- Define Specialized Tools for the Agents ---
class KnowledgeBaseQueryTool(AbstractTool):
    """A tool for the FactChecker to query the course knowledge base."""
    name = "course_knowledge_query"
    description = "Queries the course knowledge base to verify claims or find information relevant to the essay's topic."

    def __init__(self, retriever: SimpleRetriever):
        self.retriever = retriever

    def use(self, tool_input: str) -> str:
        """
        Args:
            tool_input: The claim or question to verify against the knowledge base.
        """
        logger.info(f"FactChecker is querying knowledge base for: '{tool_input}'")
        try:
            results = self.retriever.retrieve(query=tool_input, top_k=2)
            if not results:
                return "Observation: No relevant information found in the knowledge base."
            
            # Combine results into a single string for the LLM
            formatted_results = "\n\n---\n\n".join([doc for doc in results])
            return f"Observation: The following information was found in the course materials:\n{formatted_results}"
        except Exception as e:
            logger.error(f"Error during RAG retrieval: {e}", exc_info=True)
            return "Error: Could not query the knowledge base."


class GradeFromRubricTool(AbstractTool):
    """A tool for the RubricAligner to generate the final structured grade."""
    name = "grade_from_rubric"
    description = "Generates a structured JSON object for the final grade, synthesizing all provided analyses."
    
    EXTRACTION_PROMPT_TEMPLATE = """
You are a meticulous teaching assistant filling out a JSON grading form.
Your response MUST be ONLY the JSON object conforming to the schema.
Evaluate the essay against each criterion using the rubric and all provided analyses.

**Grading Rubric to Follow:**
{rubric}

**Content Analysis (from ContentAnalyst):**
{content_feedback}

**Writing Style Analysis (from ClarityAndStyleChecker):**
{style_feedback}

**Fact-Checking Results (from FactChecker):**
{fact_check_results}

**JSON Schema to Generate:**
```json
{schema}
```

**Full Essay to Grade:**
---
{essay}
---

Your JSON Output:
"""

    def __init__(self, llm: AbstractChatModel):
        self.llm = llm

    def use(self, tool_input: str) -> str:
        logger.info("RubricAligner is generating the final structured grade.")
        max_retries = 2
        for attempt in range(max_retries):
            try:
                input_data = json.loads(tool_input)
                prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
                    schema=json.dumps(FinalGrade.model_json_schema(), indent=2),
                    **input_data
                )
                
                response_text = self.llm.chat([{"role": "system", "content": prompt}])
                
                # The response should be a clean JSON object, but LLMs can sometimes add ```json ... ```
                if response_text.strip().startswith("```json"):
                    response_text = response_text.strip()[7:-3]

                validated_grade = FinalGrade.model_validate_json(response_text)
                logger.info("Successfully validated structured grade JSON.")
                return validated_grade.model_dump_json(indent=2)

            except (ValidationError, json.JSONDecodeError) as e:
                logger.warning(f"Structured grading validation failed on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    logger.error("Final attempt to generate structured grade failed.")
                    return f"Error: Could not generate a valid structured grade after {max_retries} attempts. Details: {e}"
            except Exception as e:
                 logger.error(f"An unexpected error occurred in GradeFromRubricTool: {e}", exc_info=True)
                 return f"Error: An unexpected error occurred: {e}"
        return "Error: Tool failed after all retries."

# --- Main Application Logic ---

def create_agent(llm, role_description, tools=None):
    """Helper factory to create agents."""
    tool_registry = ToolRegistry()
    if tools:
        for tool in tools:
            tool_registry.register_tool(tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry) if tools else None
    # Each agent gets its own memory to avoid contamination between essays
    memory = WorkingMemory() 
    
    agent = SimpleAgent(llm, planner, executor, memory)
    agent.role_description = role_description
    return agent

async def grade_single_essay(essay_doc: Document, rubric: str, knowledge_base: Optional[LongTermMemory]):
    """
    Orchestrates the multi-agent grading process for a single essay.
    """
    essay_text = essay_doc.page_content
    essay_filename = Path(essay_doc.metadata.get("source", "unknown_essay")).name
    logger.info(f"--- Starting grading process for: {essay_filename} ---")

    # Initialize LLM - a powerful model is extreemly important for this task
    llm = OpenAIAdapter(
        api_key=settings.api_keys.openai_api_key,
        model_name=settings.models.get("openai_gpt4", {"model_name": "gpt-4o"}).model_name
    )

    # --- Create the Worker Agents ---
    fact_checker = create_agent(
        llm,
        "A research assistant. Your only job is to use the 'course_knowledge_query' tool to verify claims from an essay against the course knowledge base.",
        [KnowledgeBaseQueryTool(SimpleRetriever(knowledge_base.vector_store))] if knowledge_base else []
    )

    content_analyst = create_agent(
        llm,
        (
            "A university professor. Analyze the essay's content, arguments, and evidence based on the rubric. "
            "If the knowledge base is available, you must delegate key claims to the FactChecker to verify them."
            if knowledge_base else
            "A university professor. Analyze the essay's content, arguments, and evidence based on the rubric."
        )
    )
    
    style_checker = create_agent(
        llm,
        "A university writing center tutor. Analyze the essay's grammar, clarity, and style."
    )
    
    rubric_aligner = create_agent(
        llm,
        "A teaching assistant. Your only job is to use the 'grade_from_rubric' tool to generate a final, structured grade.",
        [GradeFromRubricTool(llm)]
    )
    
    workers = {
        "FactChecker": fact_checker,
        "ContentAnalyst": content_analyst,
        "ClarityAndStyleChecker": style_checker,
        "RubricAligner": rubric_aligner
    }
    
    # --- Create the Manager Agent ---
    manager_agent = create_agent(llm, "The lead instructor managing the grading committee.")
    manager_agent.planner = ManagerPlanner(llm, workers)

    # --- Initialize and Run the Hierarchical Runner ---
    team_runner = HierarchicalAgentRunner(manager_agent, workers, max_steps=8)

    # The manager's prompt is a complex instruction that includes the essay and rubric.
    manager_prompt = f"""
Please coordinate your team of teaching assistants to grade the following student essay based on the provided rubric.

** Workflow: **
1.  Delegate to the `ContentAnalyst` and `ClarityAndStyleChecker` to get their analyses. The `ContentAnalyst` should use the `FactChecker` if available.
2.  Synthesize their feedback.
3.  Delegate to the `RubricAligner` with all information (essay, rubric, and all analyses) to get the final structured grade.
4.  Present the structured grade as your final answer.

** Rubric: **
{rubric}

** Student Essay: **
{essay_text}
"""
    
    try:
        final_evaluation = await team_runner.arun(manager_prompt)
        logger.info(f"Successfully completed grading for {essay_filename}")
        return final_evaluation
    except Exception as e:
        logger.error(f"An error occurred during the agent run for {essay_filename}: {e}", exc_info=True)
        return json.dumps({"error": f"Failed to grade essay {essay_filename}. Reason: {e}"})

def format_report(grade_json_str: str, filename: str) -> str:
    """Formats the final JSON grade into a human-readable report."""
    try:
        data = json.loads(grade_json_str)
        if "error" in data:
            return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\n{data['error']}"

        report = [f"GRADE REPORT FOR: {filename}\n"]
        report.append("="*40)
        report.append(f"FINAL SCORE: {data.get('final_score', 'N/A')} / 100\n")
        report.append("**Overall Feedback:**")
        report.append(data.get('overall_feedback', 'No overall feedback provided.'))
        report.append("\n**Rubric Breakdown:**")
        for item in data.get('graded_criteria', []):
            report.append(f"- {item['criterion']} ({item['score']}/{item['max_score']}): {item['justification']}")
        
        return "\n".join(report)
    except (json.JSONDecodeError, TypeError):
        logger.error(f"Could not parse the final JSON evaluation for {filename}. Raw output:\n{grade_json_str}")
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not parse the final AI evaluation. The raw output has been saved for review."


async def main(essays_dir: str, rubric_path: str, output_dir: str, materials_dir: Optional[str] = None):
    """Main function to run the batch grading process."""
    
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # 1. Load Rubric
    rubric_content = DocumentLoader.load_file_content(Path(rubric_path))
    if not rubric_content:
        logger.error(f"Could not load rubric from '{rubric_path}'. Exiting.")
        return

    # 2. Setup Knowledge Base (RAG)
    knowledge_base = setup_knowledge_base(materials_dir) if materials_dir else None

    # 3. Load Essays
    student_essays = DocumentLoader.load_directory(essays_dir)

    if not student_essays:
        logger.warning(f"No essays found in '{essays_dir}'. Exiting.")
        return

    # 4. Process each essay
    processed_count = 0
    for essay in student_essays:
        grade_json = await grade_single_essay(essay, rubric_content, knowledge_base)
        
        original_filename = Path(essay.metadata["source"]).stem
        report_filename = f"{original_filename}_grade_report.txt"
        report_filepath = output_path / report_filename

        # Format and save the report
        report_content = format_report(grade_json, Path(essay.metadata["source"]).name)
        
        with open(report_filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"✅ Grade report saved to: {report_filepath}")
        processed_count += 1
    
    logger.info(f"\n--- Batch Grading Complete ---")
    logger.info(f"Processed {processed_count} out of {len(student_essays)} essays.")


if __name__ == "__main__":
    # --- Command-Line Argument Parsing ---
    parser = argparse.ArgumentParser(
        description="A multi-agent AI tool for automated essay grading.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--essays", type=str, required=True, help="Directory containing student essays (.txt, .docx, .pdf).")
    parser.add_argument("--rubric", type=str, required=True, help="Path to the .txt file containing the grading rubric.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save the grade reports.")
    parser.add_argument("--materials", type=str, default=None, help="Optional: Directory with course materials for RAG fact-checking.")
    args = parser.parse_args()

    # --- Create dummy directories and files for demonstration if they don't exist ---
    Path(args.essays).mkdir(exist_ok=True)
    Path(args.output).mkdir(exist_ok=True)
    if args.materials:
        Path(args.materials).mkdir(exist_ok=True)
    
    # Dummy essay file
    if not list(Path(args.essays).glob('*')):
        with open(Path(args.essays) / "sample_essay.txt", "w") as f:
            f.write("This is a sample essay about renewable energy. It argues that solar power is the future.")
        logger.info(f"Created dummy essay file in '{args.essays}'.")
            
    # Dummy rubric file
    if not Path(args.rubric).exists():
        with open(args.rubric, "w") as f:
            f.write("- **Thesis (10 pts):** Is the thesis clear?\n- **Evidence (10 pts):** Is there supporting evidence?")
        logger.info(f"Created dummy rubric file at '{args.rubric}'.")

    # Dummy knowledge base file
    if args.materials and not list(Path(args.materials).glob('*')):
        with open(Path(args.materials) / "course_notes.txt", "w") as f:
            f.write("According to our course textbook, the cost of solar panels has plummeted in recent years, making it a viable energy source.")
        logger.info(f"Created dummy course material file in '{args.materials}'.")

    # --- Run the main async function with parsed arguments ---
    # Example command to run:
    # python demo_essay_autograder.py --essays ./essays_to_grade --rubric ./rubric.txt --output ./graded_essays --materials ./course_materials
    asyncio.run(main(
        essays_dir=args.essays,
        rubric_path=args.rubric,
        output_dir=args.output,
        materials_dir=args.materials
    ))
