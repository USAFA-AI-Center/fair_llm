# demo_committee_of_agents_essay_autograder.py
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
import argparse
from pathlib import Path
from pydantic import ValidationError
from typing import Optional

# --- Step 1: Import shared utilities and framework components ---
from utils.autograder_utils import (
    DocumentLoader,
    setup_knowledge_base,
    FinalGrade,
    create_agent,
    format_report
)
from fairlib import (
    settings,
    OpenAIAdapter,
    HierarchicalAgentRunner,
    ManagerPlanner,
    AbstractTool,
    SimpleRetriever
)
from core.interfaces.llm import AbstractChatModel

# Configure logger for this specific module
logger = logging.getLogger(__name__)

# --- Step 2: Define Specialized Tools for Essay Grading ---

class KnowledgeBaseQueryTool(AbstractTool):
    """A tool for the FactChecker to query the course knowledge base."""
    name = "course_knowledge_query"
    description = "Queries course materials to verify claims or find information relevant to the essay's topic."
    
    def __init__(self, retriever: SimpleRetriever):
        """Initializes the tool with a retriever instance."""
        self.retriever = retriever
    
    def use(self, tool_input: str) -> str:
        """Executes the RAG query."""
        logger.info(f"FactChecker is querying knowledge base for: '{tool_input}'")
        try:
            results = self.retriever.retrieve(query=tool_input, top_k=2)
            # Ensure the output is a clean string for the LLM
            if not results:
                return "Observation: No relevant information was found in the knowledge base for this query."
            return f"Observation: The following information was found:\n" + "\n---\n".join(results)
        except Exception as e:
            logger.error(f"RAG retrieval error: {e}", exc_info=True)
            return "Error: Could not query the knowledge base due to an internal error."

class GradeFromRubricTool(AbstractTool):
    """A tool for the RubricAligner to generate the final structured grade for an essay."""
    name = "grade_essay_from_rubric"
    description = "Generates a structured JSON grade for an essay, synthesizing all provided analyses."
    
    EXTRACTION_PROMPT_TEMPLATE = """
You are a meticulous teaching assistant filling out a JSON grading form for an essay. 
Your response MUST be ONLY the JSON object conforming to the schema. Evaluate the essay against each criterion using the rubric and all provided analyses.

**Grading Rubric:**
{rubric}

**Content Analysis:**
{content_feedback}

**Writing Style Analysis:**
{style_feedback}

**Fact-Checking Results:**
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
        """Executes the structured JSON generation with a retry mechanism."""
        logger.info("RubricAligner is generating the final structured grade for the essay.")
        max_retries = 2
        for attempt in range(max_retries):
            try:
                input_data = json.loads(tool_input)
                prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
                    schema=json.dumps(FinalGrade.model_json_schema(), indent=2),
                    **input_data
                )
                response_text = self.llm.chat([{"role": "system", "content": prompt}])
                
                # Clean the response to ensure it's valid JSON
                if response_text.strip().startswith("```json"):
                    response_text = response_text.strip()[7:-3]
                
                validated_grade = FinalGrade.model_validate_json(response_text)
                return validated_grade.model_dump_json(indent=2)
            except (ValidationError, json.JSONDecodeError) as e:
                logger.warning(f"Structured grading validation failed (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    logger.error("Final attempt to generate valid grade JSON failed.")
                    return f"Error: Failed to generate valid grade JSON. Details: {e}"
        return "Error: Tool failed after all retries."

# --- Step 3: Main Essay Grading Orchestration ---

async def grade_single_essay(essay_doc, rubric, knowledge_base):
    """Orchestrates the multi-agent grading process for a single essay."""
    essay_text = essay_doc.page_content
    essay_filename = Path(essay_doc.metadata.get("source", "unknown_essay")).name
    logger.info(f"--- Starting essay grading for: {essay_filename} ---")

    llm = OpenAIAdapter(
        api_key=settings.api_keys.openai_api_key,
        model_name=settings.models.get("openai_gpt4", {"model_name": "gpt-4o"}).model_name
    )

    # Define the "Grading Committee" for essays
    fact_checker = create_agent(
        llm,
        "A research assistant. Use the 'course_knowledge_query' tool to verify claims.",
        [KnowledgeBaseQueryTool(SimpleRetriever(knowledge_base.vector_store))] if knowledge_base else []
    )
    content_analyst = create_agent(
        llm,
        "A university professor. Analyze the essay's content and arguments. Delegate claims to the FactChecker if available."
    )
    style_checker = create_agent(
        llm,
        "A university writing tutor. Analyze the essay's grammar, clarity, and style."
    )
    rubric_aligner = create_agent(
        llm,
        "A teaching assistant. Use the 'grade_essay_from_rubric' tool to generate the final grade.",
        [GradeFromRubricTool(llm)]
    )
    
    workers = {
        "FactChecker": fact_checker,
        "ContentAnalyst": content_analyst,
        "ClarityAndStyleChecker": style_checker,
        "RubricAligner": rubric_aligner
    }
    
    manager_agent = create_agent(llm, "The lead instructor managing the grading committee.")
    manager_agent.planner = ManagerPlanner(llm, workers)

    team_runner = HierarchicalAgentRunner(manager_agent, workers, max_steps=8)

    manager_prompt = f"""
Please coordinate your team to grade the following student essay based on the provided rubric.

**Workflow:**
1. Delegate to the `ContentAnalyst` and `ClarityAndStyleChecker`. The `ContentAnalyst` must use the `FactChecker` for key claims if available.
2. Synthesize their feedback.
3. Delegate to the `RubricAligner` with all information to get the final structured grade.
4. Present the structured grade as your final answer.

**Rubric:**
{rubric}

**Student Essay:**
{essay_text}
"""
    
    try:
        final_evaluation = await team_runner.arun(manager_prompt)
        logger.info(f"Successfully completed grading for {essay_filename}")
        return final_evaluation
    except Exception as e:
        logger.error(f"Agent run failed for {essay_filename}: {e}", exc_info=True)
        return json.dumps({"error": f"Failed to grade essay {essay_filename}. Reason: {e}"})

async def main(essays_dir, rubric_path, output_dir, materials_dir):
    """Main function to run the batch grading process."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    rubric_content = DocumentLoader.load_file_content(Path(rubric_path))
    if not rubric_content:
        logger.critical(f"Could not load rubric from '{rubric_path}'. Exiting.")
        return

    knowledge_base = setup_knowledge_base(materials_dir) if materials_dir else None
    student_essays = DocumentLoader.load_directory(essays_dir)

    if not student_essays:
        logger.warning(f"No essays found in '{essays_dir}'. Exiting.")
        return

    # Process each essay, wrapping the main call in error handling
    for essay in student_essays:
        try:
            grade_json = await grade_single_essay(essay, rubric_content, knowledge_base)
            original_filename = Path(essay.metadata["source"]).stem
            report_filepath = output_path / f"{original_filename}_grade_report.txt"
            report_content = format_report(grade_json, Path(essay.metadata["source"]).name)
            with open(report_filepath, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info(f"✅ Grade report saved to: {report_filepath}")
        except Exception as e:
            logger.error(f"A critical error occurred while processing {essay.metadata.get('source', 'an essay')}. Skipping. Error: {e}", exc_info=True)
    
    logger.info("\n--- Essay Grading Batch Complete ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent AI Essay Autograder")
    parser.add_argument("--essays", type=str, required=True, help="Directory with student essays.")
    parser.add_argument("--rubric", type=str, required=True, help="Path to the grading rubric .txt file.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save grade reports.")
    parser.add_argument("--materials", type=str, default=None, help="Optional: Directory with course materials for RAG.")
    args = parser.parse_args()

    # Create dummy directories and files for demonstration if they don't exist
    Path(args.essays).mkdir(exist_ok=True)
    if not list(Path(args.essays).glob('*')):
        (Path(args.essays) / "sample_essay.txt").write_text("This is a sample essay.")

    if not Path(args.rubric).exists():
        Path(args.rubric).write_text("- Thesis (10 pts): Clear and concise.")

    if args.materials:
        Path(args.materials).mkdir(exist_ok=True)

    asyncio.run(main(args.essays, args.rubric, args.output, args.materials))

