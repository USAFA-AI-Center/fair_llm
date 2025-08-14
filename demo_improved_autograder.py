#!/usr/bin/env python3
"""
Improved Autograder Demo with Consistency Features

This demo showcases the enhanced autograder utilities that address variability
issues through multiple grading runs, robust aggregation methods, and consistency
checking.
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import the improved autograder utilities
from utils.autograder_utils import (
    DocumentLoader,
    setup_knowledge_base,
    create_agent,
    format_report,
    FinalGrade,
    GradingCriterion,
    GradeAggregator,
    aggregate_and_format_report,
    run_consistent_grading,
    set_global_seed,
    configure_llm_deterministic
)

# Import framework components
from fairlib import (
    settings, OpenAIAdapter, HierarchicalAgentRunner, ManagerPlanner, SimpleRetriever,
    KnowledgeBaseQueryTool, GradeEssayFromRubricTool, WorkingMemory, SimpleAgent
)


async def mock_grading_function(submission: str, rubric: str) -> str:
    """
    Mock grading function that simulates variable AI grading results.
    In a real scenario, this would be replaced with actual AI grading calls.
    """
    import random
    
    # Simulate different grading scenarios with some variability
    scenarios = [
        # Scenario 1: Consistent good grading
        {
            "criteria": [
                GradingCriterion(criterion="Thesis", score=8, max_score=10, justification="Strong, clear thesis statement"),
                GradingCriterion(criterion="Evidence", score=7, max_score=10, justification="Good use of evidence"),
                GradingCriterion(criterion="Analysis", score=8, max_score=10, justification="Thoughtful analysis")
            ],
            "feedback": "Overall, this is a well-written essay with strong arguments."
        },
        # Scenario 2: Slightly different scores
        {
            "criteria": [
                GradingCriterion(criterion="Thesis", score=9, max_score=10, justification="Excellent thesis statement"),
                GradingCriterion(criterion="Evidence", score=6, max_score=10, justification="Adequate evidence used"),
                GradingCriterion(criterion="Analysis", score=7, max_score=10, justification="Good analysis with room for improvement")
            ],
            "feedback": "This essay shows promise with some areas for improvement."
        },
        # Scenario 3: More variability
        {
            "criteria": [
                GradingCriterion(criterion="Thesis", score=7, max_score=10, justification="Clear thesis but could be stronger"),
                GradingCriterion(criterion="Evidence", score=8, max_score=10, justification="Strong evidence presented"),
                GradingCriterion(criterion="Analysis", score=9, max_score=10, justification="Excellent analytical depth")
            ],
            "feedback": "Strong analytical work with good evidence, thesis could be refined."
        }
    ]
    
    # Randomly select a scenario to simulate variability
    scenario = random.choice(scenarios)
    
    # Add some random noise to scores to simulate real-world variability
    for criterion in scenario["criteria"]:
        noise = random.randint(-1, 1)
        criterion.score = max(0, min(10, criterion.score + noise))
    
    final_score = sum(c.score for c in scenario["criteria"])
    
    grade = FinalGrade(
        graded_criteria=scenario["criteria"],
        overall_feedback=scenario["feedback"],
        final_score=final_score
    )
    
    return grade.model_dump_json()


async def demo_consistency_features():
    """Demonstrate the consistency features of the improved autograder."""
    
    print("=" * 80)
    print("IMPROVED AUTOGRADER DEMO - CONSISTENCY FEATURES")
    print("=" * 80)
    
    # Set a seed for reproducible demo
    set_global_seed(42)
    
    # Sample essay and rubric
    sample_essay = """
    The Impact of Climate Change on Global Agriculture
    
    Climate change represents one of the most significant challenges facing global agriculture today. 
    Rising temperatures, changing precipitation patterns, and increased frequency of extreme weather 
    events are all affecting crop yields and agricultural productivity worldwide.
    
    Research has shown that for every 1°C increase in global temperature, wheat yields decrease by 
    approximately 6%, while rice yields decrease by about 3%. These statistics demonstrate the 
    immediate threat that climate change poses to food security, particularly in developing nations 
    that rely heavily on these staple crops.
    
    However, the impact is not uniform across all regions. Some areas may actually benefit from 
    longer growing seasons and increased CO2 levels, which can enhance photosynthesis in certain 
    crops. This creates a complex picture where adaptation strategies must be tailored to specific 
    regional conditions.
    
    To address these challenges, farmers and agricultural scientists are developing new crop 
    varieties that are more resistant to heat and drought. Additionally, precision agriculture 
    technologies are being deployed to optimize resource use and minimize environmental impact.
    
    In conclusion, while climate change presents significant challenges to global agriculture, 
    innovative solutions and adaptive strategies offer hope for maintaining food security in 
    the face of these environmental changes.
    """
    
    rubric = """
    Essay Grading Rubric (30 points total):
    
    Thesis Statement (10 points):
    - Clear, arguable thesis that guides the essay
    - Appropriate scope and focus
    
    Evidence and Support (10 points):
    - Relevant and credible evidence
    - Proper integration of sources
    - Sufficient quantity of evidence
    
    Analysis and Reasoning (10 points):
    - Logical development of ideas
    - Critical thinking and depth of analysis
    - Clear connections between evidence and claims
    """
    
    print(f"\nSample Essay Length: {len(sample_essay)} characters")
    print(f"Rubric: {len(rubric)} characters")
    
    # Demo 1: Single grading run (baseline)
    print("\n" + "="*60)
    print("DEMO 1: Single Grading Run (Baseline)")
    print("="*60)
    
    try:
        single_result = await mock_grading_function(sample_essay, rubric)
        single_grade = FinalGrade.model_validate_json(single_result)
        
        print("Single Run Result:")
        print(f"Final Score: {single_grade.final_score}/30")
        print("Criteria Breakdown:")
        for criterion in single_grade.graded_criteria:
            print(f"  - {criterion.criterion}: {criterion.score}/{criterion.max_score}")
        print(f"Overall Feedback: {single_grade.overall_feedback[:100]}...")
        
    except Exception as e:
        print(f"Error in single grading run: {e}")
    
    # Demo 2: Multiple grading runs with aggregation
    print("\n" + "="*60)
    print("DEMO 2: Multiple Grading Runs with Aggregation")
    print("="*60)
    
    try:
        # Run multiple grading attempts
        num_runs = 5
        grades_json = []
        
        print(f"Running {num_runs} grading attempts...")
        for i in range(num_runs):
            grade_json = await mock_grading_function(sample_essay, rubric)
            grades_json.append(grade_json)
            print(f"  Attempt {i+1}: Completed")
        
        # Aggregate using different methods
        print("\nAggregation Results:")
        
        methods = ["median", "mean", "robust_median"]
        for method in methods:
            aggregated = GradeAggregator.aggregate_from_json(grades_json, method=method)
            print(f"\n{method.upper()} Method:")
            print(f"  Final Score: {aggregated.final_score}/30")
            for criterion in aggregated.graded_criteria:
                print(f"  - {criterion.criterion}: {criterion.score}/{criterion.max_score}")
        
        # Show statistics
        print("\nGrade Statistics:")
        parsed_grades = [FinalGrade.model_validate_json(g) for g in grades_json]
        stats = GradeAggregator.calculate_grade_statistics(parsed_grades)
        
        for criterion, stat in stats.items():
            print(f"\n{criterion}:")
            print(f"  Mean: {stat['mean']:.1f}, Median: {stat['median']:.1f}")
            print(f"  Range: {stat['min']}-{stat['max']} (std: {stat['std']:.2f})")
            print(f"  Variance: {stat['variance']:.2f}")
        
    except Exception as e:
        print(f"Error in multiple grading runs: {e}")
    
    # Demo 3: Consistency checking with warnings
    print("\n" + "="*60)
    print("DEMO 3: Consistency Checking with Warnings")
    print("="*60)
    
    try:
        # Use a lower consistency threshold to trigger warnings
        aggregated_with_warnings = GradeAggregator.aggregate_from_json(
            grades_json, method="median", consistency_threshold=0.9
        )
        
        print("Aggregated Result with Consistency Checking:")
        print(f"Final Score: {aggregated_with_warnings.final_score}/30")
        
        if "CONSISTENCY WARNINGS:" in aggregated_with_warnings.overall_feedback:
            print("\n⚠️  Consistency Warnings Detected:")
            warnings_start = aggregated_with_warnings.overall_feedback.find("CONSISTENCY WARNINGS:")
            warnings_text = aggregated_with_warnings.overall_feedback[warnings_start:]
            print(warnings_text)
        else:
            print("\n✅ No consistency warnings - grades are consistent")
        
    except Exception as e:
        print(f"Error in consistency checking: {e}")
    
    # Demo 4: Using the run_consistent_grading function
    print("\n" + "="*60)
    print("DEMO 4: Using run_consistent_grading Function")
    print("="*60)
    
    try:
        consistent_result = await run_consistent_grading(
            mock_grading_function,
            sample_essay,
            rubric,
            num_runs=3,
            method="robust_median",
            consistency_threshold=0.8,
            max_retries=1
        )
        
        print("Consistent Grading Result:")
        print(f"Final Score: {consistent_result.final_score}/30")
        print("Criteria Breakdown:")
        for criterion in consistent_result.graded_criteria:
            print(f"  - {criterion.criterion}: {criterion.score}/{criterion.max_score}")
        
        if "CONSISTENCY WARNINGS:" in consistent_result.overall_feedback:
            print("\n⚠️  Consistency Warnings:")
            warnings_start = consistent_result.overall_feedback.find("CONSISTENCY WARNINGS:")
            warnings_text = consistent_result.overall_feedback[warnings_start:]
            print(warnings_text)
        
    except Exception as e:
        print(f"Error in consistent grading: {e}")
    
    # Demo 5: Formatted report
    print("\n" + "="*60)
    print("DEMO 5: Formatted Report")
    print("="*60)
    
    try:
        # Use the best aggregated result
        best_result = GradeAggregator.aggregate_from_json(grades_json, method="robust_median")
        formatted_report = format_report(best_result.model_dump_json(), "climate_change_essay.txt")
        
        print("Formatted Grade Report:")
        print(formatted_report)
        
    except Exception as e:
        print(f"Error in formatting report: {e}")


async def demo_determinism_features():
    """Demonstrate the determinism features."""
    
    print("\n" + "="*80)
    print("DETERMINISM FEATURES DEMO")
    print("="*80)
    
    print("\n1. Setting Global Seeds:")
    set_global_seed(42)
    print("   - Python random seed set")
    print("   - NumPy seed set (if available)")
    print("   - PyTorch seed set (if available)")
    
    print("\n2. LLM Configuration for Determinism:")
    mock_llm = type('MockLLM', (), {
        'temperature': 0.5,
        'top_p': 0.9,
        'seed': None
    })()
    
    configure_llm_deterministic(mock_llm, temperature=0.0, top_p=1.0, seed=42)
    print(f"   - Temperature: {mock_llm.temperature}")
    print(f"   - Top-p: {mock_llm.top_p}")
    print(f"   - Seed: {mock_llm.seed}")


def demo_document_loading():
    """Demonstrate document loading capabilities."""
    
    print("\n" + "="*80)
    print("DOCUMENT LOADING DEMO")
    print("="*80)
    
    print("\nSupported File Extensions:")
    print(f"  {', '.join(DocumentLoader.SUPPORTED_EXTENSIONS)}")
    
    # Create a temporary test file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.txt', mode='w', delete=False) as f:
        f.write("This is a test document for the autograder.")
        temp_path = Path(f.name)
    
    try:
        content = DocumentLoader.load_file_content(temp_path)
        print(f"\nSuccessfully loaded test file: {temp_path.name}")
        print(f"Content: {content}")
    except Exception as e:
        print(f"Error loading test file: {e}")
    finally:
        temp_path.unlink()


async def main():
    """Main demo function."""
    
    print("🚀 Starting Improved Autograder Demo")
    print("This demo showcases enhanced consistency and reliability features.")
    
    # Demo document loading
    demo_document_loading()
    
    # Demo determinism features
    await demo_determinism_features()
    
    # Demo consistency features
    await demo_consistency_features()
    
    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print("\nKey Improvements Demonstrated:")
    print("✅ Multiple grading runs for consistency")
    print("✅ Robust aggregation methods (median, mean, robust_median)")
    print("✅ Consistency checking with warnings")
    print("✅ Deterministic behavior with seed setting")
    print("✅ Statistical analysis of grading variability")
    print("✅ Formatted reporting with consistency warnings")
    print("✅ Error handling and fallback mechanisms")


if __name__ == "__main__":
    asyncio.run(main())
