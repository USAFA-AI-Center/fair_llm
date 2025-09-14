"""
Utilities package for fairlib
"""

from .document_processor import DocumentProcessor
from .autograder_utils import (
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

__all__ = [
    'DocumentProcessor',
    'DocumentLoader',
    'setup_knowledge_base',
    'create_agent',
    'format_report',
    'FinalGrade',
    'GradingCriterion',
    'GradeAggregator',
    'aggregate_and_format_report',
    'run_consistent_grading',
    'set_global_seed',
    'configure_llm_deterministic'
]
