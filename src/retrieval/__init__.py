"""Local retrieval helpers for grounded generation."""

from .marketing import (
    KnowledgeChunk,
    MarketingKnowledgeBase,
    SearchResult,
    build_grounded_prompt,
    build_knowledge_file,
    extractive_answer,
    has_excessive_repetition,
    is_marketing_query,
    lexical_support,
)

__all__ = [
    "KnowledgeChunk",
    "MarketingKnowledgeBase",
    "SearchResult",
    "build_grounded_prompt",
    "build_knowledge_file",
    "extractive_answer",
    "has_excessive_repetition",
    "is_marketing_query",
    "lexical_support",
]
