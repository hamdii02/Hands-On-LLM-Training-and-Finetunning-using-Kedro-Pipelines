"""
Data preparation pipeline for LLM training.

This pipeline handles:
- Raw text data ingestion
- Tokenization (byte-level and BPE)
- Dataset splitting and validation
- Preprocessing for different training phases
"""

from .pipeline import create_pipeline

__all__ = ["create_pipeline"]