"""Project pipelines."""
from __future__ import annotations

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline

# Import our custom pipelines
from llm_training_pipeline.pipelines.data_preparation.pipeline import (
    create_pipeline, create_byte_pipeline, create_bpe_pipeline, create_enhanced_pipeline
)
from llm_training_pipeline.pipelines.llm_training.pipeline import (
    create_pipeline as create_llm_pipeline,
    create_basic_gpt_pipeline,
    create_modern_gpt_pipeline,
    create_production_pipeline
)


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    # Register custom pipelines
    data_prep_pipeline = create_pipeline()
    data_prep_byte_pipeline = create_byte_pipeline()
    data_prep_bpe_pipeline = create_bpe_pipeline()
    enhanced_data_pipeline = create_enhanced_pipeline()
    
    # LLM training pipelines
    llm_training_pipeline = create_llm_pipeline()
    basic_gpt_pipeline = create_basic_gpt_pipeline()
    modern_gpt_pipeline = create_modern_gpt_pipeline()
    production_gpt_pipeline = create_production_pipeline()
    
    pipelines = {
        "data_preparation": data_prep_pipeline,
        "data_prep_byte": data_prep_byte_pipeline,
        "data_prep_bpe": data_prep_bpe_pipeline,
        "data_prep_enhanced": enhanced_data_pipeline,
        "llm_training": llm_training_pipeline,
        "basic_gpt": basic_gpt_pipeline,
        "modern_gpt": modern_gpt_pipeline,
        "production_gpt": production_gpt_pipeline,
    }
    
    # Note: Auto-discovery disabled - using manual registration only
    
    # Default pipeline combines all pipelines
    pipelines["__default__"] = data_prep_byte_pipeline  # Start with byte-level as default
    
    return pipelines
