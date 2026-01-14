"""LLM Training Pipeline Definition.

This module defines the pipeline for training Large Language Models from scratch,
including basic GPT models and modern transformer techniques.
"""

from kedro.pipeline import Pipeline, node, pipeline
from kedro.pipeline import pipeline as modular_pipeline

from .nodes import (
    initialize_training_config,
    train_llm_model,
    save_model_artifacts,
    generate_final_samples,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Create the LLM training pipeline.
    
    This pipeline trains transformer models from scratch using tokenized data.
    It supports both basic GPT models and modern techniques like RMSNorm, RoPE, and SwiGLU.
    
    Returns:
        A Pipeline object containing all training nodes.
    """
    
    return pipeline([
        node(
            func=initialize_training_config,
            inputs=[
                "params:llm_model_config",
                "params:llm_training_config"
            ],
            outputs="training_config",
            name="initialize_training_config",
            tags=["training", "config"]
        ),
        node(
            func=train_llm_model,
            inputs=[
                "training_config",
                "training_data", 
                "tokenized_data"
            ],
            outputs="model_artifacts",
            name="train_llm_model", 
            tags=["training", "model", "gpu"]
        ),
        node(
            func=save_model_artifacts,
            inputs="model_artifacts",
            outputs="artifacts_summary",
            name="save_model_artifacts",
            tags=["training", "save"]
        ),
        node(
            func=generate_final_samples,
            inputs=[
                "model_artifacts",
                "tokenized_data",
                "params:generation_config"
            ],
            outputs="generated_samples",
            name="generate_final_samples",
            tags=["training", "generation", "sample"]
        )
    ])


def create_basic_gpt_pipeline(**kwargs) -> Pipeline:
    """Create a pipeline specifically for basic GPT training.
    
    This is a simplified version focusing on fundamental transformer concepts
    without modern optimizations.
    """
    
    base_pipeline = create_pipeline()
    
    # Create new nodes with different parameter inputs
    return pipeline([
        node(
            func=initialize_training_config,
            inputs=[
                "params:basic_gpt_config",
                "params:basic_training_config"
            ],
            outputs="basic_gpt.training_config",
            name="basic_gpt_initialize_training_config",
            tags=["basic_gpt", "training", "config"]
        ),
        node(
            func=train_llm_model,
            inputs=[
                "basic_gpt.training_config",
                "training_data", 
                "tokenized_data"
            ],
            outputs="basic_gpt.model_artifacts",
            name="basic_gpt_train_llm_model", 
            tags=["basic_gpt", "training", "model", "gpu"]
        ),
        node(
            func=save_model_artifacts,
            inputs="basic_gpt.model_artifacts",
            outputs="basic_gpt.artifacts_summary",
            name="basic_gpt_save_model_artifacts",
            tags=["basic_gpt", "training", "save"]
        ),
        node(
            func=generate_final_samples,
            inputs=[
                "basic_gpt.model_artifacts",
                "tokenized_data",
                "params:generation_config"
            ],
            outputs="basic_gpt.generated_samples",
            name="basic_gpt_generate_final_samples",
            tags=["basic_gpt", "training", "generation", "sample"]
        )
    ])


def create_modern_gpt_pipeline(**kwargs) -> Pipeline:
    """Create a pipeline for modern GPT training with advanced techniques.
    
    This pipeline includes RMSNorm, RoPE, SwiGLU, and other modern optimizations.
    """
    
    return pipeline([
        node(
            func=initialize_training_config,
            inputs=[
                "params:modern_gpt_config",
                "params:modern_training_config"
            ],
            outputs="modern_gpt.training_config",
            name="modern_gpt_initialize_training_config",
            tags=["modern_gpt", "training", "config"]
        ),
        node(
            func=train_llm_model,
            inputs=[
                "modern_gpt.training_config",
                "training_data", 
                "tokenized_data"
            ],
            outputs="modern_gpt.model_artifacts",
            name="modern_gpt_train_llm_model", 
            tags=["modern_gpt", "training", "model", "gpu"]
        ),
        node(
            func=save_model_artifacts,
            inputs="modern_gpt.model_artifacts",
            outputs="modern_gpt.artifacts_summary",
            name="modern_gpt_save_model_artifacts",
            tags=["modern_gpt", "training", "save"]
        ),
        node(
            func=generate_final_samples,
            inputs=[
                "modern_gpt.model_artifacts",
                "tokenized_data",
                "params:generation_config"
            ],
            outputs="modern_gpt.generated_samples",
            name="modern_gpt_generate_final_samples",
            tags=["modern_gpt", "training", "generation", "sample"]
        )
    ])


def create_production_pipeline(**kwargs) -> Pipeline:
    """Create a production-ready training pipeline.
    
    This pipeline includes all optimizations: BPE tokenization, mixed precision,
    gradient accumulation, advanced scheduling, and checkpointing.
    """
    
    return pipeline([
        node(
            func=initialize_training_config,
            inputs=[
                "params:production_gpt_config",
                "params:production_training_config"
            ],
            outputs="production_gpt.training_config",
            name="production_gpt_initialize_training_config",
            tags=["production_gpt", "training", "config"]
        ),
        node(
            func=train_llm_model,
            inputs=[
                "production_gpt.training_config",
                "training_data", 
                "tokenized_data"
            ],
            outputs="production_gpt.model_artifacts",
            name="production_gpt_train_llm_model", 
            tags=["production_gpt", "training", "model", "gpu"]
        ),
        node(
            func=save_model_artifacts,
            inputs="production_gpt.model_artifacts",
            outputs="production_gpt.artifacts_summary",
            name="production_gpt_save_model_artifacts",
            tags=["production_gpt", "training", "save"]
        ),
        node(
            func=generate_final_samples,
            inputs=[
                "production_gpt.model_artifacts",
                "tokenized_data",
                "params:generation_config"
            ],
            outputs="production_gpt.generated_samples",
            name="production_gpt_generate_final_samples",
            tags=["production_gpt", "training", "generation", "sample"]
        )
    ])